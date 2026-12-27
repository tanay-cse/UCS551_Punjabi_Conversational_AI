"""P4 Part B: 3x3 Single-Representation Transfer Matrix & Equal-Budget Mixed Training.

Strict leakage & integrity guardrails:
- NEVER opens or reads data/splits/test_SEALED.csv.
- Transfer matrix fits vectorizers strictly on the SOURCE representation's train subset ONLY.
- Equal-budget mixed training matches the exact n=105 utterance budget (21/intent, 35/rep)
  of each single-representation model across 5 fixed seeds (42..46), explicitly logging exact
  human-vs-AI provenance counts and any residual delta vs full train.csv (228/315 = 72.38%).
- Checkpoints completed runs in results/tables/p4_transfer_checkpoints/.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.p4_traditional_ml import get_model_spec
from src.preprocessing.p2_features import compute_oov_and_zero_rates, normalize_text
from src.preprocessing.p3_feature_experiments import CLASSES, REPS, WORD_PATTERN

TRAIN_CSV = ROOT / "data/splits/train.csv"
VAL_CSV = ROOT / "data/splits/val.csv"
CKPT_DIR = ROOT / "results/tables/p4_transfer_checkpoints"
TAB_DIR = ROOT / "results/tables"
FIG_DIR = ROOT / "results/figures"

SEEDS = [42, 43, 44, 45, 46]
MODELS = ["KNN", "Decision Tree", "Random Forest", "Naive Bayes", "Logistic Regression", "Linear SVM"]
VEC_NAMES = ["word_tfidf", "char_tfidf"]


def make_tfidf(vec_name: str) -> TfidfVectorizer:
    if vec_name == "word_tfidf":
        return TfidfVectorizer(analyzer="word", ngram_range=(1, 2), token_pattern=WORD_PATTERN, sublinear_tf=True)
    if vec_name == "char_tfidf":
        return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    raise ValueError(f"Unknown vectorizer: {vec_name}")


def get_bounded_grid(model_name: str) -> tuple:
    """Slightly tighter bounded grid suited for n=105 subsets."""
    est, _, _ = get_model_spec(model_name, is_dense_svd=False)
    if model_name == "KNN":
        return est, {"clf__n_neighbors": [3, 5, 7], "clf__weights": ["uniform", "distance"], "clf__metric": ["cosine"]}
    if model_name == "Decision Tree":
        return est, {"clf__max_depth": [5, 10, None], "clf__min_samples_split": [2, 5]}
    if model_name == "Random Forest":
        return est, {"clf__n_estimators": [100], "clf__max_depth": [10, None], "clf__min_samples_split": [2, 5]}
    if model_name == "Naive Bayes":
        return est, {"clf__alpha": [0.1, 0.5, 1.0, 2.0]}
    if model_name == "Logistic Regression":
        return est, {"clf__C": [0.5, 1.0, 5.0, 10.0]}
    if model_name == "Linear SVM":
        return est, {"clf__C": [0.1, 0.5, 1.0, 2.0]}
    raise ValueError(model_name)


def fit_tuned_pipeline(vec_name: str, model_name: str, X_tr_text: list[str], y_tr: np.ndarray, groups_tr: np.ndarray):
    est, grid = get_bounded_grid(model_name)
    pipe = Pipeline([("vec", make_tfidf(vec_name)), ("clf", est)])
    cv = StratifiedGroupKFold(n_splits=5)
    gs = GridSearchCV(pipe, param_grid=grid, cv=cv, scoring="f1_macro", refit=True, n_jobs=1)
    gs.fit(X_tr_text, y_tr, groups=groups_tr)
    return gs.best_estimator_, {k.replace("clf__", ""): v for k, v in gs.best_params_.items()}


def sample_mixed_105_1per_group(train_df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """For each intent's 21 train groups, assign 7->gur, 7->rom, 7->cm (105u, 105 unique groups)."""
    rng = np.random.default_rng(seed)
    chosen_idx = []
    for intent in CLASSES:
        gids = np.array(sorted(train_df[train_df["intent"] == intent]["group_id"].unique()))
        assert len(gids) == 21
        perm = rng.permutation(gids)
        for rep_i, rep in enumerate(REPS):
            rep_gids = perm[rep_i * 7 : (rep_i + 1) * 7]
            mask = (train_df["group_id"].isin(rep_gids)) & (train_df["linguistic_representation"] == rep)
            chosen_idx.extend(train_df.index[mask].tolist())
    sub = train_df.loc[chosen_idx].copy()
    assert len(sub) == 105
    assert sub["group_id"].nunique() == 105
    assert (sub["intent"].value_counts() == 21).all()
    assert (sub["linguistic_representation"].value_counts() == 35).all()
    return sub


def sample_mixed_105_35groups(train_df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """For each intent's 21 train groups, pick 7 groups and keep all 3 reps (105u, 35 unique groups)."""
    rng = np.random.default_rng(seed)
    chosen_gids = []
    for intent in CLASSES:
        gids = np.array(sorted(train_df[train_df["intent"] == intent]["group_id"].unique()))
        assert len(gids) == 21
        chosen_gids.extend(rng.choice(gids, size=7, replace=False).tolist())
    sub = train_df[train_df["group_id"].isin(chosen_gids)].copy()
    assert len(sub) == 105
    assert sub["group_id"].nunique() == 35
    assert (sub["intent"].value_counts() == 21).all()
    assert (sub["linguistic_representation"].value_counts() == 35).all()
    return sub


def provenance_stats(sub_df: pd.DataFrame, full_human_pct: float) -> dict:
    n = len(sub_df)
    ai_n = int((sub_df["ai_assisted"] == True).sum())
    hum_n = int((sub_df["ai_assisted"] == False).sum())
    hum_pct = round(100.0 * hum_n / n, 2)
    return {
        "n_utterances": int(n),
        "n_unique_groups": int(sub_df["group_id"].nunique()),
        "human_independent_n": hum_n,
        "ai_assisted_n": ai_n,
        "human_pct": hum_pct,
        "provenance_delta_vs_full_train_pct": round(hum_pct - full_human_pct, 2),
    }


def plot_transfer_heatmaps(t_df: pd.DataFrame, out_path: Path) -> None:
    sns.set_theme(style="white")
    show_models = ["Logistic Regression", "Linear SVM", "Naive Bayes"]
    rep_labels = {"gurmukhi": "Gurmukhi", "romanized": "Romanized", "code_mixed": "Code-Mixed"}

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2))
    for row_i, vec_name in enumerate(VEC_NAMES):
        for col_i, model_name in enumerate(show_models):
            ax = axes[row_i, col_i]
            sub = t_df[(t_df["vectorizer"] == vec_name) & (t_df["model"] == model_name)]
            piv_f1 = sub.pivot(index="source_rep", columns="target_rep", values="val_macro_f1")
            piv_z = sub.pivot(index="source_rep", columns="target_rep", values="all_zero_vector_rate")
            piv_f1 = piv_f1.reindex(index=REPS, columns=REPS)
            piv_z = piv_z.reindex(index=REPS, columns=REPS)
            annot = np.empty((3, 3), dtype=object)
            for i in range(3):
                for j in range(3):
                    annot[i, j] = f"{piv_f1.iloc[i, j]:.2f}\n(0-vec: {piv_z.iloc[i, j]*100:.0f}%)"
            sns.heatmap(
                piv_f1,
                annot=annot,
                fmt="",
                cmap="RdYlGn",
                vmin=0.0,
                vmax=1.0,
                cbar=(col_i == 2),
                xticklabels=[rep_labels[r] for r in REPS],
                yticklabels=[rep_labels[r] for r in REPS],
                ax=ax,
                linewidths=0.8,
            )
            ax.set_title(f"{model_name} | {vec_name}", fontsize=10.5, fontweight="bold")
            ax.set_xlabel("Target Val Representation" if row_i == 1 else "")
            ax.set_ylabel("Source Train Rep (n=105)" if col_i == 0 else "")

    fig.suptitle(
        "P4: 3x3 Cross-Representation Transfer Matrix (Val Macro-F1 & All-Zero Vector %; Source-Only Fit)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_equal_budget(eq_summary_df: pd.DataFrame, transfer_df: pd.DataFrame, out_path: Path) -> None:
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4), sharey=True)

    regime_labels = {
        "single_rep_105u_avg": "Single-Rep Avg (105u)",
        "mixed_105_1per_group": "Equal-Budget Mixed (105u/105g)",
        "mixed_105_35groups": "Equal-Budget Parallel (105u/35g)",
        "mixed_315_all": "Full Mixed Train (315u/105g)",
    }

    for ax, vec_name in zip(axes, VEC_NAMES):
        rows = []
        # Single-rep average overall Val Macro-F1 (across the 3 source reps)
        for m in MODELS:
            # Compute mean of diagonal+off-diagonal weighted evenly across 3 targets per source
            sub_t = transfer_df[(transfer_df["vectorizer"] == vec_name) & (transfer_df["model"] == m)]
            src_overall = sub_t.groupby("source_rep")["source_overall_val_macro_f1"].first().mean()
            rows.append({
                "model": m,
                "regime": regime_labels["single_rep_105u_avg"],
                "mean_f1": float(src_overall),
                "std_f1": 0.0,
            })
            for reg_key in ["mixed_105_1per_group", "mixed_105_35groups", "mixed_315_all"]:
                r = eq_summary_df[
                    (eq_summary_df["vectorizer"] == vec_name)
                    & (eq_summary_df["model"] == m)
                    & (eq_summary_df["regime"] == reg_key)
                ].iloc[0]
                rows.append({
                    "model": m,
                    "regime": regime_labels[reg_key],
                    "mean_f1": float(r["val_macro_f1_mean"]),
                    "std_f1": float(r["val_macro_f1_std"]),
                })

        pdf = pd.DataFrame(rows)
        sns.barplot(data=pdf, x="model", y="mean_f1", hue="regime", ax=ax, palette="Set2")
        ax.set_ylim(0.0, 1.05)
        ax.set_title(f"{vec_name}: Equal-Budget Mixed vs Single-Rep vs Full", fontsize=11, fontweight="bold")
        ax.set_xlabel("Model")
        ax.set_ylabel("Overall Validation Macro-F1 (n=69)" if vec_name == VEC_NAMES[0] else "")
        ax.tick_params(axis="x", rotation=20)
        for c in ax.containers:
            ax.bar_label(c, fmt="%.2f", fontsize=7.0, padding=2)

    fig.suptitle(
        "P4: Sample-Budget-Controlled Cross-Representation Generalization (5-Seed Mean)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(TRAIN_CSV, encoding="utf-8")
    val_df = pd.read_csv(VAL_CSV, encoding="utf-8")
    assert len(train_df) == 315 and train_df["group_id"].nunique() == 105
    assert len(val_df) == 69 and (val_df["ai_assisted"] == False).all()

    train_df["norm_text"] = train_df["text"].apply(normalize_text)
    val_df["norm_text"] = val_df["text"].apply(normalize_text)

    full_human_pct = round(100.0 * float((train_df["ai_assisted"] == False).mean()), 2)
    X_va_all = val_df["norm_text"].tolist()
    y_va_all = val_df["intent"].values
    reps_va = val_df["linguistic_representation"].values

    # ------------------------------------------------------------------
    # PART B1: 3x3 Single-Representation Transfer Matrix
    # ------------------------------------------------------------------
    transfer_ckpt = CKPT_DIR / "transfer_matrix_all.json"
    if transfer_ckpt.exists() and not args.force:
        transfer_records = json.loads(transfer_ckpt.read_text(encoding="utf-8"))
        print(f"Loaded transfer matrix checkpoint ({len(transfer_records)} rows).")
    else:
        t0 = time.perf_counter()
        transfer_records = []
        for vec_name in VEC_NAMES:
            for src_rep in REPS:
                src_df = train_df[train_df["linguistic_representation"] == src_rep].copy()
                assert len(src_df) == 105
                src_prov = provenance_stats(src_df, full_human_pct)
                X_src = src_df["norm_text"].tolist()
                y_src = src_df["intent"].values
                g_src = src_df["group_id"].values

                # Fit standalone vectorizer strictly on source rep ONLY for OOV/zero diagnostics
                diag_vec = make_tfidf(vec_name)
                diag_vec.fit(X_src)

                for model_name in MODELS:
                    best_est, best_params = fit_tuned_pipeline(vec_name, model_name, X_src, y_src, g_src)
                    overall_preds = best_est.predict(X_va_all)
                    src_overall_f1 = round(float(f1_score(y_va_all, overall_preds, average="macro")), 4)
                    src_overall_acc = round(float(accuracy_score(y_va_all, overall_preds)), 4)

                    for tgt_rep in REPS:
                        mask = reps_va == tgt_rep
                        X_tgt = val_df.loc[mask, "norm_text"].tolist()
                        y_tgt = y_va_all[mask]
                        preds_tgt = best_est.predict(X_tgt)
                        oov_info = compute_oov_and_zero_rates(diag_vec, X_tgt)

                        transfer_records.append({
                            "vectorizer": vec_name,
                            "model": model_name,
                            "source_rep": src_rep,
                            "target_rep": tgt_rep,
                            "best_params": json.dumps(best_params),
                            "source_train_n": src_prov["n_utterances"],
                            "source_human_n": src_prov["human_independent_n"],
                            "source_ai_n": src_prov["ai_assisted_n"],
                            "source_human_pct": src_prov["human_pct"],
                            "target_val_n": int(len(y_tgt)),
                            "val_accuracy": round(float(accuracy_score(y_tgt, preds_tgt)), 4),
                            "val_macro_f1": round(float(f1_score(y_tgt, preds_tgt, average="macro")), 4),
                            "val_weighted_f1": round(float(f1_score(y_tgt, preds_tgt, average="weighted")), 4),
                            "source_overall_val_macro_f1": src_overall_f1,
                            "source_overall_val_accuracy": src_overall_acc,
                            "word_oov_rate": oov_info["word_oov_rate"],
                            "all_zero_vector_rate": oov_info["all_zero_rate"],
                        })
            print(f"[TRANSFER DONE] vectorizer={vec_name}")

        transfer_ckpt.write_text(json.dumps(transfer_records, indent=2), encoding="utf-8")
        print(f"Transfer matrix finished in {time.perf_counter() - t0:.2f}s ({len(transfer_records)} cells).")

    t_df = pd.DataFrame(transfer_records)
    t_df.to_csv(TAB_DIR / "p4_transfer_matrix_val.csv", index=False, encoding="utf-8")

    # Transfer summary aggregates
    transfer_summary = []
    for vec_name in VEC_NAMES:
        for model_name in MODELS:
            sub = t_df[(t_df["vectorizer"] == vec_name) & (t_df["model"] == model_name)]
            diag = sub[sub["source_rep"] == sub["target_rep"]]
            cross_script = sub[
                ((sub["source_rep"] == "gurmukhi") & (sub["target_rep"] != "gurmukhi"))
                | ((sub["source_rep"] != "gurmukhi") & (sub["target_rep"] == "gurmukhi"))
            ]
            same_script_cross = sub[
                ((sub["source_rep"] == "romanized") & (sub["target_rep"] == "code_mixed"))
                | ((sub["source_rep"] == "code_mixed") & (sub["target_rep"] == "romanized"))
            ]
            transfer_summary.append({
                "vectorizer": vec_name,
                "model": model_name,
                "in_rep_mean_f1": round(float(diag["val_macro_f1"].mean()), 4),
                "same_script_cross_mean_f1": round(float(same_script_cross["val_macro_f1"].mean()), 4),
                "cross_script_mean_f1": round(float(cross_script["val_macro_f1"].mean()), 4),
                "cross_script_mean_zero_vec": round(float(cross_script["all_zero_vector_rate"].mean()), 4),
                "mean_overall_val_macro_f1": round(
                    float(sub.groupby("source_rep")["source_overall_val_macro_f1"].first().mean()), 4
                ),
            })

    (TAB_DIR / "p4_transfer_matrix_val.json").write_text(
        json.dumps(
            {
                "phase": "P4-PartB1",
                "sealed_test_touched": False,
                "source_only_fit_verified": True,
                "summary": transfer_summary,
                "cells": transfer_records,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # ------------------------------------------------------------------
    # PART B2: Equal-Budget Mixed-Representation Training (5 seeds)
    # ------------------------------------------------------------------
    eq_ckpt = CKPT_DIR / "equal_budget_all.json"
    if eq_ckpt.exists() and not args.force:
        eq_records = json.loads(eq_ckpt.read_text(encoding="utf-8"))
        print(f"Loaded equal-budget checkpoint ({len(eq_records)} rows).")
    else:
        t0 = time.perf_counter()
        eq_records = []

        # Build deterministic sampled datasets once and verify invariants
        sampled_runs = []
        for seed in SEEDS:
            sampled_runs.append(("mixed_105_1per_group", seed, sample_mixed_105_1per_group(train_df, seed)))
            sampled_runs.append(("mixed_105_35groups", seed, sample_mixed_105_35groups(train_df, seed)))
        sampled_runs.append(("mixed_315_all", 42, train_df.copy()))

        for reg_name, seed, sub_df in sampled_runs:
            prov = provenance_stats(sub_df, full_human_pct)
            X_sub = sub_df["norm_text"].tolist()
            y_sub = sub_df["intent"].values
            g_sub = sub_df["group_id"].values

            for vec_name in VEC_NAMES:
                for model_name in MODELS:
                    best_est, best_params = fit_tuned_pipeline(vec_name, model_name, X_sub, y_sub, g_sub)
                    preds_va = best_est.predict(X_va_all)
                    per_rep_f1 = {
                        rep: round(float(f1_score(y_va_all[reps_va == rep], preds_va[reps_va == rep], average="macro")), 4)
                        for rep in REPS
                    }
                    eq_records.append({
                        "regime": reg_name,
                        "seed": int(seed),
                        "vectorizer": vec_name,
                        "model": model_name,
                        "best_params": json.dumps(best_params),
                        **prov,
                        "val_accuracy": round(float(accuracy_score(y_va_all, preds_va)), 4),
                        "val_macro_f1": round(float(f1_score(y_va_all, preds_va, average="macro")), 4),
                        "val_weighted_f1": round(float(f1_score(y_va_all, preds_va, average="weighted")), 4),
                        "val_f1_gurmukhi": per_rep_f1["gurmukhi"],
                        "val_f1_romanized": per_rep_f1["romanized"],
                        "val_f1_code_mixed": per_rep_f1["code_mixed"],
                    })
            print(
                f"[EQUAL-BUDGET DONE] {reg_name:22s} seed={seed} | n={prov['n_utterances']} "
                f"g={prov['n_unique_groups']} hum={prov['human_independent_n']} ({prov['human_pct']}%)"
            )

        eq_ckpt.write_text(json.dumps(eq_records, indent=2), encoding="utf-8")
        print(f"Equal-budget experiments finished in {time.perf_counter() - t0:.2f}s.")

    eq_df = pd.DataFrame(eq_records)
    eq_df.to_csv(TAB_DIR / "p4_equal_budget_val.csv", index=False, encoding="utf-8")

    agg_rows = []
    for (reg_name, vec_name, model_name), grp in eq_df.groupby(["regime", "vectorizer", "model"]):
        agg_rows.append({
            "regime": reg_name,
            "vectorizer": vec_name,
            "model": model_name,
            "n_seeds": int(len(grp)),
            "n_utterances": int(grp["n_utterances"].iloc[0]),
            "n_unique_groups": int(grp["n_unique_groups"].iloc[0]),
            "human_pct_mean": round(float(grp["human_pct"].mean()), 2),
            "human_pct_min": round(float(grp["human_pct"].min()), 2),
            "human_pct_max": round(float(grp["human_pct"].max()), 2),
            "provenance_delta_mean_pct": round(float(grp["provenance_delta_vs_full_train_pct"].mean()), 2),
            "val_accuracy_mean": round(float(grp["val_accuracy"].mean()), 4),
            "val_accuracy_std": round(float(grp["val_accuracy"].std(ddof=0)), 4),
            "val_macro_f1_mean": round(float(grp["val_macro_f1"].mean()), 4),
            "val_macro_f1_std": round(float(grp["val_macro_f1"].std(ddof=0)), 4),
            "val_f1_gurmukhi_mean": round(float(grp["val_f1_gurmukhi"].mean()), 4),
            "val_f1_romanized_mean": round(float(grp["val_f1_romanized"].mean()), 4),
            "val_f1_code_mixed_mean": round(float(grp["val_f1_code_mixed"].mean()), 4),
        })
    eq_summary_df = pd.DataFrame(agg_rows)

    (TAB_DIR / "p4_equal_budget_val.json").write_text(
        json.dumps(
            {
                "phase": "P4-PartB2",
                "sealed_test_touched": False,
                "full_train_human_pct": full_human_pct,
                "seeds": SEEDS,
                "summary": agg_rows,
                "per_seed_runs": eq_records,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    plot_transfer_heatmaps(t_df, FIG_DIR / "p4_transfer_matrix_heatmap.png")
    plot_equal_budget(eq_summary_df, t_df, FIG_DIR / "p4_equal_budget_comparison.png")

    print("\n=== P4 TRANSFER & EQUAL-BUDGET SUMMARY (char_tfidf) ===")
    for row in [r for r in transfer_summary if r["vectorizer"] == "char_tfidf"]:
        print(
            f"  TRANSFER {row['model']:19s} | InRep={row['in_rep_mean_f1']:.3f} | "
            f"SameScriptX={row['same_script_cross_mean_f1']:.3f} | CrossScript={row['cross_script_mean_f1']:.3f} "
            f"(0-vec={row['cross_script_mean_zero_vec']*100:.1f}%)"
        )
    print("\n=== EQUAL-BUDGET MIXED vs FULL (char_tfidf, Logistic Regression & Linear SVM) ===")
    for m in ["Logistic Regression", "Linear SVM", "Naive Bayes"]:
        for reg in ["mixed_105_1per_group", "mixed_105_35groups", "mixed_315_all"]:
            r = eq_summary_df[
                (eq_summary_df["vectorizer"] == "char_tfidf")
                & (eq_summary_df["model"] == m)
                & (eq_summary_df["regime"] == reg)
            ].iloc[0]
            print(
                f"  {m:19s} | {reg:20s} | F1={r['val_macro_f1_mean']:.4f}±{r['val_macro_f1_std']:.4f} | "
                f"Acc={r['val_accuracy_mean']:.4f} | Hum%={r['human_pct_mean']:.1f}%"
            )


if __name__ == "__main__":
    main()
