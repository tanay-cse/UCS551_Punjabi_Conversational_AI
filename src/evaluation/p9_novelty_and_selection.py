"""P9: Research Novelty Experiments & Pre-Test Model Selection.

Covers:
- Part A: 3x3 Cross-Representation Transfer for shortlisted pure NumPy DNNs vs. frozen P4 ML.
- Part B: Equal-Budget Mixed-Representation Training (105u single vs 105u/105g diverse vs
          105u/35g parallel vs 315u/105g full) for shortlisted DNNs vs. frozen P4 ML.
- Part C: Semantic Prediction Consistency across val.csv group_id triplets (all 6 principal candidates).
- Part D: Comparative Efficiency (end-to-end & model-only timing, serialized size, param counts)
          and Exploratory Paired Group-Level Bootstrap 95% CIs (B=2000, seed=42).
- Part E: Frozen pre-test selection config & proposed P10 evaluation protocol JSON.

Strict integrity guardrail:
- NEVER opens, reads, or references data/splits/test_SEALED.csv.
- Never modifies or overwrites any P0-P8 artifact.
"""

from __future__ import annotations

import argparse
import json
import pickle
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
from sklearn.feature_selection import chi2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.p4_transfer_and_equal_budget import (
    provenance_stats,
    sample_mixed_105_1per_group,
    sample_mixed_105_35groups,
)
from src.models.p5_verify_and_baseline import CLASS_TO_IDX, CLASSES
from src.models.scratch_dnn import ScratchDNN
from src.optimization.optimizers import create_optimizer
from src.optimization.regularization import train_regularized_dnn
from src.preprocessing.p2_features import compute_oov_and_zero_rates, normalize_text
from src.preprocessing.p3_feature_experiments import REPS, SafeSelectKBest, WORD_PATTERN

TRAIN_CSV = ROOT / "data/splits/train.csv"
VAL_CSV = ROOT / "data/splits/val.csv"
P4_TRANSFER_CSV = ROOT / "results/tables/p4_transfer_matrix_val.csv"
P4_EQ_JSON = ROOT / "results/tables/p4_equal_budget_val.json"
CKPT_DIR = ROOT / "results/tables/p9_checkpoints"
TAB_DIR = ROOT / "results/tables"
FIG_DIR = ROOT / "results/figures"
CFG_DIR = ROOT / "configs"

SEEDS = [42, 43, 44, 45, 46]
VEC_NAMES = ["word_tfidf", "char_tfidf"]
NUM_CLASSES = 5
BOOTSTRAP_B = 2000

DNN_CANDIDATES = [
    {
        "model_id": "dnn_adam_unreg",
        "label": "DNN Adam (Unreg, 64-32)",
        "hidden_dims": [64, 32],
        "activation": "tanh",
        "init": "he",
        "opt_type": "adam",
        "opt_kwargs": {"lr": 0.0001, "beta1": 0.9, "beta2": 0.999, "eps": 1e-8},
        "batch_size": 32,
        "epochs": 150,
        "l1_lambda": 0.0,
        "l2_lambda": 0.0,
        "dropout_rate": 0.0,
    },
    {
        "model_id": "dnn_adam_l2",
        "label": "DNN Adam (L2=1e-2, 64-32)",
        "hidden_dims": [64, 32],
        "activation": "tanh",
        "init": "he",
        "opt_type": "adam",
        "opt_kwargs": {"lr": 0.0001, "beta1": 0.9, "beta2": 0.999, "eps": 1e-8},
        "batch_size": 32,
        "epochs": 150,
        "l1_lambda": 0.0,
        "l2_lambda": 0.01,
        "dropout_rate": 0.0,
    },
    {
        "model_id": "dnn_compact_mbgd_es",
        "label": "DNN Compact MBGD (ES-Refit 86ep, 32-16)",
        "hidden_dims": [32, 16],
        "activation": "tanh",
        "init": "he",
        "opt_type": "minibatch_gd",
        "opt_kwargs": {"lr": 0.1},
        "batch_size": 32,
        "epochs": 86,
        "l1_lambda": 0.0,
        "l2_lambda": 0.0,
        "dropout_rate": 0.0,
    },
]

ML_CANDIDATES = [
    {"model_id": "ml_naive_bayes", "label": "Naive Bayes (alpha=0.1)", "p4_name": "Naive Bayes"},
    {"model_id": "ml_linear_svm", "label": "Linear SVM (C=2.0)", "p4_name": "Linear SVM"},
    {"model_id": "ml_logistic_regression", "label": "Logistic Regression (C=10.0)", "p4_name": "Logistic Regression"},
]


def make_ml_estimator(model_id: str):
    if model_id == "ml_naive_bayes":
        return MultinomialNB(alpha=0.1)
    if model_id == "ml_linear_svm":
        return LinearSVC(C=2.0, random_state=42, max_iter=3000)
    if model_id == "ml_logistic_regression":
        return LogisticRegression(C=10.0, max_iter=1000, random_state=42)
    raise ValueError(model_id)


def make_tfidf_and_selector(vec_name: str, k: int = 2000):
    if vec_name == "word_tfidf":
        vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), token_pattern=WORD_PATTERN, sublinear_tf=True)
    elif vec_name == "char_tfidf":
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    else:
        raise ValueError(vec_name)
    sel = SafeSelectKBest(score_func=chi2, k=k)
    return vec, sel


def fit_source_features(vec_name: str, train_texts: list[str], y_train: np.ndarray, k: int = 2000):
    """Fit vectorizer + Chi2(min(k, vocab)) strictly on train_texts ONLY."""
    vec, sel = make_tfidf_and_selector(vec_name, k=k)
    X_tr_sp = vec.fit_transform(train_texts)
    raw_vocab = int(len(vec.vocabulary_))
    X_tr = sel.fit_transform(X_tr_sp, y_train).toarray().astype(np.float64)
    return vec, sel, X_tr, raw_vocab, int(X_tr.shape[1])


def train_dnn_once(cfg: dict, X_tr: np.ndarray, y_tr: np.ndarray, seed: int) -> tuple[ScratchDNN, dict]:
    model = ScratchDNN(
        input_dim=X_tr.shape[1],
        hidden_dims=cfg["hidden_dims"],
        output_dim=NUM_CLASSES,
        activation=cfg["activation"],
        init=cfg["init"],
        seed=seed,
    )
    opt = create_optimizer(cfg["opt_type"], **cfg["opt_kwargs"])
    out = train_regularized_dnn(
        model=model,
        optimizer=opt,
        X_train=X_tr,
        y_train=y_tr,
        batch_size=cfg["batch_size"],
        epochs=cfg["epochs"],
        seed=seed,
        l1_lambda=cfg["l1_lambda"],
        l2_lambda=cfg["l2_lambda"],
        dropout_rate=cfg["dropout_rate"],
        early_stopping=None,
    )
    return model, out


def compute_triplet_consistency(df_val: pd.DataFrame, preds: np.ndarray) -> dict:
    """Compute exact group_id triplet prediction consistency on val.csv (23 groups)."""
    tmp = pd.DataFrame({
        "group_id": df_val["group_id"].values,
        "intent": df_val["intent"].values,
        "rep": df_val["linguistic_representation"].values,
        "y_true": df_val["intent"].map(CLASS_TO_IDX).values,
        "y_pred": preds,
    })

    n_groups = 0
    all3_corr = 0
    all3_incorr = 0
    partial = 0
    all_dis = 0
    pw = {"gur_rom": 0, "gur_cm": 0, "rom_cm": 0}
    per_intent: dict[str, dict] = {c: {"n": 0, "all3_corr": 0, "all3_incorr": 0, "partial": 0, "all_dis": 0} for c in CLASSES}

    for gid, grp in tmp.groupby("group_id"):
        assert len(grp) == 3
        by_rep = {r["rep"]: int(r["y_pred"]) for _, r in grp.iterrows()}
        yt = int(grp["y_true"].iloc[0])
        iname = str(grp["intent"].iloc[0])
        pg, pr, pc = by_rep["gurmukhi"], by_rep["romanized"], by_rep["code_mixed"]
        uniq = len({pg, pr, pc})
        n_groups += 1
        per_intent[iname]["n"] += 1

        if pg == pr:
            pw["gur_rom"] += 1
        if pg == pc:
            pw["gur_cm"] += 1
        if pr == pc:
            pw["rom_cm"] += 1

        if uniq == 1:
            if pg == yt:
                all3_corr += 1
                per_intent[iname]["all3_corr"] += 1
            else:
                all3_incorr += 1
                per_intent[iname]["all3_incorr"] += 1
        elif uniq == 2:
            partial += 1
            per_intent[iname]["partial"] += 1
        else:
            all_dis += 1
            per_intent[iname]["all_dis"] += 1

    per_rep = {}
    for rep in REPS:
        sub = tmp[tmp["rep"] == rep]
        per_rep[rep] = {
            "accuracy": round(float(accuracy_score(sub["y_true"], sub["y_pred"])), 4),
            "macro_f1": round(float(f1_score(sub["y_true"], sub["y_pred"], average="macro", labels=list(range(NUM_CLASSES)), zero_division=0)), 4),
        }

    overall_cons = (all3_corr + all3_incorr) / n_groups
    return {
        "n_groups": n_groups,
        "overall_consistency_rate": round(overall_cons, 4),
        "all_three_correct_rate": round(all3_corr / n_groups, 4),
        "consistent_incorrect_rate": round(all3_incorr / n_groups, 4),
        "partial_agreement_rate": round(partial / n_groups, 4),
        "all_disagree_rate": round(all_dis / n_groups, 4),
        "agree_gur_rom": round(pw["gur_rom"] / n_groups, 4),
        "agree_gur_cm": round(pw["gur_cm"] / n_groups, 4),
        "agree_rom_cm": round(pw["rom_cm"] / n_groups, 4),
        "per_rep": per_rep,
        "per_intent": per_intent,
    }


def group_bootstrap_ci(
    val_df: pd.DataFrame,
    preds_map: dict[str, np.ndarray],
    pairs: list[tuple[str, str]],
    n_boot: int = BOOTSTRAP_B,
    seed: int = 42,
) -> dict:
    """Paired group-level bootstrap resampling the 23 group_ids (NOT 69 utt. independently)."""
    rng = np.random.default_rng(seed)
    gids = sorted(val_df["group_id"].unique().tolist())
    y_true = val_df["intent"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    gid_to_idx = {g: np.where(val_df["group_id"].values == g)[0] for g in gids}
    labels = list(range(NUM_CLASSES))

    boot_scores = {k: np.empty(n_boot, dtype=np.float64) for k in preds_map}
    for b in range(n_boot):
        drawn = rng.choice(gids, size=len(gids), replace=True)
        idx = np.concatenate([gid_to_idx[g] for g in drawn])
        yt_b = y_true[idx]
        for k, p in preds_map.items():
            boot_scores[k][b] = f1_score(yt_b, p[idx], average="macro", labels=labels, zero_division=0)

    single = {}
    for k, arr in boot_scores.items():
        pt = float(f1_score(y_true, preds_map[k], average="macro", labels=labels, zero_division=0))
        lo, hi = np.percentile(arr, [2.5, 97.5])
        single[k] = {"point_macro_f1": round(pt, 4), "ci_low_95": round(float(lo), 4), "ci_high_95": round(float(hi), 4)}

    paired = {}
    for a, b in pairs:
        diff = boot_scores[a] - boot_scores[b]
        pt = float(single[a]["point_macro_f1"] - single[b]["point_macro_f1"])
        lo, hi = np.percentile(diff, [2.5, 97.5])
        paired[f"{a}__minus__{b}"] = {
            "point_delta": round(pt, 4),
            "ci_low_95": round(float(lo), 4),
            "ci_high_95": round(float(hi), 4),
            "crosses_zero": bool(lo <= 0.0 <= hi),
        }
    return {"n_boot": n_boot, "n_groups": len(gids), "single_model_ci": single, "paired_deltas": paired}


def make_plots(
    dnn_t_df: pd.DataFrame,
    eq_comp_df: pd.DataFrame,
    cons_df: pd.DataFrame,
    eff_df: pd.DataFrame,
    boot_info: dict,
) -> None:
    sns.set_theme(style="whitegrid")
    rep_lbl = {"gurmukhi": "Gurmukhi", "romanized": "Romanized", "code_mixed": "Code-Mixed"}

    # 1. DNN 3x3 Transfer Heatmaps (word_tfidf vs char_tfidf x 3 DNNs)
    fig, axes = plt.subplots(2, 3, figsize=(16.0, 9.2))
    for r_i, vec_name in enumerate(VEC_NAMES):
        for c_i, cfg in enumerate(DNN_CANDIDATES):
            ax = axes[r_i, c_i]
            sub = dnn_t_df[(dnn_t_df["vectorizer"] == vec_name) & (dnn_t_df["model_id"] == cfg["model_id"])]
            piv_f1 = sub.pivot(index="source_rep", columns="target_rep", values="val_macro_f1_mean").reindex(index=REPS, columns=REPS)
            piv_z = sub.pivot(index="source_rep", columns="target_rep", values="all_zero_vector_rate").reindex(index=REPS, columns=REPS)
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
                cbar=(c_i == 2),
                xticklabels=[rep_lbl[r] for r in REPS],
                yticklabels=[rep_lbl[r] for r in REPS],
                ax=ax,
                linewidths=0.8,
            )
            ax.set_title(f"{cfg['model_id']} | {vec_name}", fontsize=10.2, fontweight="bold")
            ax.set_xlabel("Target Val Rep" if r_i == 1 else "")
            ax.set_ylabel("Source Train Rep (n=105)" if c_i == 0 else "")
    fig.suptitle("P9: DNN 3x3 Cross-Representation Transfer Matrix (5-Seed Mean Val Macro-F1 & All-Zero %)", fontsize=13.0, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "p9_dnn_transfer_heatmaps.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. Equal-Budget Mixed Training: ML vs DNN
    fig, axes = plt.subplots(1, 2, figsize=(16.0, 5.6), sharey=True)
    reg_order = ["single_rep_105u", "mixed_105_1per_group", "mixed_105_35groups", "mixed_315_all"]
    reg_lbls = {
        "single_rep_105u": "Single-Rep Avg (105u)",
        "mixed_105_1per_group": "Mixed Diverse (105u/105g)",
        "mixed_105_35groups": "Mixed Parallel (105u/35g)",
        "mixed_315_all": "Full Mixed (315u/105g)",
    }
    for ax, vec_name in zip(axes, VEC_NAMES):
        sub = eq_comp_df[eq_comp_df["vectorizer"] == vec_name].copy()
        sub["regime_lbl"] = sub["regime"].map(reg_lbls)
        sns.barplot(
            data=sub,
            x="model_id",
            y="val_macro_f1_mean",
            hue="regime_lbl",
            hue_order=[reg_lbls[r] for r in reg_order],
            ax=ax,
            palette="Set2",
        )
        ax.set_ylim(0.0, 0.92)
        ax.set_title(f"{vec_name}: Equal-Budget Mixed vs. Single-Rep vs. Full", fontsize=11.0, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("Overall Val Macro-F1 (n=69)" if vec_name == VEC_NAMES[0] else "")
        ax.tick_params(axis="x", rotation=22)
        ax.legend(fontsize=7.8, loc="upper left", frameon=True)
    fig.suptitle("P9 (RQ3): Equal-Budget Mixed-Representation Training — Traditional ML vs. Pure NumPy DNN", fontsize=13.0, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "p9_equal_budget_ml_vs_dnn.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3. Semantic Prediction Consistency
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.4))
    x = np.arange(len(cons_df))
    c_corr = cons_df["all_three_correct_rate"].to_numpy()
    c_inc = cons_df["consistent_incorrect_rate"].to_numpy()
    c_part = cons_df["partial_agreement_rate"].to_numpy()
    c_dis = cons_df["all_disagree_rate"].to_numpy()

    axes[0].bar(x, c_corr, label="All-3 Correct", color="#55A868")
    axes[0].bar(x, c_inc, bottom=c_corr, label="Consistent Incorrect", color="#C44E52")
    axes[0].bar(x, c_part, bottom=c_corr + c_inc, label="Partial (2-of-3 Agree)", color="#DD8452")
    axes[0].bar(x, c_dis, bottom=c_corr + c_inc + c_part, label="All-3 Disagree", color="#8C8C8C")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(cons_df["model_id"], rotation=22, ha="right", fontsize=8.6)
    axes[0].set_ylim(0.0, 1.05)
    axes[0].set_ylabel("Fraction of Val Triplets (n=23 groups)")
    axes[0].set_title("Triplet Outcome Breakdown (Consistent Correct vs. Incorrect)", fontsize=10.8, fontweight="bold")
    axes[0].legend(fontsize=8.0, loc="lower left", frameon=True)

    pw_piv = cons_df.set_index("model_id")[["agree_gur_rom", "agree_gur_cm", "agree_rom_cm"]]
    pw_piv.columns = ["Gur <-> Rom", "Gur <-> CM", "Rom <-> CM"]
    sns.heatmap(pw_piv, annot=True, fmt=".2f", cmap="YlGnBu", vmin=0.4, vmax=1.0, ax=axes[1], linewidths=0.8)
    axes[1].set_title("Pairwise Prediction Agreement Across Representations", fontsize=10.8, fontweight="bold")
    axes[1].set_ylabel("")
    fig.suptitle("P9: Semantic Prediction Consistency Across Val group_id Triplets (char_tfidf + chi2_k2000)", fontsize=13.0, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "p9_semantic_consistency.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 4. Efficiency & Exploratory Paired Group-Bootstrap CIs
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.4))
    y_pos = np.arange(len(eff_df))
    pts, lo_e, hi_e = [], [], []
    for _, r in eff_df.iterrows():
        bi = boot_info["single_model_ci"][r["model_id"]]
        pts.append(bi["point_macro_f1"])
        lo_e.append(max(0.0, bi["point_macro_f1"] - bi["ci_low_95"]))
        hi_e.append(max(0.0, bi["ci_high_95"] - bi["point_macro_f1"]))
    axes[0].errorbar(pts, y_pos, xerr=[lo_e, hi_e], fmt="o", markersize=8, capsize=4, color="#1f77b4", ecolor="#333333", elinewidth=1.6)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([f"{r['model_id']}\n(seed SD={r['val_f1_seed_sd']:.3f})" for _, r in eff_df.iterrows()], fontsize=8.4)
    axes[0].set_xlim(0.45, 0.98)
    axes[0].set_xlabel("Val Macro-F1 with 95% Group-Bootstrap CI (B=2000, n=23 groups)")
    axes[0].set_title("Exploratory Group-Bootstrap CIs (Seed SD Shown Separately)", fontsize=10.6, fontweight="bold")

    axes[1].scatter(eff_df["e2e_train_time_ms_median"], eff_df["serialized_full_kb"], s=180, color="#55A868", edgecolor="black", linewidth=0.8)
    for _, r in eff_df.iterrows():
        axes[1].annotate(r["model_id"], (r["e2e_train_time_ms_median"], r["serialized_full_kb"]), xytext=(6, 4), textcoords="offset points", fontsize=8.0)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("End-to-End Train Time Median (ms, log scale)")
    axes[1].set_ylabel("Serialized Full Pipeline Size (KB)")
    axes[1].set_title("Training Time vs. Serialized Deployment Size", fontsize=10.6, fontweight="bold")

    fig.suptitle("P9: Statistical Uncertainty (Group Bootstrap) & Computational Efficiency", fontsize=13.0, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "p9_efficiency_and_bootstrap.png", dpi=150, bbox_inches="tight")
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
    CFG_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(TRAIN_CSV, encoding="utf-8")
    val_df = pd.read_csv(VAL_CSV, encoding="utf-8")
    assert len(train_df) == 315 and train_df["group_id"].nunique() == 105
    assert len(val_df) == 69 and (val_df["ai_assisted"] == False).all()

    train_df["norm_text"] = train_df["text"].apply(normalize_text)
    val_df["norm_text"] = val_df["text"].apply(normalize_text)
    y_tr_all = train_df["intent"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    y_va_all = val_df["intent"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    reps_va = val_df["linguistic_representation"].values
    full_human_pct = round(100.0 * float((train_df["ai_assisted"] == False).mean()), 2)

    # ------------------------------------------------------------------
    # PART A: DNN 3x3 Cross-Representation Transfer (Source-Only Fit)
    # ------------------------------------------------------------------
    dnn_transfer_rows = []
    for vec_name in VEC_NAMES:
        for src_rep in REPS:
            src_df = train_df[train_df["linguistic_representation"] == src_rep].copy()
            X_src_texts = src_df["norm_text"].tolist()
            y_src = src_df["intent"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
            vec, sel, X_src, raw_vocab, eff_dim = fit_source_features(vec_name, X_src_texts, y_src, k=2000)

            for cfg in DNN_CANDIDATES:
                ckpt = CKPT_DIR / f"transfer_{vec_name}_{cfg['model_id']}_{src_rep}.json"
                if ckpt.exists() and not args.force:
                    rows = json.loads(ckpt.read_text(encoding="utf-8"))
                else:
                    # Pre-transform val targets using strictly source-fit vec+sel
                    tgt_data = {}
                    for tgt_rep in REPS:
                        mask = reps_va == tgt_rep
                        X_t_texts = val_df.loc[mask, "norm_text"].tolist()
                        oov_info = compute_oov_and_zero_rates(vec, X_t_texts)
                        X_t_mat = sel.transform(vec.transform(X_t_texts)).toarray().astype(np.float64)
                        tgt_data[tgt_rep] = (X_t_mat, y_va_all[mask], oov_info)
                    X_va_full = sel.transform(vec.transform(val_df["norm_text"].tolist())).toarray().astype(np.float64)

                    per_tgt_f1 = {t: [] for t in REPS}
                    per_tgt_acc = {t: [] for t in REPS}
                    overall_f1s = []
                    param_count = None
                    for seed in SEEDS:
                        model, _ = train_dnn_once(cfg, X_src, y_src, seed)
                        param_count = model.count_parameters()
                        ov_p = model.predict(X_va_full)
                        overall_f1s.append(float(f1_score(y_va_all, ov_p, average="macro", labels=list(range(NUM_CLASSES)), zero_division=0)))
                        for tgt_rep in REPS:
                            Xm, ym, _ = tgt_data[tgt_rep]
                            tp = model.predict(Xm)
                            per_tgt_f1[tgt_rep].append(float(f1_score(ym, tp, average="macro", labels=list(range(NUM_CLASSES)), zero_division=0)))
                            per_tgt_acc[tgt_rep].append(float(accuracy_score(ym, tp)))

                    rows = []
                    for tgt_rep in REPS:
                        _, _, oov_info = tgt_data[tgt_rep]
                        rows.append({
                            "vectorizer": vec_name,
                            "model_id": cfg["model_id"],
                            "source_rep": src_rep,
                            "target_rep": tgt_rep,
                            "source_vocab_raw": raw_vocab,
                            "effective_feature_dim": eff_dim,
                            "parameter_count": param_count,
                            "word_oov_rate": oov_info["word_oov_rate"],
                            "all_zero_vector_rate": oov_info["all_zero_rate"],
                            "val_accuracy_mean": round(float(np.mean(per_tgt_acc[tgt_rep])), 4),
                            "val_macro_f1_mean": round(float(np.mean(per_tgt_f1[tgt_rep])), 4),
                            "val_macro_f1_std": round(float(np.std(per_tgt_f1[tgt_rep])), 4),
                            "source_overall_val_f1_mean": round(float(np.mean(overall_f1s)), 4),
                        })
                    ckpt.write_text(json.dumps(rows, indent=2), encoding="utf-8")
                dnn_transfer_rows.extend(rows)
        print(f"[PART A TRANSFER DONE] {vec_name}")

    dnn_t_df = pd.DataFrame(dnn_transfer_rows)
    dnn_t_df.to_csv(TAB_DIR / "p9_dnn_transfer_matrix_val.csv", index=False, encoding="utf-8")
    (TAB_DIR / "p9_dnn_transfer_matrix_val.json").write_text(json.dumps({"sealed_test_touched": False, "rows": dnn_transfer_rows}, indent=2), encoding="utf-8")

    # Combine with frozen P4 ML transfer summary
    p4_t_df = pd.read_csv(P4_TRANSFER_CSV, encoding="utf-8")
    t_comp_rows = []
    for vec_name in VEC_NAMES:
        for mc in ML_CANDIDATES:
            sub = p4_t_df[(p4_t_df["vectorizer"] == vec_name) & (p4_t_df["model"] == mc["p4_name"])]
            diag = sub[sub["source_rep"] == sub["target_rep"]]["val_macro_f1"].mean()
            cross_s = sub[((sub["source_rep"] == "gurmukhi") & (sub["target_rep"] != "gurmukhi")) | ((sub["source_rep"] != "gurmukhi") & (sub["target_rep"] == "gurmukhi"))]
            same_s = sub[((sub["source_rep"] == "romanized") & (sub["target_rep"] == "code_mixed")) | ((sub["source_rep"] == "code_mixed") & (sub["target_rep"] == "romanized"))]
            ov = sub.groupby("source_rep")["source_overall_val_macro_f1"].first().mean()
            t_comp_rows.append({
                "vectorizer": vec_name, "model_id": mc["model_id"], "family": "Traditional ML (P4 Frozen)",
                "in_rep_f1": round(float(diag), 4), "same_script_cross_f1": round(float(same_s["val_macro_f1"].mean()), 4),
                "cross_script_f1": round(float(cross_s["val_macro_f1"].mean()), 4),
                "cross_script_zero_vec": round(float(cross_s["all_zero_vector_rate"].mean()), 4),
                "single_rep_avg_overall_f1": round(float(ov), 4),
            })
        for dc in DNN_CANDIDATES:
            sub = dnn_t_df[(dnn_t_df["vectorizer"] == vec_name) & (dnn_t_df["model_id"] == dc["model_id"])]
            diag = sub[sub["source_rep"] == sub["target_rep"]]["val_macro_f1_mean"].mean()
            cross_s = sub[((sub["source_rep"] == "gurmukhi") & (sub["target_rep"] != "gurmukhi")) | ((sub["source_rep"] != "gurmukhi") & (sub["target_rep"] == "gurmukhi"))]
            same_s = sub[((sub["source_rep"] == "romanized") & (sub["target_rep"] == "code_mixed")) | ((sub["source_rep"] == "code_mixed") & (sub["target_rep"] == "romanized"))]
            ov = sub.groupby("source_rep")["source_overall_val_f1_mean"].first().mean()
            t_comp_rows.append({
                "vectorizer": vec_name, "model_id": dc["model_id"], "family": "Scratch NumPy DNN (P9)",
                "in_rep_f1": round(float(diag), 4), "same_script_cross_f1": round(float(same_s["val_macro_f1_mean"].mean()), 4),
                "cross_script_f1": round(float(cross_s["val_macro_f1_mean"].mean()), 4),
                "cross_script_zero_vec": round(float(cross_s["all_zero_vector_rate"].mean()), 4),
                "single_rep_avg_overall_f1": round(float(ov), 4),
            })
    t_comp_df = pd.DataFrame(t_comp_rows)
    t_comp_df.to_csv(TAB_DIR / "p9_transfer_ml_vs_dnn.csv", index=False, encoding="utf-8")

    # ------------------------------------------------------------------
    # PART B: Equal-Budget Mixed-Representation Training (DNN vs Frozen P4 ML)
    # ------------------------------------------------------------------
    dnn_eq_rows = []
    for vec_name in VEC_NAMES:
        for reg_name in ["mixed_105_1per_group", "mixed_105_35groups", "mixed_315_all"]:
            for cfg in DNN_CANDIDATES:
                ckpt = CKPT_DIR / f"eq_{vec_name}_{reg_name}_{cfg['model_id']}.json"
                if ckpt.exists() and not args.force:
                    rec = json.loads(ckpt.read_text(encoding="utf-8"))
                else:
                    f1s, accs, hum_pcts, eff_dims, params_l = [], [], [], [], []
                    for seed in SEEDS:
                        if reg_name == "mixed_105_1per_group":
                            sub_df = sample_mixed_105_1per_group(train_df, seed)
                        elif reg_name == "mixed_105_35groups":
                            sub_df = sample_mixed_105_35groups(train_df, seed)
                        else:
                            sub_df = train_df.copy()
                        prov = provenance_stats(sub_df, full_human_pct)
                        y_sub = sub_df["intent"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
                        vec, sel, X_sub, _, eff_dim = fit_source_features(vec_name, sub_df["norm_text"].tolist(), y_sub, k=2000)
                        X_va = sel.transform(vec.transform(val_df["norm_text"].tolist())).toarray().astype(np.float64)
                        model, _ = train_dnn_once(cfg, X_sub, y_sub, seed)
                        preds = model.predict(X_va)
                        f1s.append(float(f1_score(y_va_all, preds, average="macro", labels=list(range(NUM_CLASSES)), zero_division=0)))
                        accs.append(float(accuracy_score(y_va_all, preds)))
                        hum_pcts.append(prov["human_pct"])
                        eff_dims.append(eff_dim)
                        params_l.append(model.count_parameters())
                    rec = {
                        "vectorizer": vec_name,
                        "regime": reg_name,
                        "model_id": cfg["model_id"],
                        "n_utterances": 315 if reg_name == "mixed_315_all" else 105,
                        "n_unique_groups": 35 if reg_name == "mixed_105_35groups" else 105,
                        "effective_feature_dim_mean": round(float(np.mean(eff_dims)), 1),
                        "parameter_count_mean": int(round(float(np.mean(params_l)))),
                        "human_pct_mean": round(float(np.mean(hum_pcts)), 2),
                        "provenance_delta_vs_full_pct": round(float(np.mean(hum_pcts) - full_human_pct), 2),
                        "val_accuracy_mean": round(float(np.mean(accs)), 4),
                        "val_macro_f1_mean": round(float(np.mean(f1s)), 4),
                        "val_macro_f1_std": round(float(np.std(f1s)), 4),
                    }
                    ckpt.write_text(json.dumps(rec, indent=2), encoding="utf-8")
                dnn_eq_rows.append(rec)
        print(f"[PART B EQUAL-BUDGET DONE] {vec_name}")

    dnn_eq_df = pd.DataFrame(dnn_eq_rows)
    dnn_eq_df.to_csv(TAB_DIR / "p9_dnn_equal_budget_val.csv", index=False, encoding="utf-8")
    (TAB_DIR / "p9_dnn_equal_budget_val.json").write_text(json.dumps({"sealed_test_touched": False, "rows": dnn_eq_rows}, indent=2), encoding="utf-8")

    # Merge with frozen P4 ML equal-budget results for side-by-side comparison
    p4_eq = json.loads(P4_EQ_JSON.read_text(encoding="utf-8"))["summary"]
    eq_comp_rows = []
    for vec_name in VEC_NAMES:
        for mc in ML_CANDIDATES:
            sr_f1 = t_comp_df[(t_comp_df["vectorizer"] == vec_name) & (t_comp_df["model_id"] == mc["model_id"])].iloc[0]["single_rep_avg_overall_f1"]
            eq_comp_rows.append({"vectorizer": vec_name, "model_id": mc["model_id"], "regime": "single_rep_105u", "val_macro_f1_mean": float(sr_f1), "val_macro_f1_std": 0.0, "human_pct_mean": full_human_pct})
            for r in p4_eq:
                if r["vectorizer"] == vec_name and r["model"] == mc["p4_name"]:
                    eq_comp_rows.append({"vectorizer": vec_name, "model_id": mc["model_id"], "regime": r["regime"], "val_macro_f1_mean": float(r["val_macro_f1_mean"]), "val_macro_f1_std": float(r["val_macro_f1_std"]), "human_pct_mean": float(r["human_pct_mean"])})
        for dc in DNN_CANDIDATES:
            sr_f1 = t_comp_df[(t_comp_df["vectorizer"] == vec_name) & (t_comp_df["model_id"] == dc["model_id"])].iloc[0]["single_rep_avg_overall_f1"]
            eq_comp_rows.append({"vectorizer": vec_name, "model_id": dc["model_id"], "regime": "single_rep_105u", "val_macro_f1_mean": float(sr_f1), "val_macro_f1_std": 0.0, "human_pct_mean": full_human_pct})
            for r in dnn_eq_rows:
                if r["vectorizer"] == vec_name and r["model_id"] == dc["model_id"]:
                    eq_comp_rows.append({"vectorizer": vec_name, "model_id": dc["model_id"], "regime": r["regime"], "val_macro_f1_mean": float(r["val_macro_f1_mean"]), "val_macro_f1_std": float(r["val_macro_f1_std"]), "human_pct_mean": float(r["human_pct_mean"])})
    eq_comp_df = pd.DataFrame(eq_comp_rows)
    eq_comp_df.to_csv(TAB_DIR / "p9_equal_budget_ml_vs_dnn.csv", index=False, encoding="utf-8")

    # ------------------------------------------------------------------
    # PART C & D: Semantic Consistency, Unified Timing/Size & Group Bootstrap
    # ------------------------------------------------------------------
    tr_texts = train_df["norm_text"].tolist()
    va_texts = val_df["norm_text"].tolist()
    vec_full, sel_full, X_tr_full, _, eff_dim_full = fit_source_features("char_tfidf", tr_texts, y_tr_all, k=2000)
    X_va_full = sel_full.transform(vec_full.transform(va_texts)).toarray().astype(np.float64)

    cons_rows = []
    cons_intent_rows = []
    eff_rows = []
    boot_preds_s42 = {}

    # Traditional ML candidates (3)
    for mc in ML_CANDIDATES:
        mid = mc["model_id"]
        e2e_tr_t, mod_tr_t, e2e_inf_t, mod_inf_t = [], [], [], []
        clf_final = None
        for _ in range(5):
            t0 = time.perf_counter()
            v_r, s_r, Xtr_r, _, _ = fit_source_features("char_tfidf", tr_texts, y_tr_all, k=2000)
            clf_r = make_ml_estimator(mid)
            tm0 = time.perf_counter()
            clf_r.fit(Xtr_r, y_tr_all)
            mod_tr_t.append((time.perf_counter() - tm0) * 1000.0)
            e2e_tr_t.append((time.perf_counter() - t0) * 1000.0)

            ti0 = time.perf_counter()
            Xva_r = s_r.transform(v_r.transform(va_texts)).toarray().astype(np.float64)
            tmi0 = time.perf_counter()
            _ = clf_r.predict(Xva_r)
            mod_inf_t.append((time.perf_counter() - tmi0) * 1000.0)
            e2e_inf_t.append((time.perf_counter() - ti0) * 1000.0)
            clf_final = clf_r

        preds = clf_final.predict(X_va_full)
        boot_preds_s42[mid] = preds
        c_info = compute_triplet_consistency(val_df, preds)
        cons_rows.append({"model_id": mid, **{k: v for k, v in c_info.items() if k not in ("per_rep", "per_intent")}, "gur_f1": c_info["per_rep"]["gurmukhi"]["macro_f1"], "rom_f1": c_info["per_rep"]["romanized"]["macro_f1"], "cm_f1": c_info["per_rep"]["code_mixed"]["macro_f1"]})
        for iname, d in c_info["per_intent"].items():
            cons_intent_rows.append({"model_id": mid, "intent": iname, **d})

        clf_kb = len(pickle.dumps(clf_final)) / 1024.0
        full_kb = len(pickle.dumps((vec_full, sel_full, clf_final))) / 1024.0
        if mid == "ml_naive_bayes":
            n_params = int(clf_final.feature_log_prob_.size + clf_final.class_log_prior_.size)
        else:
            n_params = int(clf_final.coef_.size + clf_final.intercept_.size)
        eff_rows.append({
            "model_id": mid, "family": "Traditional ML", "parameter_count": n_params,
            "serialized_model_kb": round(clf_kb, 2), "serialized_full_kb": round(full_kb, 2),
            "e2e_train_time_ms_median": round(float(np.median(e2e_tr_t)), 2),
            "model_train_time_ms_median": round(float(np.median(mod_tr_t)), 2),
            "e2e_infer_ms_median": round(float(np.median(e2e_inf_t)), 3),
            "model_infer_ms_median": round(float(np.median(mod_inf_t)), 3),
            "val_f1_seed_mean": round(float(f1_score(y_va_all, preds, average="macro")), 4),
            "val_f1_seed_sd": 0.0,
        })

    # DNN candidates (3, 5 seeds for consistency/seed SD; unified timing protocol)
    for dc in DNN_CANDIDATES:
        mid = dc["model_id"]
        e2e_tr_t, mod_tr_t, e2e_inf_t, mod_inf_t = [], [], [], []
        seed_f1s, seed_cons = [], []
        m_s42 = None
        for seed in SEEDS:
            t0 = time.perf_counter()
            v_r, s_r, Xtr_r, _, _ = fit_source_features("char_tfidf", tr_texts, y_tr_all, k=2000)
            tm0 = time.perf_counter()
            m_r, _ = train_dnn_once(dc, Xtr_r, y_tr_all, seed)
            mod_tr_t.append((time.perf_counter() - tm0) * 1000.0)
            e2e_tr_t.append((time.perf_counter() - t0) * 1000.0)

            ti0 = time.perf_counter()
            Xva_r = s_r.transform(v_r.transform(va_texts)).toarray().astype(np.float64)
            tmi0 = time.perf_counter()
            preds = m_r.predict(Xva_r)
            mod_inf_t.append((time.perf_counter() - tmi0) * 1000.0)
            e2e_inf_t.append((time.perf_counter() - ti0) * 1000.0)

            seed_f1s.append(float(f1_score(y_va_all, preds, average="macro", labels=list(range(NUM_CLASSES)), zero_division=0)))
            seed_cons.append(compute_triplet_consistency(val_df, preds))
            if seed == 42:
                m_s42 = m_r
                boot_preds_s42[mid] = preds

        c42 = seed_cons[0]
        cons_rows.append({
            "model_id": mid,
            "n_groups": c42["n_groups"],
            "overall_consistency_rate": round(float(np.mean([c["overall_consistency_rate"] for c in seed_cons])), 4),
            "all_three_correct_rate": round(float(np.mean([c["all_three_correct_rate"] for c in seed_cons])), 4),
            "consistent_incorrect_rate": round(float(np.mean([c["consistent_incorrect_rate"] for c in seed_cons])), 4),
            "partial_agreement_rate": round(float(np.mean([c["partial_agreement_rate"] for c in seed_cons])), 4),
            "all_disagree_rate": round(float(np.mean([c["all_disagree_rate"] for c in seed_cons])), 4),
            "agree_gur_rom": round(float(np.mean([c["agree_gur_rom"] for c in seed_cons])), 4),
            "agree_gur_cm": round(float(np.mean([c["agree_gur_cm"] for c in seed_cons])), 4),
            "agree_rom_cm": round(float(np.mean([c["agree_rom_cm"] for c in seed_cons])), 4),
            "gur_f1": round(float(np.mean([c["per_rep"]["gurmukhi"]["macro_f1"] for c in seed_cons])), 4),
            "rom_f1": round(float(np.mean([c["per_rep"]["romanized"]["macro_f1"] for c in seed_cons])), 4),
            "cm_f1": round(float(np.mean([c["per_rep"]["code_mixed"]["macro_f1"] for c in seed_cons])), 4),
        })
        for iname, d in c42["per_intent"].items():
            cons_intent_rows.append({"model_id": mid, "intent": iname, **d})

        clf_kb = len(pickle.dumps((m_s42.weights, m_s42.biases))) / 1024.0
        full_kb = len(pickle.dumps((vec_full, sel_full, m_s42.weights, m_s42.biases))) / 1024.0
        eff_rows.append({
            "model_id": mid, "family": "Scratch NumPy DNN", "parameter_count": m_s42.count_parameters(),
            "serialized_model_kb": round(clf_kb, 2), "serialized_full_kb": round(full_kb, 2),
            "e2e_train_time_ms_median": round(float(np.median(e2e_tr_t)), 2),
            "model_train_time_ms_median": round(float(np.median(mod_tr_t)), 2),
            "e2e_infer_ms_median": round(float(np.median(e2e_inf_t)), 3),
            "model_infer_ms_median": round(float(np.median(mod_inf_t)), 3),
            "val_f1_seed_mean": round(float(np.mean(seed_f1s)), 4),
            "val_f1_seed_sd": round(float(np.std(seed_f1s)), 4),
        })

    cons_df = pd.DataFrame(cons_rows)
    cons_df.to_csv(TAB_DIR / "p9_semantic_consistency_val.csv", index=False, encoding="utf-8")
    (TAB_DIR / "p9_semantic_consistency_val.json").write_text(json.dumps({"sealed_test_touched": False, "rows": cons_rows}, indent=2), encoding="utf-8")
    pd.DataFrame(cons_intent_rows).to_csv(TAB_DIR / "p9_semantic_consistency_per_intent.csv", index=False, encoding="utf-8")

    pairs = [
        ("dnn_adam_unreg", "ml_naive_bayes"),
        ("dnn_adam_unreg", "ml_linear_svm"),
        ("dnn_adam_l2", "ml_linear_svm"),
        ("dnn_compact_mbgd_es", "ml_naive_bayes"),
        ("dnn_adam_unreg", "dnn_compact_mbgd_es"),
    ]
    boot_info = group_bootstrap_ci(val_df, boot_preds_s42, pairs, n_boot=BOOTSTRAP_B, seed=42)
    eff_df = pd.DataFrame(eff_rows)
    eff_df.to_csv(TAB_DIR / "p9_comparative_efficiency_and_bootstrap.csv", index=False, encoding="utf-8")
    (TAB_DIR / "p9_comparative_efficiency_and_bootstrap.json").write_text(
        json.dumps({"sealed_test_touched": False, "efficiency": eff_rows, "group_bootstrap": boot_info}, indent=2),
        encoding="utf-8",
    )

    # ------------------------------------------------------------------
    # PART E: Frozen Pre-Test Selection & Proposed P10 Protocol
    # ------------------------------------------------------------------
    p10_protocol = {
        "protocol_version": "1.0.0",
        "sealed_test_opened_in_p9": False,
        "test_set_path": "data/splits/test_SEALED.csv",
        "expected_test_sha256": "706554b305143d5809663343789a475dc5afbaa6d811d4c3e92ddaaee97779af",
        "selection_criteria": [
            "Balanced 5-fold StratifiedGroupKFold CV Macro-F1 and held-out human val Macro-F1 (no test peeking)",
            "Cross-representation transfer robustness & group-triplet semantic consistency",
            "Generalization gap, training stability, parameter count, serialized size & latency",
        ],
        "seed_policy": "Fixed multi-seed evaluation [42, 43, 44, 45, 46] for all DNNs; zero seed selection on test.",
        "primary_feature_pipeline": "char_wb (3,5) TF-IDF (sublinear_tf=True) + Chi2(k=2000), fit strictly on train.csv",
        "principal_candidates": ML_CANDIDATES + DNN_CANDIDATES,
        "additional_task9_comparison_models": [
            {"model_id": "ml_knn", "params": {"metric": "cosine", "n_neighbors": 11, "weights": "distance"}},
            {"model_id": "ml_decision_tree", "params": {"criterion": "gini", "max_depth": None, "min_samples_split": 2}},
            {"model_id": "ml_random_forest", "params": {"n_estimators": 200, "max_depth": None, "min_samples_split": 2}},
            {"model_id": "dnn_p6_mbgd_stable", "hidden_dims": [64, 32], "activation": "relu", "init": "he", "opt": "minibatch_gd(lr=0.1)", "epochs": 150},
            {"model_id": "dnn_p6_momentum", "hidden_dims": [64, 32], "activation": "relu", "init": "he", "opt": "momentum(lr=0.05, beta=0.9)", "epochs": 150},
            {"model_id": "dnn_p6_rmsprop", "hidden_dims": [64, 32], "activation": "relu", "init": "he", "opt": "rmsprop(lr=0.001, rho=0.9)", "epochs": 150},
            {"model_id": "dnn_p6_adam", "hidden_dims": [64, 32], "activation": "relu", "init": "he", "opt": "adam(lr=0.001)", "epochs": 150},
        ],
        "required_p10_outputs": [
            "Accuracy, Macro/Weighted Precision, Recall, F1, OvR ROC-AUC",
            "Confusion matrices for all principal candidates",
            "Per-representation (gurmukhi, romanized, code_mixed) metrics",
            "Group-id triplet semantic prediction consistency (all-3 correct vs consistent incorrect)",
            "3x3 cross-representation transfer verification & equal-budget check",
            "Paired group-level bootstrap 95% CIs (B=2000) & separate seed SD",
            "Unified end-to-end & model-only timing + serialized size",
            "Qualitative error analysis of misclassified test utterances",
        ],
    }
    (CFG_DIR / "p10_frozen_evaluation_protocol.json").write_text(json.dumps(p10_protocol, indent=2), encoding="utf-8")

    make_plots(dnn_t_df, eq_comp_df, cons_df, eff_df, boot_info)
    print("\n=== P9 SEMANTIC CONSISTENCY (val.csv, 23 groups) ===")
    print(cons_df[["model_id", "overall_consistency_rate", "all_three_correct_rate", "consistent_incorrect_rate", "partial_agreement_rate", "agree_gur_rom", "agree_rom_cm"]].to_string(index=False))
    print("\n=== P9 EFFICIENCY & BOOTSTRAP ===")
    print(eff_df[["model_id", "parameter_count", "serialized_full_kb", "e2e_train_time_ms_median", "e2e_infer_ms_median", "val_f1_seed_mean", "val_f1_seed_sd"]].to_string(index=False))


if __name__ == "__main__":
    main()
