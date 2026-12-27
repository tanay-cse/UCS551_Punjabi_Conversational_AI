"""P3: Feature extraction, selection (Chi2, Mutual Information), and TruncatedSVD comparison.

Strict leakage & integrity guardrails:
- NEVER opens or reads data/splits/test_SEALED.csv.
- Fits vectorizers, feature selectors, and TruncatedSVD strictly INSIDE each fold of
  StratifiedGroupKFold(n_splits=5) grouped by group_id using sklearn Pipeline.
- Never passes negative / TruncatedSVD features to MultinomialNB (nonnegative only).
- Checkpoints every completed experiment to results/tables/p3_checkpoints/.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from functools import partial
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocessing.p2_features import normalize_text

TRAIN_CSV = ROOT / "data/splits/train.csv"
VAL_CSV = ROOT / "data/splits/val.csv"
CKPT_DIR = ROOT / "results/tables/p3_checkpoints"
TAB_DIR = ROOT / "results/tables"
FIG_DIR = ROOT / "results/figures"

WORD_PATTERN = r"(?u)\b[\w\u0A00-\u0A7F]+\b"
CLASSES = ["Admission", "Fees", "Examination", "Hostel", "Placement"]
REPS = ["gurmukhi", "romanized", "code_mixed"]


class SafeSelectKBest(BaseEstimator, TransformerMixin):
    """SelectKBest wrapper that safely clamps k <= n_features inside every CV fold."""

    def __init__(self, score_func, k: int = 1000, to_dense_for_fit: bool = False):
        self.score_func = score_func
        self.k = k
        self.to_dense_for_fit = to_dense_for_fit

    def fit(self, X, y=None):
        eff_k = min(int(self.k), int(X.shape[1]))
        X_fit = X.toarray() if (self.to_dense_for_fit and hasattr(X, "toarray")) else X
        self.selector_ = SelectKBest(score_func=self.score_func, k=eff_k)
        self.selector_.fit(X_fit, y)
        return self

    def transform(self, X):
        return self.selector_.transform(X)

    def get_support(self, indices: bool = False):
        return self.selector_.get_support(indices=indices)


def make_vectorizer(name: str):
    if name == "word_bow":
        return CountVectorizer(analyzer="word", ngram_range=(1, 2), token_pattern=WORD_PATTERN)
    if name == "word_tfidf":
        return TfidfVectorizer(analyzer="word", ngram_range=(1, 2), token_pattern=WORD_PATTERN, sublinear_tf=True)
    if name == "char_bow":
        return CountVectorizer(analyzer="char_wb", ngram_range=(3, 5))
    if name == "char_tfidf":
        return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    raise ValueError(f"Unknown vectorizer: {name}")


def make_reducer(vec_name: str, regime: str, param: int | None):
    if regime == "none":
        return None
    if regime == "chi2":
        return SafeSelectKBest(score_func=chi2, k=int(param))
    if regime == "mutual_info":
        is_bow = vec_name.endswith("_bow")
        score_fn = partial(mutual_info_classif, discrete_features=is_bow, random_state=42)
        return SafeSelectKBest(score_func=score_fn, k=int(param), to_dense_for_fit=(not is_bow))
    if regime == "truncated_svd":
        return TruncatedSVD(n_components=int(param), random_state=42)
    raise ValueError(f"Unknown regime: {regime}")


def make_probe_model(model_name: str):
    if model_name == "Logistic Regression":
        return LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    if model_name == "Linear SVM":
        return LinearSVC(C=1.0, random_state=42, max_iter=3000)
    if model_name == "Naive Bayes":
        return MultinomialNB(alpha=1.0)
    raise ValueError(f"Unknown probe model: {model_name}")


def build_pipeline(vec_name: str, regime: str, param: int | None, model_name: str) -> Pipeline:
    steps = [("vec", make_vectorizer(vec_name))]
    reducer = make_reducer(vec_name, regime, param)
    if reducer is not None:
        steps.append(("reduce", reducer))
    steps.append(("clf", make_probe_model(model_name)))
    return Pipeline(steps)


def compute_top_chi2_terms(train_df: pd.DataFrame, top_n: int = 15) -> dict:
    vec = make_vectorizer("word_tfidf")
    X_tr = vec.fit_transform(train_df["norm_text"].tolist())
    vocab = np.array(vec.get_feature_names_out())
    y = train_df["intent"].values
    out = {}
    for cls in CLASSES:
        scores, pvals = chi2(X_tr, (y == cls).astype(int))
        order = np.argsort(scores)[::-1][:top_n]
        out[cls] = [
            {"term": str(vocab[idx]), "chi2": round(float(scores[idx]), 4), "p_value": float(pvals[idx])}
            for idx in order
        ]
    return out


def make_comparison_plot(df: pd.DataFrame, out_path: Path) -> None:
    sns.set_theme(style="whitegrid")
    ok = df[df["status"] == "ok"].copy()

    # Keep representative best/key regime label per family for readable comparison
    regime_order = [
        "none",
        "chi2_k300",
        "chi2_k1000",
        "chi2_k2000",
        "mi_k500",
        "mi_k1500",
        "svd_50",
        "svd_100",
        "svd_200",
    ]
    vec_order = ["word_bow", "word_tfidf", "char_bow", "char_tfidf"]
    models = ["Logistic Regression", "Linear SVM", "Naive Bayes"]

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), sharey=True)
    for ax, model_name in zip(axes, models):
        sub = ok[ok["model"] == model_name]
        piv = sub.pivot_table(index="regime_label", columns="vectorizer", values="cv_macro_f1_mean", aggfunc="mean")
        piv = piv.reindex([r for r in regime_order if r in piv.index])
        piv = piv.reindex(columns=[c for c in vec_order if c in piv.columns])
        sns.heatmap(
            piv,
            annot=True,
            fmt=".3f",
            cmap="YlGnBu",
            vmin=0.35,
            vmax=0.95,
            cbar=(model_name == models[-1]),
            ax=ax,
            linewidths=0.5,
        )
        title_suffix = " (Nonnegative Only; SVD Excluded)" if model_name == "Naive Bayes" else ""
        ax.set_title(f"{model_name}{title_suffix}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Base Vectorizer")
        ax.set_ylabel("Selection / Dim. Reduction" if model_name == models[0] else "")
        ax.tick_params(axis="x", rotation=20)

    fig.suptitle(
        "P3: 5-Fold StratifiedGroupKFold CV Macro-F1 Across Feature Regimes (Fit Inside Fold Only)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_mutual_info_cached(
    vec_name: str,
    X_tr_text: list[str],
    y_tr: np.ndarray,
    groups_tr: np.ndarray,
    X_va_text: list[str],
    y_va: np.ndarray,
    reps_va: np.ndarray,
    cv: StratifiedGroupKFold,
    k_values: list[int],
    probe_models: list[str],
    force: bool,
) -> list[dict]:
    """Compute mutual_info_classif ONCE per (vectorizer, fold) to avoid 6x redundant work.

    Strictly zero leakage: vectorizer and MI scores are fit exclusively on each fold's
    training indices (tr_i) only, never touching the fold validation indices (va_i) or val.csv.
    """
    is_bow = vec_name.endswith("_bow")
    # For high-dim sparse char_tfidf (11k cols), use binary presence discrete MI for tractability;
    # keep continuous dense MI for word_tfidf (3.8k cols) and integer discrete MI for *_bow.
    use_binary_discrete = (vec_name == "char_tfidf")
    mi_mode = "discrete_counts" if is_bow else ("discrete_binary_presence" if use_binary_discrete else "continuous_dense")

    # Determine which (k, model) jobs actually need running
    needed = []
    out_records = []
    for k in k_values:
        regime_label = f"mi_k{k}"
        for model_name in probe_models:
            safe_m = model_name.lower().replace(" ", "_")
            exp_id = f"{vec_name}__{regime_label}__{safe_m}"
            ckpt_path = CKPT_DIR / f"{exp_id}.json"
            if ckpt_path.exists() and not force:
                out_records.append(json.loads(ckpt_path.read_text(encoding="utf-8")))
            else:
                needed.append((k, regime_label, model_name, exp_id, ckpt_path))

    if not needed:
        return out_records

    t_all = time.perf_counter()
    print(f"  [MI CACHED] {vec_name} ({mi_mode}) for {len(needed)} pending jobs...")

    def compute_mi_scores(X_mat, y_vec):
        if is_bow:
            return mutual_info_classif(X_mat, y_vec, discrete_features=True, random_state=42)
        if use_binary_discrete:
            return mutual_info_classif((X_mat > 0).astype(int), y_vec, discrete_features=True, random_state=42)
        return mutual_info_classif(X_mat.toarray(), y_vec, discrete_features=False, random_state=42)

    # Fit vectorizer + MI scores ONCE per CV fold strictly on training fold
    folds_data = []
    for tr_i, va_i in cv.split(X_tr_text, y_tr, groups_tr):
        vec = make_vectorizer(vec_name)
        X_f_tr = vec.fit_transform([X_tr_text[i] for i in tr_i])
        X_f_va = vec.transform([X_tr_text[i] for i in va_i])
        y_f_tr, y_f_va = y_tr[tr_i], y_tr[va_i]
        scores = compute_mi_scores(X_f_tr, y_f_tr)
        order = np.argsort(scores)[::-1]
        folds_data.append((X_f_tr, y_f_tr, X_f_va, y_f_va, order))

    # Fit vectorizer + MI scores ONCE on full train.csv for val.csv evaluation
    t_full_vec0 = time.perf_counter()
    vec_full = make_vectorizer(vec_name)
    X_full_tr = vec_full.fit_transform(X_tr_text)
    X_full_va = vec_full.transform(X_va_text)
    vocab_size = int(len(vec_full.vocabulary_))
    scores_full = compute_mi_scores(X_full_tr, y_tr)
    order_full = np.argsort(scores_full)[::-1]
    mi_full_sec = time.perf_counter() - t_full_vec0

    for k, regime_label, model_name, exp_id, ckpt_path in needed:
        cv_f1s, cv_accs = [], []
        for X_f_tr, y_f_tr, X_f_va, y_f_va, order in folds_data:
            eff_k = min(int(k), int(X_f_tr.shape[1]))
            cols = order[:eff_k]
            clf = make_probe_model(model_name)
            clf.fit(X_f_tr[:, cols], y_f_tr)
            preds = clf.predict(X_f_va[:, cols])
            cv_f1s.append(float(f1_score(y_f_va, preds, average="macro")))
            cv_accs.append(float(accuracy_score(y_f_va, preds)))

        eff_k_full = min(int(k), int(X_full_tr.shape[1]))
        cols_full = order_full[:eff_k_full]
        t_fit0 = time.perf_counter()
        clf_full = make_probe_model(model_name)
        clf_full.fit(X_full_tr[:, cols_full], y_tr)
        fit_time_sec = mi_full_sec + (time.perf_counter() - t_fit0)

        preds_va = clf_full.predict(X_full_va[:, cols_full])
        per_rep_f1 = {
            rep: round(float(f1_score(y_va[reps_va == rep], preds_va[reps_va == rep], average="macro")), 4)
            for rep in REPS
        }
        rec = {
            "exp_id": exp_id,
            "vectorizer": vec_name,
            "regime": "mutual_info",
            "param": k,
            "regime_label": regime_label,
            "mi_mode": mi_mode,
            "model": model_name,
            "status": "ok",
            "vocab_size_full_train": vocab_size,
            "n_features_out": int(eff_k_full),
            "svd_explained_variance": None,
            "cv_macro_f1_mean": round(float(np.mean(cv_f1s)), 4),
            "cv_macro_f1_std": round(float(np.std(cv_f1s)), 4),
            "cv_acc_mean": round(float(np.mean(cv_accs)), 4),
            "cv_acc_std": round(float(np.std(cv_accs)), 4),
            "val_accuracy": round(float(accuracy_score(y_va, preds_va)), 4),
            "val_macro_f1": round(float(f1_score(y_va, preds_va, average="macro")), 4),
            "val_weighted_f1": round(float(f1_score(y_va, preds_va, average="weighted")), 4),
            "val_f1_gurmukhi": per_rep_f1["gurmukhi"],
            "val_f1_romanized": per_rep_f1["romanized"],
            "val_f1_code_mixed": per_rep_f1["code_mixed"],
            "fit_time_sec": round(fit_time_sec, 4),
            "total_cv_plus_fit_sec": round(time.perf_counter() - t_all, 4),
        }
        ckpt_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        out_records.append(rec)
    print(f"  [MI CACHED DONE] {vec_name} in {time.perf_counter() - t_all:.1f}s")
    return out_records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Re-run even if checkpoints exist")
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

    X_tr_text = train_df["norm_text"].tolist()
    y_tr = train_df["intent"].values
    groups_tr = train_df["group_id"].values
    X_va_text = val_df["norm_text"].tolist()
    y_va = val_df["intent"].values
    reps_va = val_df["linguistic_representation"].values

    cv = StratifiedGroupKFold(n_splits=5)
    # Verify zero group overlap in every CV fold
    for fold_idx, (tr_i, va_i) in enumerate(cv.split(X_tr_text, y_tr, groups_tr)):
        overlap = set(groups_tr[tr_i]) & set(groups_tr[va_i])
        assert len(overlap) == 0, f"Fold {fold_idx} leakage: {overlap}"

    vectorizers = ["word_bow", "word_tfidf", "char_bow", "char_tfidf"]
    regimes = [
        ("none", None, "none"),
        ("chi2", 300, "chi2_k300"),
        ("chi2", 1000, "chi2_k1000"),
        ("chi2", 2000, "chi2_k2000"),
        ("mutual_info", 500, "mi_k500"),
        ("mutual_info", 1500, "mi_k1500"),
        ("truncated_svd", 50, "svd_50"),
        ("truncated_svd", 100, "svd_100"),
        ("truncated_svd", 200, "svd_200"),
    ]
    probe_models = ["Logistic Regression", "Linear SVM", "Naive Bayes"]

    all_records = []
    skipped_records = []
    total_jobs = len(vectorizers) * len(regimes) * len(probe_models)
    done_jobs = 0

    for vec_name in vectorizers:
        # Handle mutual_info via fold-internal cached scores (strictly zero leakage, 6x faster)
        mi_recs = run_mutual_info_cached(
            vec_name=vec_name,
            X_tr_text=X_tr_text,
            y_tr=y_tr,
            groups_tr=groups_tr,
            X_va_text=X_va_text,
            y_va=y_va,
            reps_va=reps_va,
            cv=cv,
            k_values=[500, 1500],
            probe_models=probe_models,
            force=args.force,
        )
        all_records.extend(mi_recs)
        done_jobs += 2 * len(probe_models)

        for regime, param, regime_label in regimes:
            if regime == "mutual_info":
                continue
            for model_name in probe_models:
                done_jobs += 1
                safe_model = model_name.lower().replace(" ", "_")
                exp_id = f"{vec_name}__{regime_label}__{safe_model}"
                ckpt_path = CKPT_DIR / f"{exp_id}.json"

                # Enforce Naive Bayes nonnegativity guardrail
                if model_name == "Naive Bayes" and regime == "truncated_svd":
                    rec = {
                        "exp_id": exp_id,
                        "vectorizer": vec_name,
                        "regime": regime,
                        "param": param,
                        "regime_label": regime_label,
                        "model": model_name,
                        "status": "skipped_nonnegative_constraint",
                        "reason": "TruncatedSVD produces negative values; MultinomialNB requires nonnegative features.",
                    }
                    skipped_records.append(rec)
                    all_records.append(rec)
                    continue

                if ckpt_path.exists() and not args.force:
                    rec = json.loads(ckpt_path.read_text(encoding="utf-8"))
                    all_records.append(rec)
                    continue

                t0 = time.perf_counter()
                pipe_cv = build_pipeline(vec_name, regime, param, model_name)
                cv_res = cross_validate(
                    pipe_cv,
                    X_tr_text,
                    y_tr,
                    groups=groups_tr,
                    cv=cv,
                    scoring={"macro_f1": "f1_macro", "accuracy": "accuracy"},
                    n_jobs=1,
                )

                # Fit on full train.csv and evaluate on val.csv
                pipe_full = build_pipeline(vec_name, regime, param, model_name)
                t_fit0 = time.perf_counter()
                pipe_full.fit(X_tr_text, y_tr)
                fit_time_sec = time.perf_counter() - t_fit0

                preds_va = pipe_full.predict(X_va_text)
                val_acc = float(accuracy_score(y_va, preds_va))
                val_f1 = float(f1_score(y_va, preds_va, average="macro"))
                val_wf1 = float(f1_score(y_va, preds_va, average="weighted"))

                per_rep_f1 = {}
                for rep in REPS:
                    mask = reps_va == rep
                    per_rep_f1[rep] = round(float(f1_score(y_va[mask], preds_va[mask], average="macro")), 4)

                # Output feature dimension & optional SVD explained variance
                vec_fitted = pipe_full.named_steps["vec"]
                vocab_size = int(len(vec_fitted.vocabulary_))
                if "reduce" in pipe_full.named_steps:
                    red = pipe_full.named_steps["reduce"]
                    if isinstance(red, TruncatedSVD):
                        n_feat_out = int(red.n_components)
                        svd_exp_var = round(float(red.explained_variance_ratio_.sum()), 4)
                    else:
                        n_feat_out = int(red.get_support().sum())
                        svd_exp_var = None
                else:
                    n_feat_out = vocab_size
                    svd_exp_var = None

                rec = {
                    "exp_id": exp_id,
                    "vectorizer": vec_name,
                    "regime": regime,
                    "param": param,
                    "regime_label": regime_label,
                    "model": model_name,
                    "status": "ok",
                    "vocab_size_full_train": vocab_size,
                    "n_features_out": n_feat_out,
                    "svd_explained_variance": svd_exp_var,
                    "cv_macro_f1_mean": round(float(cv_res["test_macro_f1"].mean()), 4),
                    "cv_macro_f1_std": round(float(cv_res["test_macro_f1"].std()), 4),
                    "cv_acc_mean": round(float(cv_res["test_accuracy"].mean()), 4),
                    "cv_acc_std": round(float(cv_res["test_accuracy"].std()), 4),
                    "val_accuracy": round(val_acc, 4),
                    "val_macro_f1": round(val_f1, 4),
                    "val_weighted_f1": round(val_wf1, 4),
                    "val_f1_gurmukhi": per_rep_f1["gurmukhi"],
                    "val_f1_romanized": per_rep_f1["romanized"],
                    "val_f1_code_mixed": per_rep_f1["code_mixed"],
                    "fit_time_sec": round(fit_time_sec, 4),
                    "total_cv_plus_fit_sec": round(time.perf_counter() - t0, 4),
                }
                ckpt_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
                all_records.append(rec)

                if done_jobs % 18 == 0 or done_jobs == total_jobs:
                    print(f"[{done_jobs}/{total_jobs}] {exp_id}: CV_F1={rec['cv_macro_f1_mean']:.4f} VAL_F1={rec['val_macro_f1']:.4f}")

    df = pd.DataFrame(all_records)
    df.to_csv(TAB_DIR / "p3_feature_comparison.csv", index=False, encoding="utf-8")

    ok_df = df[df["status"] == "ok"].copy()
    best_overall = ok_df.sort_values("cv_macro_f1_mean", ascending=False).iloc[0].to_dict()
    best_chi2 = ok_df[ok_df["regime"] == "chi2"].sort_values("cv_macro_f1_mean", ascending=False).iloc[0].to_dict()
    best_mi = ok_df[ok_df["regime"] == "mutual_info"].sort_values("cv_macro_f1_mean", ascending=False).iloc[0].to_dict()
    best_svd = ok_df[ok_df["regime"] == "truncated_svd"].sort_values("cv_macro_f1_mean", ascending=False).iloc[0].to_dict()

    top_chi2_terms = compute_top_chi2_terms(train_df, top_n=15)
    (TAB_DIR / "p3_top_chi2_terms.json").write_text(json.dumps(top_chi2_terms, indent=2, ensure_ascii=False), encoding="utf-8")

    summary = {
        "phase": "P3",
        "sealed_test_touched": False,
        "cv_strategy": "StratifiedGroupKFold(n_splits=5) on group_id inside Pipeline",
        "naive_bayes_nonnegative_only": True,
        "total_combinations": int(len(df)),
        "completed_ok": int(len(ok_df)),
        "skipped_nb_svd": int(len(skipped_records)),
        "best_overall_by_cv": best_overall,
        "best_chi2_by_cv": best_chi2,
        "best_mutual_info_by_cv": best_mi,
        "best_truncated_svd_by_cv": best_svd,
        "results": all_records,
    }
    (TAB_DIR / "p3_feature_comparison.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    make_comparison_plot(df, FIG_DIR / "p3_feature_selection_dimred_comparison.png")

    print("\n=== P3 SUMMARY ===")
    print(f"Completed: {len(ok_df)} | Skipped (NB+SVD): {len(skipped_records)}")
    for label, row in [
        ("Best Overall", best_overall),
        ("Best Chi2", best_chi2),
        ("Best MI", best_mi),
        ("Best SVD", best_svd),
    ]:
        print(
            f"  {label:12s}: {row['vectorizer']:10s} | {row['regime_label']:10s} | {row['model']:19s} | "
            f"CV_F1={row['cv_macro_f1_mean']:.4f}±{row['cv_macro_f1_std']:.4f} | "
            f"VAL_Acc={row['val_accuracy']:.4f} | VAL_F1={row['val_macro_f1']:.4f}"
        )


if __name__ == "__main__":
    main()
