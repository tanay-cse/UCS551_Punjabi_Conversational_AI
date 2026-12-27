"""P4 Part A: Bounded GridSearchCV evaluation of all six approved traditional ML models.

Models (DEC-PEND-02):
1. K-Nearest Neighbors (KNeighborsClassifier)
2. Decision Tree (DecisionTreeClassifier)
3. Random Forest (RandomForestClassifier)
4. Naive Bayes (MultinomialNB) -- STRICTLY nonnegative features (NO TruncatedSVD!)
5. Logistic Regression (LogisticRegression)
6. Linear SVM (LinearSVC; OvR ROC-AUC via decision_function margins, documented)

Strict leakage & integrity guardrails:
- NEVER opens or reads data/splits/test_SEALED.csv.
- Fits vectorizer, selector/SVD, and classifier strictly INSIDE each fold of
  StratifiedGroupKFold(n_splits=5) grouped by group_id via sklearn Pipeline.
- Saves per-(model, feature_config) checkpoints in results/tables/p4_ml_checkpoints/.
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
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.feature_selection import chi2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import label_binarize
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocessing.p2_features import normalize_text
from src.preprocessing.p3_feature_experiments import SafeSelectKBest, WORD_PATTERN

TRAIN_CSV = ROOT / "data/splits/train.csv"
VAL_CSV = ROOT / "data/splits/val.csv"
P3_JSON = ROOT / "results/tables/p3_feature_comparison.json"
CKPT_DIR = ROOT / "results/tables/p4_ml_checkpoints"
TAB_DIR = ROOT / "results/tables"
FIG_DIR = ROOT / "results/figures"

CLASSES = ["Admission", "Fees", "Examination", "Hostel", "Placement"]
REPS = ["gurmukhi", "romanized", "code_mixed"]


def make_feature_steps(cfg: dict) -> list:
    vec_name = cfg["vectorizer"]
    if vec_name == "word_bow":
        vec = CountVectorizer(analyzer="word", ngram_range=(1, 2), token_pattern=WORD_PATTERN)
    elif vec_name == "word_tfidf":
        vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), token_pattern=WORD_PATTERN, sublinear_tf=True)
    elif vec_name == "char_bow":
        vec = CountVectorizer(analyzer="char_wb", ngram_range=(3, 5))
    elif vec_name == "char_tfidf":
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    else:
        raise ValueError(f"Unknown vectorizer: {vec_name}")

    steps = [("vec", vec)]
    regime = cfg["regime"]
    if regime == "chi2":
        steps.append(("reduce", SafeSelectKBest(score_func=chi2, k=int(cfg["param"]))))
    elif regime == "truncated_svd":
        steps.append(("reduce", TruncatedSVD(n_components=int(cfg["param"]), random_state=42)))
    elif regime != "none":
        raise ValueError(f"Unsupported P4 regime: {regime}")
    return steps


def get_model_spec(model_name: str, is_dense_svd: bool):
    if model_name == "KNN":
        metrics = ["cosine", "euclidean"] if is_dense_svd else ["cosine"]
        return (
            KNeighborsClassifier(),
            {
                "clf__n_neighbors": [3, 5, 7, 11],
                "clf__weights": ["uniform", "distance"],
                "clf__metric": metrics,
            },
            "predict_proba",
        )
    if model_name == "Decision Tree":
        return (
            DecisionTreeClassifier(random_state=42),
            {
                "clf__max_depth": [5, 10, 20, None],
                "clf__min_samples_split": [2, 5, 10],
                "clf__criterion": ["gini", "entropy"],
            },
            "predict_proba",
        )
    if model_name == "Random Forest":
        return (
            RandomForestClassifier(random_state=42, n_jobs=1),
            {
                "clf__n_estimators": [100, 200],
                "clf__max_depth": [10, 20, None],
                "clf__min_samples_split": [2, 5],
            },
            "predict_proba",
        )
    if model_name == "Naive Bayes":
        return (
            MultinomialNB(),
            {"clf__alpha": [0.1, 0.3, 0.5, 1.0, 2.0]},
            "predict_proba",
        )
    if model_name == "Logistic Regression":
        return (
            LogisticRegression(max_iter=1000, random_state=42),
            {"clf__C": [0.1, 0.5, 1.0, 5.0, 10.0]},
            "predict_proba",
        )
    if model_name == "Linear SVM":
        return (
            LinearSVC(random_state=42, max_iter=3000),
            {"clf__C": [0.1, 0.5, 1.0, 2.0, 5.0]},
            "decision_function",
        )
    raise ValueError(f"Unknown model: {model_name}")


def select_feature_configs() -> list[dict]:
    configs = [
        {"config_id": "word_bow", "vectorizer": "word_bow", "regime": "none", "param": None, "nonnegative": True},
        {"config_id": "word_tfidf", "vectorizer": "word_tfidf", "regime": "none", "param": None, "nonnegative": True},
        {"config_id": "char_bow", "vectorizer": "char_bow", "regime": "none", "param": None, "nonnegative": True},
        {"config_id": "char_tfidf", "vectorizer": "char_tfidf", "regime": "none", "param": None, "nonnegative": True},
    ]

    if P3_JSON.exists():
        p3 = json.loads(P3_JSON.read_text(encoding="utf-8"))
        b_chi2 = p3["best_chi2_by_cv"]
        b_svd = p3["best_truncated_svd_by_cv"]
        chi2_id = f"{b_chi2['vectorizer']}_chi2_k{int(b_chi2['param'])}"
        svd_id = f"{b_svd['vectorizer']}_svd_{int(b_svd['param'])}"
        configs.append({
            "config_id": chi2_id,
            "vectorizer": b_chi2["vectorizer"],
            "regime": "chi2",
            "param": int(b_chi2["param"]),
            "nonnegative": True,
        })
        configs.append({
            "config_id": svd_id,
            "vectorizer": b_svd["vectorizer"],
            "regime": "truncated_svd",
            "param": int(b_svd["param"]),
            "nonnegative": False,
        })
    return configs


def compute_ovr_roc_auc(estimator, X_val_text, y_val, score_method: str) -> float:
    y_bin = label_binarize(y_val, classes=CLASSES)
    est_classes = list(estimator.classes_)
    if score_method == "predict_proba":
        raw_scores = estimator.predict_proba(X_val_text)
    else:
        raw_scores = estimator.decision_function(X_val_text)
    # Reorder columns to match CLASSES order explicitly
    col_order = [est_classes.index(c) for c in CLASSES]
    scores = raw_scores[:, col_order]
    return float(roc_auc_score(y_bin, scores, average="macro"))


def plot_model_comparison(df_ok: pd.DataFrame, best_df: pd.DataFrame, out_path: Path) -> None:
    sns.set_theme(style="whitegrid")
    model_order = ["KNN", "Decision Tree", "Random Forest", "Naive Bayes", "Logistic Regression", "Linear SVM"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), sharey=True)
    for ax, metric, title in [
        (axes[0], "val_accuracy", "Validation Accuracy (n=69, 100% Human)"),
        (axes[1], "val_macro_f1", "Validation Macro-F1 (n=69, 100% Human)"),
    ]:
        rows = []
        for m in model_order:
            for cfg_label, selector in [
                ("word_tfidf", df_ok[(df_ok["model"] == m) & (df_ok["config_id"] == "word_tfidf")]),
                ("char_tfidf", df_ok[(df_ok["model"] == m) & (df_ok["config_id"] == "char_tfidf")]),
                ("Best (by CV)", best_df[best_df["model"] == m]),
            ]:
                if len(selector):
                    rows.append({"model": m, "feature": cfg_label, "score": float(selector.iloc[0][metric])})
        plot_df = pd.DataFrame(rows)
        sns.barplot(data=plot_df, x="model", y="score", hue="feature", ax=ax, palette="Set2")
        ax.set_ylim(0.0, 1.05)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Traditional ML Model")
        ax.set_ylabel("Score" if metric == "val_accuracy" else "")
        ax.tick_params(axis="x", rotation=20)
        for container in ax.containers:
            ax.bar_label(container, fmt="%.2f", fontsize=7.5, padding=2)

    fig.suptitle("P4: All Six Traditional ML Models on Validation Set", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(val_preds: dict, best_df: pd.DataFrame, out_path: Path) -> None:
    sns.set_theme(style="white")
    model_order = ["KNN", "Decision Tree", "Random Forest", "Naive Bayes", "Logistic Regression", "Linear SVM"]
    short_labels = ["Adm", "Fees", "Exam", "Host", "Plac"]

    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.6))
    for ax, m in zip(axes.ravel(), model_order):
        rec = val_preds[m]
        cm = confusion_matrix(rec["y_true"], rec["y_pred"], labels=CLASSES)
        row_info = best_df[best_df["model"] == m].iloc[0]
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=short_labels,
            yticklabels=short_labels,
            ax=ax,
        )
        ax.set_title(
            f"{m} ({row_info['config_id']})\nVal Acc={row_info['val_accuracy']:.3f} | Macro-F1={row_info['val_macro_f1']:.3f}",
            fontsize=10,
            fontweight="bold",
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")

    fig.suptitle("P4: Validation Confusion Matrices (Best CV Config per Model, n=69)", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_training_time(best_df: pd.DataFrame, out_path: Path) -> None:
    sns.set_theme(style="whitegrid")
    model_order = ["KNN", "Decision Tree", "Random Forest", "Naive Bayes", "Logistic Regression", "Linear SVM"]
    sub = best_df.set_index("model").reindex(model_order).reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    sns.barplot(data=sub, x="model", y="best_refit_train_time_sec", ax=axes[0], color="#4C72B0")
    axes[0].set_title("Best-Pipeline Fit Time on Full Train (n=315)", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Time (seconds)")
    axes[0].set_xlabel("")
    axes[0].tick_params(axis="x", rotation=20)
    for c in axes[0].containers:
        axes[0].bar_label(c, fmt="%.3f", fontsize=8, padding=2)

    sns.barplot(data=sub, x="model", y="val_infer_time_ms", ax=axes[1], color="#55A868")
    axes[1].set_title("Validation Inference Time (n=69 utterances)", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("Total Latency (ms)")
    axes[1].set_xlabel("")
    axes[1].tick_params(axis="x", rotation=20)
    for c in axes[1].containers:
        axes[1].bar_label(c, fmt="%.2f", fontsize=8, padding=2)

    fig.suptitle("P4: Training & Inference Efficiency (Best CV Config per Model)", fontsize=13, fontweight="bold", y=1.02)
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

    X_tr = train_df["norm_text"].tolist()
    y_tr = train_df["intent"].values
    groups_tr = train_df["group_id"].values
    X_va = val_df["norm_text"].tolist()
    y_va = val_df["intent"].values
    reps_va = val_df["linguistic_representation"].values

    cv = StratifiedGroupKFold(n_splits=5)
    for fold_idx, (tr_i, va_i) in enumerate(cv.split(X_tr, y_tr, groups_tr)):
        assert len(set(groups_tr[tr_i]) & set(groups_tr[va_i])) == 0, f"Leakage in fold {fold_idx}"

    feature_configs = select_feature_configs()
    model_names = ["KNN", "Decision Tree", "Random Forest", "Naive Bayes", "Logistic Regression", "Linear SVM"]

    all_records = []
    skipped = []

    for model_name in model_names:
        safe_m = model_name.lower().replace(" ", "_")
        for cfg in feature_configs:
            cfg_id = cfg["config_id"]
            exp_id = f"{safe_m}__{cfg_id}"
            ckpt_path = CKPT_DIR / f"{exp_id}.json"

            # Hard Naive Bayes nonnegativity guard
            if model_name == "Naive Bayes" and not cfg["nonnegative"]:
                rec = {
                    "exp_id": exp_id,
                    "model": model_name,
                    "config_id": cfg_id,
                    "vectorizer": cfg["vectorizer"],
                    "regime": cfg["regime"],
                    "param": cfg["param"],
                    "status": "skipped_nonnegative_constraint",
                    "reason": "TruncatedSVD yields negative values; MultinomialNB requires nonnegative features.",
                }
                skipped.append(rec)
                all_records.append(rec)
                continue

            if ckpt_path.exists() and not args.force:
                rec = json.loads(ckpt_path.read_text(encoding="utf-8"))
                all_records.append(rec)
                continue

            est, param_grid, score_method = get_model_spec(model_name, is_dense_svd=(cfg["regime"] == "truncated_svd"))
            pipe = Pipeline(make_feature_steps(cfg) + [("clf", est)])

            t0 = time.perf_counter()
            gs = GridSearchCV(
                estimator=pipe,
                param_grid=param_grid,
                cv=cv,
                scoring={"macro_f1": "f1_macro", "accuracy": "accuracy"},
                refit="macro_f1",
                n_jobs=1,
            )
            gs.fit(X_tr, y_tr, groups=groups_tr)
            gs_time = time.perf_counter() - t0

            best_idx = int(gs.best_index_)
            cv_f1_mean = float(gs.cv_results_["mean_test_macro_f1"][best_idx])
            cv_f1_std = float(gs.cv_results_["std_test_macro_f1"][best_idx])
            cv_acc_mean = float(gs.cv_results_["mean_test_accuracy"][best_idx])

            # Clean refit timing for best estimator (isolated from GridSearch overhead)
            best_est = gs.best_estimator_
            t_fit0 = time.perf_counter()
            best_est.fit(X_tr, y_tr)
            refit_time_sec = time.perf_counter() - t_fit0

            # Inference timing
            t_inf0 = time.perf_counter()
            preds_va = best_est.predict(X_va)
            infer_ms = (time.perf_counter() - t_inf0) * 1000.0

            val_acc = float(accuracy_score(y_va, preds_va))
            val_f1 = float(f1_score(y_va, preds_va, average="macro"))
            val_wf1 = float(f1_score(y_va, preds_va, average="weighted"))
            val_prec = float(precision_score(y_va, preds_va, average="macro", zero_division=0))
            val_rec = float(recall_score(y_va, preds_va, average="macro", zero_division=0))
            val_auc = compute_ovr_roc_auc(best_est, X_va, y_va, score_method)

            per_rep_f1 = {}
            per_rep_acc = {}
            for rep in REPS:
                mask = reps_va == rep
                per_rep_f1[rep] = round(float(f1_score(y_va[mask], preds_va[mask], average="macro")), 4)
                per_rep_acc[rep] = round(float(accuracy_score(y_va[mask], preds_va[mask])), 4)

            clean_params = {k.replace("clf__", ""): v for k, v in gs.best_params_.items()}
            rec = {
                "exp_id": exp_id,
                "model": model_name,
                "config_id": cfg_id,
                "vectorizer": cfg["vectorizer"],
                "regime": cfg["regime"],
                "param": cfg["param"],
                "status": "ok",
                "best_params": json.dumps(clean_params),
                "roc_auc_score_method": score_method,
                "cv_macro_f1_mean": round(cv_f1_mean, 4),
                "cv_macro_f1_std": round(cv_f1_std, 4),
                "cv_acc_mean": round(cv_acc_mean, 4),
                "val_accuracy": round(val_acc, 4),
                "val_macro_f1": round(val_f1, 4),
                "val_weighted_f1": round(val_wf1, 4),
                "val_macro_precision": round(val_prec, 4),
                "val_macro_recall": round(val_rec, 4),
                "val_roc_auc_ovr": round(val_auc, 4),
                "val_f1_gurmukhi": per_rep_f1["gurmukhi"],
                "val_f1_romanized": per_rep_f1["romanized"],
                "val_f1_code_mixed": per_rep_f1["code_mixed"],
                "val_acc_gurmukhi": per_rep_acc["gurmukhi"],
                "val_acc_romanized": per_rep_acc["romanized"],
                "val_acc_code_mixed": per_rep_acc["code_mixed"],
                "grid_search_time_sec": round(gs_time, 4),
                "best_refit_train_time_sec": round(refit_time_sec, 4),
                "val_infer_time_ms": round(infer_ms, 3),
                "val_infer_ms_per_sample": round(infer_ms / len(X_va), 4),
                "val_preds": preds_va.tolist(),
            }
            ckpt_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
            all_records.append(rec)

        model_ok = [r for r in all_records if r["model"] == model_name and r["status"] == "ok"]
        best_m = max(model_ok, key=lambda r: r["cv_macro_f1_mean"])
        print(
            f"[MODEL DONE] {model_name:19s} | Best={best_m['config_id']:20s} | "
            f"CV_F1={best_m['cv_macro_f1_mean']:.4f}±{best_m['cv_macro_f1_std']:.4f} | "
            f"VAL_Acc={best_m['val_accuracy']:.4f} | VAL_F1={best_m['val_macro_f1']:.4f} | AUC={best_m['val_roc_auc_ovr']:.4f}"
        )

    # Save tabular results without bulky val_preds list
    flat_records = [{k: v for k, v in r.items() if k != "val_preds"} for r in all_records]
    df_all = pd.DataFrame(flat_records)
    df_all.to_csv(TAB_DIR / "p4_ml_val_results.csv", index=False, encoding="utf-8")

    df_ok = df_all[df_all["status"] == "ok"].copy()
    best_rows = []
    val_predictions = {}
    for m in model_names:
        sub = df_ok[df_ok["model"] == m].sort_values(["cv_macro_f1_mean", "val_macro_f1"], ascending=False)
        top = sub.iloc[0]
        best_rows.append(top.to_dict())
        top_full = next(r for r in all_records if r["exp_id"] == top["exp_id"])
        val_predictions[m] = {
            "config_id": top["config_id"],
            "best_params": top["best_params"],
            "sample_id": val_df["sample_id"].tolist(),
            "group_id": val_df["group_id"].tolist(),
            "linguistic_representation": val_df["linguistic_representation"].tolist(),
            "y_true": y_va.tolist(),
            "y_pred": top_full["val_preds"],
        }

    best_df = pd.DataFrame(best_rows)
    best_df.to_csv(TAB_DIR / "p4_ml_best_per_model.csv", index=False, encoding="utf-8")
    (TAB_DIR / "p4_val_predictions.json").write_text(json.dumps(val_predictions, indent=2), encoding="utf-8")

    summary = {
        "phase": "P4-PartA",
        "sealed_test_touched": False,
        "cv_strategy": "StratifiedGroupKFold(n_splits=5) grouped by group_id inside GridSearchCV Pipeline",
        "naive_bayes_nonnegative_only": True,
        "linear_svm_roc_auc_note": "OvR macro ROC-AUC computed directly from LinearSVC.decision_function margins (no predict_proba).",
        "feature_configs_evaluated": feature_configs,
        "skipped_nb_svd": skipped,
        "best_per_model": best_rows,
        "all_results": flat_records,
    }
    (TAB_DIR / "p4_ml_val_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    plot_model_comparison(df_ok, best_df, FIG_DIR / "p4_ml_model_comparison.png")
    plot_confusion_matrices(val_predictions, best_df, FIG_DIR / "p4_ml_val_confusion_matrices.png")
    plot_training_time(best_df, FIG_DIR / "p4_ml_training_time.png")


if __name__ == "__main__":
    main()
