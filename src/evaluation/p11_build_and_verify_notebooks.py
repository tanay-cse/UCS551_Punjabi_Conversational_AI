"""P11: Build and execute/verify all four task-wise nbformat 4.5 Jupyter notebooks.

Constructs:
  1. notebooks/01_preprocessing_eda.ipynb              (Tasks 1-3)
  2. notebooks/02_ml_baselines.ipynb                   (Task 4 + P4/P9 ML novelty)
  3. notebooks/03_dnn_experiments.ipynb                (Tasks 5-8: Pure NumPy ScratchDNN)
  4. notebooks/04_final_evaluation_and_novelty.ipynb   (Task 9 + P9/P10 read-only reporting)

Every code cell is executed sequentially in a fresh Python namespace; real stdout
outputs and execution_count values are embedded directly into each .ipynb JSON.
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NB_DIR = ROOT / "notebooks"


def md_cell(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.splitlines()],
    }


def code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source.splitlines()],
    }


def build_nb(cells: list[dict], title: str) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
            },
            "title": title,
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


ROOT_HELPER = """from pathlib import Path
import sys, json
import numpy as np
import pandas as pd

def find_project_root(start: Path | None = None) -> Path:
    cur = (start or Path.cwd()).resolve()
    for candidate in [cur, *cur.parents]:
        if (candidate / "src").is_dir() and (candidate / "data").is_dir():
            return candidate
    raise FileNotFoundError("Could not locate project root containing src/ and data/")

ROOT = find_project_root()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
print("Project root:", ROOT)
"""


def notebook_01() -> dict:
    cells = [
        md_cell(
            "# 01 — Data Provenance, EDA, Preprocessing & Feature Engineering (UCS551 Tasks 1–3)\n\n"
            "**Project:** Beyond Accuracy: Linguistic Robustness and Generalization of Lightweight Intent Classifiers for Low-Resource Punjabi Conversational AI\n\n"
            "> **Leakage Policy:** This notebook inspects `train.csv` and `val.csv` plus split metadata only. It does **not** open or transform `data/splits/test_SEALED.csv`."
        ),
        code_cell(ROOT_HELPER),
        md_cell("## 1. Final Dataset Overview & Provenance Composition (Task 1)"),
        code_cell(
            """df_all = pd.read_csv(ROOT / "data/processed/punjabi_intent_final_150g_v1.csv")
print("Total utterances:", len(df_all), "| Unique groups:", df_all["group_id"].nunique())
print("Unique scenario families:", df_all["scenario_family_id"].nunique())
print("\\nIntent x Representation counts:")
print(pd.crosstab(df_all["intent"], df_all["linguistic_representation"]))
print("\\nSource type provenance counts:")
print(df_all["source_type"].value_counts().to_string())
"""
        ),
        md_cell("## 2. Frozen Grouped Split Verification (Zero Leakage)"),
        code_cell(
            """train_df = pd.read_csv(ROOT / "data/splits/train.csv")
val_df = pd.read_csv(ROOT / "data/splits/val.csv")
split_meta = json.loads((ROOT / "data/splits/split_metadata.json").read_text(encoding="utf-8"))
print("Split counts (groups/utterances):")
print(f"  train: {train_df['group_id'].nunique()}g / {len(train_df)}u")
print(f"  val:   {val_df['group_id'].nunique()}g / {len(val_df)}u (100% human-authored)")
assert set(train_df["group_id"]).isdisjoint(set(val_df["group_id"])), "Group leakage!"
assert set(train_df["scenario_family_id"]).isdisjoint(set(val_df["scenario_family_id"])), "Family leakage!"
print("Verified zero group_id and scenario_family_id overlap between train and val.")
print("Recorded split metadata keys:", list(split_meta.keys()))
"""
        ),
        md_cell("## 3. EDA Summary & Train-Only Text Normalization (Task 2)"),
        code_cell(
            """from src.preprocessing.p2_features import normalize_text
eda = json.loads((ROOT / "results/tables/p2_eda_summary.json").read_text(encoding="utf-8"))
print("Missing train text:", eda["train_missing_text"])
print("Char length means by rep:", eda["train_length_by_rep"]["char_len_mean"])
print("Word length means by rep:", eda["train_length_by_rep"]["word_len_mean"])
print("Speech-act dist (train):", eda["train_speech_act_dist"])
print("\\nNormalization demo:")
for rep in ["gurmukhi", "romanized", "code_mixed"]:
    raw = train_df[train_df["linguistic_representation"] == rep]["text"].iloc[0]
    print(f"  [{rep}] raw:  {raw}")
    print(f"  [{rep}] norm: {normalize_text(raw)}")
"""
        ),
        md_cell("## 4. Feature Extraction, Selection & Dimensionality Reduction (Task 3)"),
        code_cell(
            """p3_df = pd.read_csv(ROOT / "results/tables/p3_feature_comparison.csv")
print("Total rows in P3 table:", len(p3_df))
print("Status breakdown:", p3_df["status"].value_counts().to_dict())
ok_p3 = p3_df[p3_df["status"] == "ok"].sort_values("cv_macro_f1_mean", ascending=False)
print("\\nTop 10 P3 configurations by group-CV Macro-F1:")
cols = ["exp_id", "vectorizer", "regime_label", "model", "n_features_out", "cv_macro_f1_mean", "val_macro_f1"]
print(ok_p3[cols].head(10).to_string(index=False))
"""
        ),
        md_cell(
            "## 5. Saved Task 2 & Task 3 Figures\n"
            "- `results/figures/p2_class_representation_distribution.png`\n"
            "- `results/figures/p2_provenance_composition.png`\n"
            "- `results/figures/p2_train_length_distribution.png`\n"
            "- `results/figures/p3_feature_selection_dimred_comparison_v2.png` *(corrected v2 heatmap)*"
        ),
    ]
    return build_nb(cells, "01_preprocessing_eda")


def notebook_02() -> dict:
    cells = [
        md_cell(
            "# 02 — Traditional Machine Learning Baselines & ML Novelty (UCS551 Task 4 + P4)\n\n"
            "Compares all **6 approved traditional ML models** (`KNN`, `Decision Tree`, `Random Forest`, `Naive Bayes`, `Logistic Regression`, `Linear SVM`) "
            "using `char_tfidf (char_wb 3-5g) + Chi2(k=2000)` fit strictly on training data.\n\n"
            "> Safe default mode (`RUN_FULL_GRID = False`) runs a fast verification fit for `LogisticRegression` & `MultinomialNB` on `train -> val` and loads the frozen P4 tables."
        ),
        code_cell(ROOT_HELPER),
        md_cell("## 1. Live Verification Fit (Train-Only Vectorizer + Chi2 Selector)"),
        code_cell(
            """from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, f1_score
from src.preprocessing.p2_features import normalize_text

CLASSES = ["Admission", "Fees", "Examination", "Hostel", "Placement"]
lbl_to_id = {c: i for i, c in enumerate(CLASSES)}

train_df = pd.read_csv(ROOT / "data/splits/train.csv")
val_df = pd.read_csv(ROOT / "data/splits/val.csv")
X_tr_txt = [normalize_text(t) for t in train_df["text"]]
X_va_txt = [normalize_text(t) for t in val_df["text"]]
y_tr = np.array([lbl_to_id[c] for c in train_df["intent"]])
y_va = np.array([lbl_to_id[c] for c in val_df["intent"]])

vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
X_tr_v = vec.fit_transform(X_tr_txt)
X_va_v = vec.transform(X_va_txt)
sel = SelectKBest(chi2, k=2000)
X_tr_s = sel.fit_transform(X_tr_v, y_tr)
X_va_s = sel.transform(X_va_v)

for name, clf in [("Naive Bayes (alpha=0.1)", MultinomialNB(alpha=0.1)), ("Logistic Regression (C=10.0)", LogisticRegression(C=10.0, max_iter=1000))]:
    clf.fit(X_tr_s, y_tr)
    pred = clf.predict(X_va_s)
    print(f"{name:30s} -> Val Acc={accuracy_score(y_va, pred):.4f} | Val Macro-F1={f1_score(y_va, pred, average='macro'):.4f}")
"""
        ),
        md_cell("## 2. Frozen P4 Traditional ML Best-Per-Model Summary"),
        code_cell(
            """p4_best = pd.read_csv(ROOT / "results/tables/p4_ml_best_per_model.csv")
cols = ["model", "best_params", "cv_macro_f1_mean", "cv_macro_f1_std", "val_accuracy", "val_macro_f1", "val_roc_auc_ovr", "val_infer_time_ms"]
print(p4_best[cols].to_string(index=False))
"""
        ),
        md_cell("## 3. P4 Cross-Representation Transfer & Equal-Budget Mixed Baselines"),
        code_cell(
            """p4_tr = pd.read_csv(ROOT / "results/tables/p4_transfer_matrix_val.csv")
print("P4 transfer matrix rows:", len(p4_tr))
print(p4_tr.head(6).to_string(index=False))
eq_path = ROOT / "results/tables/p4_equal_budget_val.csv"
if eq_path.exists():
    p4_eq = pd.read_csv(eq_path)
    print("\\nP4 equal-budget rows:", len(p4_eq))
    print(p4_eq.head(6).to_string(index=False))
"""
        ),
        md_cell(
            "## 4. Saved P4 Figures\n"
            "- `results/figures/p4_ml_model_comparison.png`\n"
            "- `results/figures/p4_ml_val_confusion_matrices.png`\n"
            "- `results/figures/p4_ml_training_time.png`\n"
            "- `results/figures/p4_transfer_matrix_heatmap.png`\n"
            "- `results/figures/p4_equal_budget_comparison.png`"
        ),
    ]
    return build_nb(cells, "02_ml_baselines")


def notebook_03() -> dict:
    cells = [
        md_cell(
            "# 03 — Pure NumPy Scratch DNN, Optimizers, Tuning & Regularization (UCS551 Tasks 5–8)\n\n"
            "Demonstrates our **100% pure NumPy** `ScratchDNN` (zero PyTorch, TensorFlow, Keras, or sklearn neural networks), "
            "all **6 custom optimizers**, **4-stage CV-only hyperparameter tuning**, and **L1 / L2 / inverted Dropout / Early Stopping**."
        ),
        code_cell(ROOT_HELPER),
        md_cell("## 1. Pure NumPy Numerical Gradient Check Verification (Task 5)"),
        code_cell(
            """from src.models.scratch_dnn import ScratchDNN, categorical_cross_entropy, one_hot
from src.optimization.optimizers import create_optimizer
from src.optimization.regularization import train_regularized_dnn

# Small synthetic gradient check (central finite differences)
rng = np.random.default_rng(7)
X_syn = rng.normal(0.0, 1.0, size=(6, 5))
y_syn = np.array([0, 1, 2, 0, 1, 2], dtype=np.int64)
y_oh = one_hot(y_syn, 3)
net = ScratchDNN(input_dim=5, hidden_dims=[4], output_dim=3, activation="tanh", init="xavier", seed=42)
_, grads_W, grads_b = net.compute_gradients(X_syn, y_oh)

eps = 1e-6
max_rel = 0.0
for l in range(len(net.weights)):
    W = net.weights[l]
    for i in range(W.shape[0]):
        for j in range(W.shape[1]):
            orig = W[i, j]
            W[i, j] = orig + eps
            lp = categorical_cross_entropy(net.forward(X_syn)[0], y_oh)
            W[i, j] = orig - eps
            lm = categorical_cross_entropy(net.forward(X_syn)[0], y_oh)
            W[i, j] = orig
            num_g = (lp - lm) / (2.0 * eps)
            ana_g = grads_W[l][i, j]
            rel = abs(ana_g - num_g) / max(1e-8, abs(ana_g) + abs(num_g))
            max_rel = max(max_rel, rel)
print(f"Live synthetic gradient check max relative error: {max_rel:.3e} (threshold < 1e-5 -> PASS={max_rel < 1e-5})")
"""
        ),
        md_cell("## 2. Fast Live Pure-NumPy Smoke Demo (MiniBatchGD vs. Adam + L2)"),
        code_cell(
            """from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.metrics import f1_score
from src.preprocessing.p2_features import normalize_text

CLASSES = ["Admission", "Fees", "Examination", "Hostel", "Placement"]
lbl_to_id = {c: i for i, c in enumerate(CLASSES)}
train_df = pd.read_csv(ROOT / "data/splits/train.csv")
val_df = pd.read_csv(ROOT / "data/splits/val.csv")
X_tr_txt = [normalize_text(t) for t in train_df["text"]]
X_va_txt = [normalize_text(t) for t in val_df["text"]]
y_tr = np.array([lbl_to_id[c] for c in train_df["intent"]], dtype=np.int64)
y_va = np.array([lbl_to_id[c] for c in val_df["intent"]], dtype=np.int64)

vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
sel = SelectKBest(chi2, k=2000)
X_tr = sel.fit_transform(vec.fit_transform(X_tr_txt), y_tr).toarray().astype(np.float64)
X_va = sel.transform(vec.transform(X_va_txt)).toarray().astype(np.float64)

for label, opt_t, opt_kw, l2 in [
    ("Compact MBGD (lr=0.1, 10 ep smoke)", "minibatch_gd", {"lr": 0.1}, 0.0),
    ("Compact Adam (lr=1e-3, L2=1e-2, 10 ep smoke)", "adam", {"lr": 1e-3}, 1e-2),
]:
    m = ScratchDNN(input_dim=X_tr.shape[1], hidden_dims=[32, 16], output_dim=5, activation="tanh", init="he", seed=42)
    opt = create_optimizer(opt_t, **opt_kw)
    res = train_regularized_dnn(m, opt, X_tr, y_tr, X_val_eval=X_va, y_val_eval=y_va, batch_size=32, epochs=10, seed=42, l2_lambda=l2)
    vp = m.predict(X_va)
    print(f"{label:46s} -> Val Macro-F1={f1_score(y_va, vp, average='macro'):.4f} | param_count={m.count_parameters()}")
"""
        ),
        md_cell("## 3. Frozen P5–P8 Experimental Summary Tables"),
        code_cell(
            """p5_res = json.loads((ROOT / "results/tables/p5_dnn_baseline_results.json").read_text(encoding="utf-8"))
print("P5 Baseline:", p5_res["layer_dims"], "params:", p5_res["parameter_count"], "CV Macro-F1:", p5_res["cv_5fold_group_macro_f1_mean"], "+/-", p5_res["cv_5fold_group_macro_f1_std"])

print("\\nP6 Optimizer Summary (5 seeds, 150 epochs):")
p6 = pd.read_csv(ROOT / "results/tables/p6_optimizer_summary.csv")
print(p6[["opt_id", "batch_size", "total_updates", "cv_macro_f1_mean", "val_macro_f1_mean", "mean_loss_spikes"]].to_string(index=False))

print("\\nP7 Shortlisted Finalists (5 seeds, CV-only selection):")
p7 = pd.read_csv(ROOT / "results/tables/p7_finalists_summary.csv")
print(p7[["finalist_id", "hidden_dims", "activation", "init", "parameter_count", "cv_macro_f1_mean", "val_macro_f1_mean", "val_roc_auc_mean"]].to_string(index=False))

print("\\nP8 Regularization & Early Stopping Summary (5 seeds):")
p8 = pd.read_csv(ROOT / "results/tables/p8_shortlist_val_summary.csv")
print(p8[["base_id", "variant", "regime_id", "cv_macro_f1_mean", "val_macro_f1_mean", "restored_epoch_mean", "weight_l2_norm_mean"]].to_string(index=False))
"""
        ),
        md_cell(
            "## 4. Saved P5–P8 Figures\n"
            "- `results/figures/p5_tiny_overfit_sanity.png`, `p5_dnn_baseline_curves.png`, `p5_dnn_val_confusion_matrix.png`\n"
            "- `results/figures/p6_optimizer_convergence_v2.png`, `p6_optimizer_val_macro_f1.png`, `p6_optimizer_efficiency_v2.png`\n"
            "- `results/figures/p7_activation_init_heatmap.png`, `p7_lr_optimizer_comparison.png`, `p7_architecture_batch_epoch.png`, `p7_finalists_comparison.png`\n"
            "- `results/figures/p8_regularization_comparison.png`, `p8_overfitting_learning_curves.png`, `p8_generalization_gap_and_norms.png`, `p8_early_stopping_and_tradeoff.png`"
        ),
    ]
    return build_nb(cells, "03_dnn_experiments")


def notebook_04() -> dict:
    cells = [
        md_cell(
            "# 04 — Final Sealed-Test Evaluation & Novelty Analysis (UCS551 Task 9 + P9/P10)\n\n"
            "> **Strict Read-Only Guarantee:** This notebook loads **ONLY persisted P9, P10, and P11 outputs** from `results/tables/`. "
            "It **never** opens `data/splits/test_SEALED.csv`, retrains models, or re-executes sealed-test inference."
        ),
        code_cell(ROOT_HELPER),
        md_cell("## 1. Frozen Protocol & P11 Reconciliation Audit"),
        code_cell(
            """audit = json.loads((ROOT / "results/tables/p11_p10_reconciliation_audit.json").read_text(encoding="utf-8"))
print("Reconciliation audit test_sealed_csv_opened:", audit["test_sealed_csv_opened"])
print("Reconciliation audit models_retrained:", audit["models_retrained"])
print("Verified Headline Rankings:")
for k, v in audit["headline_rankings_verified"].items():
    print(f"  {k}: {v}")
"""
        ),
        md_cell("## 2. Complete Sealed-Test Metrics (All 13 Frozen Models, n=66)"),
        code_cell(
            """metrics_df = pd.read_csv(ROOT / "results/tables/p10_final_test_metrics.csv")
cols = ["model_id", "family", "is_principal", "accuracy_mean", "macro_f1_mean", "macro_f1_sd", "weighted_f1_mean", "roc_auc_ovr_mean", "e2e_train_ms_median", "serialized_full_kb"]
print(metrics_df[cols].sort_values("macro_f1_mean", ascending=False).to_string(index=False))
"""
        ),
        md_cell("## 3. Validation vs. Sealed-Test Comparison"),
        code_cell(
            """vt_df = pd.read_csv(ROOT / "results/tables/p10_val_vs_test_comparison.csv")
print(vt_df.to_string(index=False))
"""
        ),
        md_cell("## 4. Semantic Triplet Consistency, Transfer & Equal-Budget Replication (RQ1–RQ4)"),
        code_cell(
            """print("=== Semantic Consistency (22 human test triplets) ===")
cons = pd.read_csv(ROOT / "results/tables/p10_semantic_consistency_test.csv")
print(cons[["model_id", "overall_consistency_rate", "all_three_correct_rate", "consistent_incorrect_rate", "partial_agreement_rate"]].to_string(index=False))

print("\\n=== Cross-Rep Transfer Summary (char_tfidf) ===")
tr = pd.read_csv(ROOT / "results/tables/p10_test_transfer_summary.csv")
print(tr[tr["vectorizer"] == "char_tfidf"].to_string(index=False))

print("\\n=== Equal-Budget Mixed Training Summary ===")
eq = pd.read_csv(ROOT / "results/tables/p10_test_equal_budget_summary.csv")
print(eq.pivot(index="model_id", columns="regime", values="test_macro_f1_mean").to_string())
"""
        ),
        md_cell("## 5. Paired 22-Group Bootstrap CIs & Reconciled Error Analysis"),
        code_cell(
            """bs = json.loads((ROOT / "results/tables/p10_paired_bootstrap_test.json").read_text(encoding="utf-8"))
print("Paired Bootstrap Deltas (B=2000, n=22 scenario groups, seed=42):")
for name, d in bs["paired_deltas"].items():
    print(f"  {name:45s} delta={d['point_delta']:+.4f}  95% CI=[{d['ci_low_95']:+.4f}, {d['ci_high_95']:+.4f}]  crosses_zero={d['crosses_zero']}")

ea = audit["error_analysis_denominator_reconciliation"]
print("\\nReconciled Error Analysis:")
print(f"  Total model-utterance slots: {ea['total_model_utterance_slots']} (6 models x 66 utt.)")
print(f"  Total wrong predictions (seed 42): {ea['total_wrong_predictions_seed42']}")
print(f"  Utterances missed by >=1 model: {ea['n_utterances_misclassified_by_any_principal']}/66 ({ea['pct_utterances_misclassified_by_any']}%)")
print(f"  Consensus-hard (>=4/6 wrong): {ea['n_consensus_hard_ge4_wrong']}/66 ({ea['pct_all_utterances_consensus_hard']}%)")
for tp in ea["top_two_confusion_pairs"]:
    print(f"  {tp['pair']}: {tp['count']}/396 ({tp['pct_of_396_slots']}% of slots; {tp['pct_of_total_wrong_seed42']}% of errors)")
"""
        ),
        md_cell(
            "## 6. Authoritative Final Figures (Including Corrected `v2` Plots)\n"
            "- `results/figures/p10_ml_vs_dnn_test_comparison.png`\n"
            "- `results/figures/p10_test_confusion_matrices_v2.png` *(seed-42 matched titles)*\n"
            "- `results/figures/p10_test_roc_curves_v2.png` *(reconciled exact AUC legend)*\n"
            "- `results/figures/p10_test_per_rep_and_consistency.png`\n"
            "- `results/figures/p10_test_transfer_and_equal_budget.png`\n"
            "- `results/figures/p10_test_bootstrap_and_efficiency_v2.png` *(unclipped CIs)*"
        ),
    ]
    return build_nb(cells, "04_final_evaluation_and_novelty")


def execute_and_save_notebook(nb: dict, out_path: Path) -> None:
    ns: dict = {"__name__": "__main__"}
    exec_count = 0
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        exec_count += 1
        code = "".join(cell["source"])
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                exec(compile(code, f"{out_path.name}#cell{idx}", "exec"), ns)
        except Exception:
            traceback.print_exc()
            raise RuntimeError(f"Execution failed in {out_path.name} cell {idx}")
        cell["execution_count"] = exec_count
        out_text = buf.getvalue()
        if out_text:
            cell["outputs"] = [
                {
                    "name": "stdout",
                    "output_type": "stream",
                    "text": [line + "\n" for line in out_text.splitlines()],
                }
            ]
        else:
            cell["outputs"] = []
    out_path.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Verified & saved {out_path.relative_to(ROOT)} ({exec_count} code cells executed cleanly)")


def main() -> None:
    NB_DIR.mkdir(parents=True, exist_ok=True)
    specs = [
        ("01_preprocessing_eda.ipynb", notebook_01()),
        ("02_ml_baselines.ipynb", notebook_02()),
        ("03_dnn_experiments.ipynb", notebook_03()),
        ("04_final_evaluation_and_novelty.ipynb", notebook_04()),
    ]
    for fname, nb in specs:
        execute_and_save_notebook(nb, NB_DIR / fname)


if __name__ == "__main__":
    main()
