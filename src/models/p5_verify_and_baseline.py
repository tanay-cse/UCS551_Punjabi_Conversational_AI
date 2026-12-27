"""P5: Numerical gradient checking, tiny-dataset overfitting sanity check, and bounded baseline.

Strict integrity guardrails:
- NEVER opens or references data/splits/test_SEALED.csv.
- Uses pure NumPy ScratchDNN (src/models/scratch_dnn.py) with vanilla Mini-Batch GD ONLY
  (no optimizer comparison, hyperparameter sweep, or regularization — deferred to P6/P7/P8).
- Fits char_tfidf + chi2_k2000 strictly on training data (and strictly inside each fold for CV).
- Checkpoints completed parts under results/tables/p5_checkpoints/.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import chi2
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import label_binarize

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.scratch_dnn import (
    ScratchDNN,
    VALID_ACTIVATIONS,
    VALID_INITS,
    categorical_cross_entropy,
    one_hot,
)
from src.preprocessing.p2_features import normalize_text
from src.preprocessing.p3_feature_experiments import SafeSelectKBest

TRAIN_CSV = ROOT / "data/splits/train.csv"
VAL_CSV = ROOT / "data/splits/val.csv"
CKPT_DIR = ROOT / "results/tables/p5_checkpoints"
TAB_DIR = ROOT / "results/tables"
FIG_DIR = ROOT / "results/figures"

CLASSES = ["Admission", "Fees", "Examination", "Hostel", "Placement"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
REPS = ["gurmukhi", "romanized", "code_mixed"]


def rel_error(a: np.ndarray, b: np.ndarray) -> float:
    num = float(np.linalg.norm(a - b))
    den = max(float(np.linalg.norm(a) + np.linalg.norm(b)), 1e-12)
    return num / den


def _check_single_config(act: str, init: str, n_samples: int, d_in: int, h_dims: list[int], k_out: int, eps: float, tol: float) -> dict:
    y_idx = np.array([i % k_out for i in range(n_samples)], dtype=np.int64)
    y_oh = one_hot(y_idx, k_out)

    synth_seed = 42
    for _ in range(25):
        rng = np.random.default_rng(synth_seed)
        X_syn = rng.normal(0.0, 1.0, size=(n_samples, d_in)).astype(np.float64)
        model = ScratchDNN(
            input_dim=d_in,
            hidden_dims=h_dims,
            output_dim=k_out,
            activation=act,
            init=init,
            seed=123,
        )
        # For tiny std=0.01 'random' init with piecewise-linear activations,
        # pre-activations cluster near 0 (within ±eps of the kink). Add a fixed
        # test-only bias offset so every hidden unit is strictly differentiable.
        if init == "random" and act in ("relu", "leaky_relu"):
            w0, b0 = model.get_parameters()
            off_rng = np.random.default_rng(777)
            b_off = [off_rng.choice([-0.05, 0.05], size=b.shape) for b in b0]
            model.set_parameters(w0, b_off)
        _, cache = model.forward(X_syn)
        min_abs_z = min(float(np.min(np.abs(z))) for z in cache["Z"][:-1])
        if act in ("relu", "leaky_relu") and min_abs_z < 1e-4:
            synth_seed += 1
            continue
        break

    _, dW_ana, db_ana = model.compute_gradients(X_syn, y_oh)
    base_w, base_b = model.get_parameters()

    max_w_err = 0.0
    max_b_err = 0.0
    max_w_abs = 0.0
    max_b_abs = 0.0
    min_grad_norm = float("inf")
    layer_errs = []
    config_passed = True
    notes = []

    for l_idx in range(model.num_layers):
        # Weights
        num_w = np.zeros_like(base_w[l_idx])
        it_w = np.nditer(base_w[l_idx], flags=["multi_index"])
        for _ in it_w:
            mi = it_w.multi_index
            w_pos = [w.copy() for w in base_w]
            w_neg = [w.copy() for w in base_w]
            w_pos[l_idx][mi] += eps
            w_neg[l_idx][mi] -= eps
            model.set_parameters(w_pos, base_b)
            l_pos = categorical_cross_entropy(model.forward(X_syn)[0], y_oh)
            model.set_parameters(w_neg, base_b)
            l_neg = categorical_cross_entropy(model.forward(X_syn)[0], y_oh)
            num_w[mi] = (l_pos - l_neg) / (2.0 * eps)

        # Biases
        num_b = np.zeros_like(base_b[l_idx])
        it_b = np.nditer(base_b[l_idx], flags=["multi_index"])
        for _ in it_b:
            mi = it_b.multi_index
            b_pos = [b.copy() for b in base_b]
            b_neg = [b.copy() for b in base_b]
            b_pos[l_idx][mi] += eps
            b_neg[l_idx][mi] -= eps
            model.set_parameters(base_w, b_pos)
            l_pos = categorical_cross_entropy(model.forward(X_syn)[0], y_oh)
            model.set_parameters(base_w, b_neg)
            l_neg = categorical_cross_entropy(model.forward(X_syn)[0], y_oh)
            num_b[mi] = (l_pos - l_neg) / (2.0 * eps)

        model.set_parameters(base_w, base_b)
        ew = rel_error(dW_ana[l_idx], num_w)
        eb = rel_error(db_ana[l_idx], num_b)
        aw = float(np.linalg.norm(dW_ana[l_idx] - num_w))
        ab = float(np.linalg.norm(db_ana[l_idx] - num_b))
        nw = float(np.linalg.norm(dW_ana[l_idx]))
        nb = float(np.linalg.norm(db_ana[l_idx]))

        max_w_err = max(max_w_err, ew)
        max_b_err = max(max_b_err, eb)
        max_w_abs = max(max_w_abs, aw)
        max_b_abs = max(max_b_abs, ab)
        min_grad_norm = min(min_grad_norm, nw, nb)

        # Well-conditioned check (< 1e-5); tiny-norm bias (< 1e-4) requires abs_err < 1e-9 & rel_err < 1e-4
        w_ok = (ew < tol) if nw >= 1e-4 else (aw < 1e-9 and ew < 1e-4)
        b_ok = (eb < tol) if nb >= 1e-4 else (ab < 1e-9 and eb < 1e-4)
        if nb < 1e-4 and b_ok and eb >= tol:
            notes.append(f"L{l_idx+1} bias tiny-norm ({nb:.2e}): float64 cancellation; abs_err={ab:.2e} < 1e-9.")
        if nw < 1e-4 and w_ok and ew >= tol:
            notes.append(f"L{l_idx+1} weight tiny-norm ({nw:.2e}): float64 cancellation; abs_err={aw:.2e} < 1e-9.")
        config_passed = config_passed and w_ok and b_ok

        layer_errs.append({
            "layer": l_idx + 1,
            "W_norm": nw,
            "b_norm": nb,
            "W_rel_error": ew,
            "b_rel_error": eb,
            "W_abs_error": aw,
            "b_abs_error": ab,
        })

    return {
        "activation": act,
        "init": init,
        "hidden_dims": str(h_dims),
        "synth_seed": synth_seed,
        "min_abs_hidden_preact": round(min_abs_z, 6),
        "min_grad_norm": min_grad_norm,
        "max_W_rel_error": max_w_err,
        "max_b_rel_error": max_b_err,
        "max_W_abs_error": max_w_abs,
        "max_b_abs_error": max_b_abs,
        "tolerance": tol,
        "eps": eps,
        "passed": bool(config_passed),
        "numerical_note": " ".join(notes) if notes else "All tensors well-conditioned (< 1e-5).",
        "layer_errors": layer_errs,
    }


def run_gradient_checks(eps: float = 1e-5, tol: float = 1e-5) -> dict:
    """Central finite-difference gradient check across 4 activations x 3 initializations (+ 1-layer random probe)."""
    records = []
    n_samples, d_in, h_dims, k_out = 12, 8, [6, 5], 5

    for act in VALID_ACTIVATIONS:
        for init in VALID_INITS:
            records.append(_check_single_config(act, init, n_samples, d_in, h_dims, k_out, eps, tol))

    # Supplemental 1-hidden-layer [6] probe for relu/leaky_relu with random init (well-conditioned bias norm)
    supplemental = [
        _check_single_config("relu", "random", n_samples, d_in, [6], k_out, eps, tol),
        _check_single_config("leaky_relu", "random", n_samples, d_in, [6], k_out, eps, tol),
    ]
    all_records = records + supplemental
    all_passed = all(r["passed"] for r in all_records)

    flat_df = pd.DataFrame([
        {
            "activation": r["activation"],
            "init": r["init"],
            "hidden_dims": r["hidden_dims"],
            "min_grad_norm": f"{r['min_grad_norm']:.2e}",
            "max_W_rel_error": f"{r['max_W_rel_error']:.3e}",
            "max_b_rel_error": f"{r['max_b_rel_error']:.3e}",
            "max_b_abs_error": f"{r['max_b_abs_error']:.3e}",
            "passed": r["passed"],
            "numerical_note": r["numerical_note"],
        }
        for r in all_records
    ])
    flat_df.to_csv(TAB_DIR / "p5_gradient_check.csv", index=False, encoding="utf-8")
    out = {
        "method": "central_finite_differences",
        "eps": eps,
        "tolerance": tol,
        "tiny_norm_rule": "If ||g_ana||_2 < 1e-4, require abs_error < 1e-9 and rel_error < 1e-4 (float64 cancellation guard).",
        "synthetic_shape": {"N": n_samples, "D": d_in, "hidden_dims": h_dims, "K": k_out},
        "total_configs": len(records),
        "passed_configs": sum(1 for r in records if r["passed"]),
        "supplemental_1layer_total": len(supplemental),
        "supplemental_1layer_passed": sum(1 for r in supplemental if r["passed"]),
        "all_passed": bool(all_passed),
        "results": records,
        "supplemental_1layer_random": supplemental,
    }
    (TAB_DIR / "p5_gradient_check.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def run_tiny_overfit_sanity(train_df: pd.DataFrame) -> dict:
    """Overfit 15 training utterances (3 per intent) to confirm optimization works end-to-end."""
    rng = np.random.default_rng(42)
    idxs = []
    for cls in CLASSES:
        cls_idxs = train_df.index[train_df["intent"] == cls].to_numpy()
        idxs.extend(rng.choice(cls_idxs, size=3, replace=False).tolist())
    tiny_df = train_df.loc[idxs].copy()

    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    X_tiny = vec.fit_transform(tiny_df["norm_text"].tolist()).toarray().astype(np.float64)
    y_tiny = tiny_df["intent"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)

    model = ScratchDNN(
        input_dim=X_tiny.shape[1],
        hidden_dims=[32, 16],
        output_dim=len(CLASSES),
        activation="relu",
        init="he",
        seed=42,
    )
    res = model.fit(X_tiny, y_tiny, lr=0.5, batch_size=5, epochs=250, seed=42)
    hist_df = pd.DataFrame(res["history"])
    final_loss = float(hist_df["train_loss"].iloc[-1])
    final_acc = float(hist_df["train_acc"].iloc[-1])
    passed = (final_acc == 1.0) and (final_loss < 0.05)

    # Plot sanity curve
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    axes[0].plot(hist_df["epoch"], hist_df["train_loss"], color="#C44E52", linewidth=2.0)
    axes[0].set_title("Tiny-Dataset Sanity Check: Loss (n=15)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Categorical Cross-Entropy")
    axes[1].plot(hist_df["epoch"], hist_df["train_acc"], color="#55A868", linewidth=2.0)
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_title("Tiny-Dataset Sanity Check: Accuracy (n=15)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Train Accuracy")
    fig.suptitle(
        f"P5: Tiny-Dataset Overfitting Sanity Check (Final Loss={final_loss:.4f}, Final Acc={final_acc:.3f})",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "p5_tiny_overfit_sanity.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    out = {
        "n_samples": 15,
        "per_intent": 3,
        "input_dim": int(X_tiny.shape[1]),
        "hidden_dims": [32, 16],
        "param_count": model.count_parameters(),
        "lr": 0.5,
        "batch_size": 5,
        "epochs": 250,
        "final_train_loss": round(final_loss, 6),
        "final_train_acc": round(final_acc, 6),
        "train_time_sec": round(res["train_time_sec"], 4),
        "passed": bool(passed),
    }
    (TAB_DIR / "p5_tiny_overfit_sanity.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def extract_char_chi2_features(train_texts: list[str], y_train: np.ndarray, eval_texts: list[str], k: int = 2000):
    """Fit char_wb (3,5) TF-IDF + Chi2(k=2000) STRICTLY on train_texts only."""
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    X_tr_sp = vec.fit_transform(train_texts)
    X_ev_sp = vec.transform(eval_texts)
    sel = SafeSelectKBest(score_func=chi2, k=k)
    X_tr = sel.fit_transform(X_tr_sp, y_train).toarray().astype(np.float64)
    X_ev = sel.transform(X_ev_sp).toarray().astype(np.float64)
    return X_tr, X_ev


def run_bounded_baseline(train_df: pd.DataFrame, val_df: pd.DataFrame) -> dict:
    """Bounded P5 baseline: [2000 -> 64 -> 32 -> 5], ReLU, He init, vanilla Mini-Batch GD."""
    y_tr = train_df["intent"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    y_va = val_df["intent"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    groups_tr = train_df["group_id"].values
    reps_va = val_df["linguistic_representation"].values

    X_tr_texts = train_df["norm_text"].tolist()
    X_va_texts = val_df["norm_text"].tolist()

    # 1. Fit char_tfidf + chi2_k2000 strictly on full train.csv
    X_tr, X_va = extract_char_chi2_features(X_tr_texts, y_tr, X_va_texts, k=2000)
    assert X_tr.shape == (315, 2000) and X_va.shape == (69, 2000)

    hidden_dims = [64, 32]
    lr = 0.5
    batch_size = 32
    epochs = 150

    model = ScratchDNN(
        input_dim=X_tr.shape[1],
        hidden_dims=hidden_dims,
        output_dim=len(CLASSES),
        activation="relu",
        init="he",
        seed=42,
    )
    fit_out = model.fit(
        X_tr,
        y_tr,
        X_val=X_va,
        y_val=y_va,
        lr=lr,
        batch_size=batch_size,
        epochs=epochs,
        seed=42,
    )
    hist_df = pd.DataFrame(fit_out["history"])
    hist_df.to_csv(TAB_DIR / "p5_dnn_baseline_history.csv", index=False, encoding="utf-8")

    # 2. Explicit deterministic reproducibility check (identical seed=42)
    model_rep = ScratchDNN(
        input_dim=X_tr.shape[1],
        hidden_dims=hidden_dims,
        output_dim=len(CLASSES),
        activation="relu",
        init="he",
        seed=42,
    )
    model_rep.fit(X_tr, y_tr, lr=lr, batch_size=batch_size, epochs=epochs, seed=42)
    max_w_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(model.weights, model_rep.weights))
    max_b_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(model.biases, model_rep.biases))
    repro_ok = (max_w_diff == 0.0) and (max_b_diff == 0.0)
    assert repro_ok, f"Reproducibility failure: max_w_diff={max_w_diff}, max_b_diff={max_b_diff}"

    # 3. Validation metrics & inference latency
    t_inf0 = time.perf_counter()
    val_probs = model.predict_proba(X_va)
    val_preds = np.argmax(val_probs, axis=1)
    infer_ms = (time.perf_counter() - t_inf0) * 1000.0

    y_va_bin = label_binarize(y_va, classes=list(range(len(CLASSES))))
    val_acc = float(accuracy_score(y_va, val_preds))
    val_mf1 = float(f1_score(y_va, val_preds, average="macro"))
    val_wf1 = float(f1_score(y_va, val_preds, average="weighted"))
    val_prec = float(precision_score(y_va, val_preds, average="macro", zero_division=0))
    val_rec = float(recall_score(y_va, val_preds, average="macro", zero_division=0))
    val_auc = float(roc_auc_score(y_va_bin, val_probs, average="macro"))

    per_rep = {}
    for rep in REPS:
        m = reps_va == rep
        per_rep[rep] = {
            "accuracy": round(float(accuracy_score(y_va[m], val_preds[m])), 4),
            "macro_f1": round(float(f1_score(y_va[m], val_preds[m], average="macro")), 4),
        }

    # 4. 5-fold StratifiedGroupKFold check on train.csv (features fit INSIDE each fold!)
    cv = StratifiedGroupKFold(n_splits=5)
    cv_f1s, cv_accs = [], []
    for fold_idx, (tr_i, va_i) in enumerate(cv.split(X_tr_texts, y_tr, groups_tr)):
        assert len(set(groups_tr[tr_i]) & set(groups_tr[va_i])) == 0
        X_f_tr, X_f_va = extract_char_chi2_features(
            [X_tr_texts[i] for i in tr_i],
            y_tr[tr_i],
            [X_tr_texts[i] for i in va_i],
            k=2000,
        )
        m_cv = ScratchDNN(
            input_dim=X_f_tr.shape[1],
            hidden_dims=hidden_dims,
            output_dim=len(CLASSES),
            activation="relu",
            init="he",
            seed=42,
        )
        m_cv.fit(X_f_tr, y_tr[tr_i], lr=lr, batch_size=batch_size, epochs=epochs, seed=42)
        p_cv = m_cv.predict(X_f_va)
        cv_f1s.append(float(f1_score(y_tr[va_i], p_cv, average="macro")))
        cv_accs.append(float(accuracy_score(y_tr[va_i], p_cv)))

    # 5. Save predictions & plots
    pred_payload = {
        "architecture": f"{X_tr.shape[1]}->{hidden_dims[0]}->{hidden_dims[1]}->{len(CLASSES)}",
        "sample_id": val_df["sample_id"].tolist(),
        "group_id": val_df["group_id"].tolist(),
        "linguistic_representation": val_df["linguistic_representation"].tolist(),
        "y_true": [CLASSES[i] for i in y_va],
        "y_pred": [CLASSES[i] for i in val_preds],
    }
    (TAB_DIR / "p5_dnn_val_predictions.json").write_text(json.dumps(pred_payload, indent=2), encoding="utf-8")

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6))
    axes[0].plot(hist_df["epoch"], hist_df["train_loss"], label="Train Loss", color="#4C72B0", linewidth=2.0)
    axes[0].plot(hist_df["epoch"], hist_df["val_loss"], label="Val Loss (100% Human)", color="#C44E52", linewidth=2.0)
    axes[0].set_title("Categorical Cross-Entropy Loss", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].plot(hist_df["epoch"], hist_df["train_acc"], label="Train Accuracy", color="#4C72B0", linewidth=2.0)
    axes[1].plot(hist_df["epoch"], hist_df["val_acc"], label="Val Accuracy", color="#55A868", linewidth=2.0)
    axes[1].plot(hist_df["epoch"], hist_df["val_macro_f1"], label="Val Macro-F1", color="#DD8452", linewidth=1.8, linestyle="--")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_title("Accuracy & Validation Macro-F1", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].legend()

    fig.suptitle(
        f"P5 Baseline Scratch NumPy DNN [2000-64-32-5, ReLU, He, Vanilla MBGD lr={lr}, bs={batch_size}]",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "p5_dnn_baseline_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Confusion matrix
    short_labels = ["Adm", "Fees", "Exam", "Host", "Plac"]
    cm = confusion_matrix(y_va, val_preds, labels=list(range(len(CLASSES))))
    fig, ax = plt.subplots(figsize=(5.8, 4.9))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, xticklabels=short_labels, yticklabels=short_labels, ax=ax)
    ax.set_title(
        f"P5 Scratch DNN Baseline (Val n=69, 100% Human)\nAcc={val_acc:.3f} | Macro-F1={val_mf1:.3f} | ROC-AUC={val_auc:.3f}",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "p5_dnn_val_confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "phase": "P5",
        "sealed_test_touched": False,
        "framework": "Pure NumPy only (zero DL/autograd/sklearn NN libraries)",
        "features": "char_wb (3,5) TF-IDF sublinear_tf=True + Chi2(k=2000), fit on train only",
        "layer_dims": model.layer_dims,
        "activation": "relu",
        "init": "he",
        "optimizer": "vanilla_minibatch_gd",
        "lr": lr,
        "batch_size": batch_size,
        "epochs": epochs,
        "seed": 42,
        "parameter_count": model.count_parameters(),
        "cumulative_updates": int(fit_out["cumulative_updates"]),
        "train_time_sec": round(float(fit_out["train_time_sec"]), 4),
        "val_infer_time_ms": round(infer_ms, 3),
        "val_infer_ms_per_sample": round(infer_ms / len(y_va), 4),
        "final_train_loss": float(hist_df["train_loss"].iloc[-1]),
        "final_train_acc": float(hist_df["train_acc"].iloc[-1]),
        "final_val_loss": float(hist_df["val_loss"].iloc[-1]),
        "val_accuracy": round(val_acc, 4),
        "val_macro_f1": round(val_mf1, 4),
        "val_weighted_f1": round(val_wf1, 4),
        "val_macro_precision": round(val_prec, 4),
        "val_macro_recall": round(val_rec, 4),
        "val_roc_auc_ovr": round(val_auc, 4),
        "per_rep_val": per_rep,
        "cv_5fold_group_macro_f1_mean": round(float(np.mean(cv_f1s)), 4),
        "cv_5fold_group_macro_f1_std": round(float(np.std(cv_f1s)), 4),
        "cv_5fold_group_acc_mean": round(float(np.mean(cv_accs)), 4),
        "reproducibility_check": {
            "passed": bool(repro_ok),
            "max_abs_weight_diff": max_w_diff,
            "max_abs_bias_diff": max_b_diff,
        },
        "best_val_epoch": int(hist_df.loc[hist_df["val_macro_f1"].idxmax(), "epoch"]),
        "best_val_macro_f1_observed": float(hist_df["val_macro_f1"].max()),
        "min_val_loss_epoch": int(hist_df.loc[hist_df["val_loss"].idxmin(), "epoch"]),
        "min_val_loss_observed": float(hist_df["val_loss"].min()),
    }
    (TAB_DIR / "p5_dnn_baseline_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(TRAIN_CSV, encoding="utf-8")
    val_df = pd.read_csv(VAL_CSV, encoding="utf-8")
    assert len(train_df) == 315 and train_df["group_id"].nunique() == 105
    assert len(val_df) == 69 and (val_df["ai_assisted"] == False).all()

    train_df["norm_text"] = train_df["text"].apply(normalize_text)
    val_df["norm_text"] = val_df["text"].apply(normalize_text)

    # Part A: Gradient check
    grad_res = run_gradient_checks(eps=1e-5, tol=1e-5)
    max_w = max(r["max_W_rel_error"] for r in grad_res["results"])
    max_b = max(r["max_b_rel_error"] for r in grad_res["results"])
    print(f"[PART A GRAD CHECK] {grad_res['passed_configs']}/{grad_res['total_configs']} passed | max_W_err={max_w:.3e} | max_b_err={max_b:.3e}")
    if not grad_res["all_passed"]:
        raise SystemExit("GRADIENT CHECK FAILED — stopping immediately.")

    # Part B: Tiny-dataset overfit sanity check
    tiny_res = run_tiny_overfit_sanity(train_df)
    print(f"[PART B TINY OVERFIT] passed={tiny_res['passed']} | loss={tiny_res['final_train_loss']:.6f} | acc={tiny_res['final_train_acc']:.4f}")
    if not tiny_res["passed"]:
        raise SystemExit("TINY-DATASET OVERFITTING CHECK FAILED — stopping immediately.")

    # Part C: Bounded baseline training
    base_ckpt = CKPT_DIR / "baseline_summary.json"
    if base_ckpt.exists() and not args.force:
        base_res = json.loads(base_ckpt.read_text(encoding="utf-8"))
        print("[PART C BASELINE] Loaded from checkpoint.")
    else:
        base_res = run_bounded_baseline(train_df, val_df)
        base_ckpt.write_text(json.dumps(base_res, indent=2), encoding="utf-8")

    print(
        f"[PART C BASELINE] params={base_res['parameter_count']} | updates={base_res['cumulative_updates']} | "
        f"train_time={base_res['train_time_sec']:.3f}s | CV_F1={base_res['cv_5fold_group_macro_f1_mean']:.4f}±{base_res['cv_5fold_group_macro_f1_std']:.4f} | "
        f"VAL_Acc={base_res['val_accuracy']:.4f} | VAL_F1={base_res['val_macro_f1']:.4f} | AUC={base_res['val_roc_auc_ovr']:.4f} | "
        f"repro={base_res['reproducibility_check']['passed']}"
    )
    print(
        f"  Observational curve extrema (NO early stopping applied in P5): "
        f"min_val_loss={base_res['min_val_loss_observed']:.4f} @ epoch {base_res['min_val_loss_epoch']} | "
        f"best_val_F1={base_res['best_val_macro_f1_observed']:.4f} @ epoch {base_res['best_val_epoch']}"
    )


if __name__ == "__main__":
    main()
