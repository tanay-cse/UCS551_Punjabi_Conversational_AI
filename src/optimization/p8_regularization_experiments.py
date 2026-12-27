"""P8: Regularization & Generalization Experiments (Pure NumPy ScratchDNN).

Strict leakage & integrity guardrails:
- NEVER opens or references data/splits/test_SEALED.csv.
- Preserves frozen ScratchDNN, optimizers, and trainer untouched.
- For early-stopping CV runs, splits EACH outer training fold internally into a
  group-disjoint inner-train (~67g) + inner-monitor (~17g) partition. The outer scoring
  fold is NEVER used for feature fitting or early stopping.
- For shortlisted val.csv evaluation, early stopping uses a training-only group-disjoint
  internal monitor split (84g train / 21g monitor from train.csv) OR a CV-derived median
  restored epoch budget on full 105g train.csv. val.csv is NEVER used to stop training.
- Checkpoints every completed config/seed under results/tables/p8_checkpoints/.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import label_binarize

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.p5_verify_and_baseline import CLASS_TO_IDX, extract_char_chi2_features
from src.models.scratch_dnn import ScratchDNN, categorical_cross_entropy, one_hot
from src.optimization.optimizers import create_optimizer
from src.optimization.regularization import (
    EarlyStopping,
    compute_reg_penalty,
    compute_regularized_gradients,
    forward_with_dropout,
    train_regularized_dnn,
)
from src.preprocessing.p2_features import normalize_text

TRAIN_CSV = ROOT / "data/splits/train.csv"
VAL_CSV = ROOT / "data/splits/val.csv"
CKPT_DIR = ROOT / "results/tables/p8_checkpoints"
TAB_DIR = ROOT / "results/tables"
FIG_DIR = ROOT / "results/figures"

NUM_CLASSES = 5
MAX_EPOCHS = 150
SEEDS = [42, 43, 44, 45, 46]
ES_PATIENCE = 15
ES_MIN_DELTA = 1e-4

BASE_CONFIGS = [
    {
        "base_id": "p7_best_cv",
        "hidden_dims": [64, 32],
        "activation": "tanh",
        "init": "he",
        "opt_type": "minibatch_gd",
        "opt_kwargs": {"lr": 0.1},
        "batch_size": 32,
    },
    {
        "base_id": "p7_compact_tradeoff",
        "hidden_dims": [32, 16],
        "activation": "tanh",
        "init": "he",
        "opt_type": "minibatch_gd",
        "opt_kwargs": {"lr": 0.1},
        "batch_size": 32,
    },
    {
        "base_id": "p7_alt_optimizer",
        "hidden_dims": [64, 32],
        "activation": "tanh",
        "init": "he",
        "opt_type": "adam",
        "opt_kwargs": {"lr": 0.0001, "beta1": 0.9, "beta2": 0.999, "eps": 1e-8},
        "batch_size": 32,
    },
]


def rel_err(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / max(float(np.linalg.norm(a) + np.linalg.norm(b)), 1e-12))


def run_reg_gradient_checks(eps: float = 1e-5, tol: float = 1e-5) -> dict:
    """Numerical central finite-difference checks for L1, L2, inverted dropout, and combined."""
    rng = np.random.default_rng(42)
    X = rng.normal(size=(12, 8)).astype(np.float64)
    y_oh = one_hot(np.array([i % 5 for i in range(12)], dtype=np.int64), 5)

    mask_rng = np.random.default_rng(123)
    p = 0.3
    fixed_masks = [
        (mask_rng.random((12, 6)) >= p).astype(np.float64) / (1.0 - p),
        (mask_rng.random((12, 5)) >= p).astype(np.float64) / (1.0 - p),
    ]

    cases = [
        ("l2_only", 0.0, 0.05, 0.0, None),
        ("l1_only", 0.05, 0.0, 0.0, None),
        ("dropout_only", 0.0, 0.0, p, fixed_masks),
        ("combined_l1_l2_dropout", 0.02, 0.05, p, fixed_masks),
    ]
    rows = []
    all_passed = True

    for name, l1, l2, dr, masks in cases:
        model = ScratchDNN(8, [6, 5], 5, activation="tanh", init="he", seed=7)
        bw, bb = model.get_parameters()
        # Ensure L1 weights stay strictly away from non-differentiable kink at 0
        if l1 > 0.0:
            bw = [np.where(np.abs(w) < 0.05, np.where(w >= 0, 0.08, -0.08), w) for w in bw]
            model.set_parameters(bw, bb)

        _, _, _, dW_a, db_a = compute_regularized_gradients(
            model, X, y_oh, l1_lambda=l1, l2_lambda=l2, dropout_rate=dr, training=True, fixed_masks=masks
        )
        max_w_e = 0.0
        max_b_e = 0.0
        for l_idx in range(model.num_layers):
            num_w = np.zeros_like(bw[l_idx])
            it_w = np.nditer(bw[l_idx], flags=["multi_index"])
            for _ in it_w:
                mi = it_w.multi_index
                wp = [w.copy() for w in bw]
                wn = [w.copy() for w in bw]
                wp[l_idx][mi] += eps
                wn[l_idx][mi] -= eps
                model.set_parameters(wp, bb)
                lp = categorical_cross_entropy(forward_with_dropout(model, X, dr, True, fixed_masks=masks)[0], y_oh) + compute_reg_penalty(wp, l1, l2)[2]
                model.set_parameters(wn, bb)
                ln = categorical_cross_entropy(forward_with_dropout(model, X, dr, True, fixed_masks=masks)[0], y_oh) + compute_reg_penalty(wn, l1, l2)[2]
                num_w[mi] = (lp - ln) / (2.0 * eps)

            num_b = np.zeros_like(bb[l_idx])
            it_b = np.nditer(bb[l_idx], flags=["multi_index"])
            for _ in it_b:
                mi = it_b.multi_index
                bp = [b.copy() for b in bb]
                bn = [b.copy() for b in bb]
                bp[l_idx][mi] += eps
                bn[l_idx][mi] -= eps
                model.set_parameters(bw, bp)
                lp = categorical_cross_entropy(forward_with_dropout(model, X, dr, True, fixed_masks=masks)[0], y_oh) + compute_reg_penalty(bw, l1, l2)[2]
                model.set_parameters(bw, bn)
                ln = categorical_cross_entropy(forward_with_dropout(model, X, dr, True, fixed_masks=masks)[0], y_oh) + compute_reg_penalty(bw, l1, l2)[2]
                num_b[mi] = (lp - ln) / (2.0 * eps)

            model.set_parameters(bw, bb)
            max_w_e = max(max_w_e, rel_err(dW_a[l_idx], num_w))
            max_b_e = max(max_b_e, rel_err(db_a[l_idx], num_b))

        passed = (max_w_e < tol) and (max_b_e < tol)
        all_passed = all_passed and passed
        rows.append({
            "case": name,
            "l1_lambda": l1,
            "l2_lambda": l2,
            "dropout_rate": dr,
            "max_W_rel_error": max_w_e,
            "max_b_rel_error": max_b_e,
            "passed": bool(passed),
        })

    pd.DataFrame([
        {**r, "max_W_rel_error": f"{r['max_W_rel_error']:.3e}", "max_b_rel_error": f"{r['max_b_rel_error']:.3e}"}
        for r in rows
    ]).to_csv(TAB_DIR / "p8_reg_gradient_check.csv", index=False, encoding="utf-8")

    out = {"eps": eps, "tolerance": tol, "all_passed": bool(all_passed), "cases": rows}
    (TAB_DIR / "p8_reg_gradient_check.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def run_cv_regime(
    ckpt_name: str,
    base: dict,
    outer_cache: list,
    inner_cache: list,
    reg_cfg: dict,
    force: bool,
) -> dict:
    ckpt = CKPT_DIR / f"{ckpt_name}.json"
    if ckpt.exists() and not force:
        return json.loads(ckpt.read_text(encoding="utf-8"))

    use_es = bool(reg_cfg.get("use_es", False))
    fold_rows = []
    for f_idx in range(len(outer_cache)):
        if use_es:
            _, X_fit, y_fit, X_mon, y_mon, X_score, y_score = inner_cache[f_idx]
            es = EarlyStopping(patience=ES_PATIENCE, min_delta=ES_MIN_DELTA, mode="min")
        else:
            _, X_fit, y_fit, X_score, y_score = outer_cache[f_idx]
            X_mon, y_mon, es = None, None, None

        model = ScratchDNN(
            X_fit.shape[1],
            base["hidden_dims"],
            NUM_CLASSES,
            activation=base["activation"],
            init=base["init"],
            seed=42,
        )
        opt = create_optimizer(base["opt_type"], **base["opt_kwargs"])
        out = train_regularized_dnn(
            model=model,
            optimizer=opt,
            X_train=X_fit,
            y_train=y_fit,
            X_monitor=X_mon,
            y_monitor=y_mon,
            batch_size=base["batch_size"],
            epochs=MAX_EPOCHS,
            seed=42,
            l1_lambda=reg_cfg["l1"],
            l2_lambda=reg_cfg["l2"],
            dropout_rate=reg_cfg["dropout"],
            early_stopping=es,
        )
        sc = model.evaluate(X_score, y_score)
        tr = model.evaluate(X_fit, y_fit)
        fold_rows.append({
            "fold": f_idx,
            "score_acc": round(sc["accuracy"], 4),
            "score_macro_f1": round(sc["macro_f1"], 4),
            "score_ce_loss": round(sc["loss"], 4),
            "train_ce_loss": round(tr["loss"], 4),
            "stopped_epoch": out["stopped_epoch"],
            "restored_epoch": out["restored_epoch"],
            "updates": out["cumulative_updates"],
            "train_time_sec": out["train_time_sec"],
            "w_l2_norm": out["final_weight_l2_norm"],
            "w_sparsity": out["final_weight_sparsity"],
            "diverged": out["diverged"],
        })

    rec = {
        "config_id": ckpt_name,
        "base_id": base["base_id"],
        "regime_id": reg_cfg["regime_id"],
        "l1_lambda": reg_cfg["l1"],
        "l2_lambda": reg_cfg["l2"],
        "dropout_rate": reg_cfg["dropout"],
        "use_es": use_es,
        "cv_acc_mean": round(float(np.mean([r["score_acc"] for r in fold_rows])), 4),
        "cv_acc_std": round(float(np.std([r["score_acc"] for r in fold_rows])), 4),
        "cv_macro_f1_mean": round(float(np.mean([r["score_macro_f1"] for r in fold_rows])), 4),
        "cv_macro_f1_std": round(float(np.std([r["score_macro_f1"] for r in fold_rows])), 4),
        "cv_ce_loss_mean": round(float(np.mean([r["score_ce_loss"] for r in fold_rows])), 4),
        "cv_median_restored_epoch": int(round(float(np.median([r["restored_epoch"] for r in fold_rows])))),
        "cv_mean_stopped_epoch": round(float(np.mean([r["stopped_epoch"] for r in fold_rows])), 1),
        "cv_mean_w_norm": round(float(np.mean([r["w_l2_norm"] for r in fold_rows])), 3),
        "cv_mean_sparsity": round(float(np.mean([r["w_sparsity"] for r in fold_rows])), 4),
        "mean_fold_time_sec": round(float(np.mean([r["train_time_sec"] for r in fold_rows])), 3),
        "n_diverged_folds": sum(1 for r in fold_rows if r["diverged"]),
        "fold_rows": fold_rows,
    }
    ckpt.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return rec


def make_plots(all_cv_df: pd.DataFrame, val_sum_df: pd.DataFrame, curves_for_plot: dict) -> None:
    sns.set_theme(style="whitegrid")

    # 1. CV Regularization Comparison across all 3 bases
    fig, ax = plt.subplots(figsize=(14.5, 5.6))
    reg_order = [
        "none", "l2_1e-4", "l2_1e-3", "l2_1e-2", "l1_1e-5", "l1_1e-4",
        "dropout_0.2", "dropout_0.4", "early_stop",
        "l2_plus_dropout", "l2_plus_es", "l2_dropout_es",
    ]
    sub = all_cv_df.copy()
    sub["regime_id"] = pd.Categorical(sub["regime_id"], categories=reg_order, ordered=True)
    sub = sub.sort_values(["regime_id", "base_id"])
    sns.barplot(data=sub, x="regime_id", y="cv_macro_f1_mean", hue="base_id", ax=ax, palette="Set2")
    ax.set_ylim(0.55, 0.90)
    ax.set_ylabel("5-Fold Outer Group CV Macro-F1")
    ax.set_xlabel("Regularization Regime (Stages 1 & 2)")
    ax.set_title("P8: Regularization & Early-Stopping Comparison on 5-Fold Group CV (Outer Fold Isolated)", fontsize=12.5, fontweight="bold")
    ax.tick_params(axis="x", rotation=24)
    ax.legend(title="P7 Base Model", frameon=True, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "p8_regularization_comparison.png", dpi=150)
    plt.close(fig)

    # 2. Overfitting Learning Curves (Before vs After Regularization, mandatory PDF Section 5 plot)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), sharey=True)
    for ax, base in zip(axes, BASE_CONFIGS):
        bid = base["base_id"]
        h_unreg = pd.DataFrame(curves_for_plot[f"{bid}__unreg_baseline"])
        h_reg = pd.DataFrame(curves_for_plot[f"{bid}__best_reg_no_es"])
        ax.plot(h_unreg["epoch"], h_unreg["train_ce_loss"], color="#4C72B0", linestyle="--", linewidth=1.6, label="Unreg Train CE")
        ax.plot(h_unreg["epoch"], h_unreg["val_ce_loss"], color="#C44E52", linestyle="--", linewidth=1.6, label="Unreg Val CE")
        ax.plot(h_reg["epoch"], h_reg["train_ce_loss"], color="#4C72B0", linewidth=2.1, label="Best Reg Train CE")
        ax.plot(h_reg["epoch"], h_reg["val_ce_loss"], color="#C44E52", linewidth=2.1, label="Best Reg Val CE")
        ax.set_title(f"{bid}", fontsize=11.0, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Cross-Entropy Loss" if ax is axes[0] else "")
        ax.set_ylim(0.0, 1.55)
        ax.legend(fontsize=8.0, loc="upper right", frameon=True)
    fig.suptitle("P8: Overfitting Analysis — Train vs. Validation Cross-Entropy Loss (Before vs. After Regularization, Seed 42)", fontsize=12.8, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "p8_overfitting_learning_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3. Generalization Gap & Weight Norms
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.2))
    sns.barplot(data=val_sum_df, x="base_id", y="acc_gen_gap_mean", hue="variant", ax=axes[0], palette="muted")
    axes[0].set_ylabel("Accuracy Generalization Gap (Train − Val)")
    axes[0].set_xlabel("")
    axes[0].set_title("Generalization Gap Before vs. After Regularization", fontsize=11.2, fontweight="bold")
    axes[0].legend(fontsize=8.0, title="Variant", frameon=True)

    sns.barplot(data=val_sum_df, x="base_id", y="weight_l2_norm_mean", hue="variant", ax=axes[1], palette="muted")
    axes[1].set_ylabel("Final L2 Weight Norm ||W||_F")
    axes[1].set_xlabel("")
    axes[1].set_title("Weight Norm Shrinkage Across Regularized Variants", fontsize=11.2, fontweight="bold")
    axes[1].legend(fontsize=8.0, title="Variant", frameon=True)

    fig.suptitle("P8: Generalization Gap & Weight-Norm Diagnostics (5-Seed Mean)", fontsize=12.8, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "p8_generalization_gap_and_norms.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 4. Early-Stopping Diagnostics & Accuracy-Efficiency Tradeoff
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.2))
    es_sub = val_sum_df[val_sum_df["variant"].isin(["best_es_internal_mon", "best_es_cv_epoch_refit"])].copy()
    x_e = np.arange(len(es_sub))
    w = 0.36
    axes[0].bar(x_e - w / 2, es_sub["stopped_epoch_mean"], w, label="Stopped Epoch", color="#4C72B0")
    axes[0].bar(x_e + w / 2, es_sub["restored_epoch_mean"], w, label="Restored Checkpoint Epoch", color="#55A868")
    axes[0].set_xticks(x_e)
    axes[0].set_xticklabels([f"{r['base_id'].replace('p7_','')}\n({r['variant'].replace('best_es_','')})" for _, r in es_sub.iterrows()], rotation=18, ha="right", fontsize=8.0)
    axes[0].set_ylabel("Epoch")
    axes[0].set_title("Early-Stopping Stopped vs. Restored Epochs", fontsize=11.2, fontweight="bold")
    axes[0].legend(frameon=True)

    for _, r in val_sum_df.iterrows():
        marker = "o" if r["parameter_count"] > 100000 else "^"
        axes[1].scatter(
            r["train_time_sec_median"],
            r["val_macro_f1_mean"],
            s=130,
            marker=marker,
            edgecolor="black",
            linewidth=0.6,
            alpha=0.88,
            label=f"{r['base_id'].replace('p7_','')}:{r['variant'][:10]}",
        )
    axes[1].set_xlabel("Median Training Time per Seed (s)")
    axes[1].set_ylabel("Validation Macro-F1 (5-Seed Mean, n=69)")
    axes[1].set_ylim(0.55, 0.85)
    axes[1].set_title("Accuracy–Efficiency Tradeoff (Circle=130k, Triangle=64.6k)", fontsize=10.8, fontweight="bold")
    axes[1].legend(fontsize=6.8, loc="lower right", ncol=2, frameon=True)

    fig.suptitle("P8: Early-Stopping Diagnostics & Accuracy-Efficiency Tradeoff", fontsize=12.8, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "p8_early_stopping_and_tradeoff.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # Part 0: Gradient Checks
    gc = run_reg_gradient_checks(eps=1e-5, tol=1e-5)
    print(f"[PART 0 REG GRAD CHECK] all_passed={gc['all_passed']}")
    for c in gc["cases"]:
        print(f"  {c['case']:24s}: W_err={c['max_W_rel_error']:.3e} | b_err={c['max_b_rel_error']:.3e} | passed={c['passed']}")
    if not gc["all_passed"]:
        raise SystemExit("REGULARIZATION GRADIENT CHECK FAILED — stopping immediately.")

    train_df = pd.read_csv(TRAIN_CSV, encoding="utf-8")
    val_df = pd.read_csv(VAL_CSV, encoding="utf-8")
    assert len(train_df) == 315 and train_df["group_id"].nunique() == 105
    assert len(val_df) == 69 and (val_df["ai_assisted"] == False).all()

    train_df["norm_text"] = train_df["text"].apply(normalize_text)
    val_df["norm_text"] = val_df["text"].apply(normalize_text)
    y_tr = train_df["intent"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    y_va = val_df["intent"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    groups_tr = train_df["group_id"].values
    X_tr_texts = train_df["norm_text"].tolist()
    X_va_texts = val_df["norm_text"].tolist()

    # Build outer 5-fold cache AND strictly group-disjoint inner-train/inner-monitor cache
    cv_outer = StratifiedGroupKFold(n_splits=5)
    outer_cache = []
    inner_cache = []
    for f_idx, (tr_i, sc_i) in enumerate(cv_outer.split(X_tr_texts, y_tr, groups_tr)):
        assert len(set(groups_tr[tr_i]) & set(groups_tr[sc_i])) == 0
        X_out_tr, X_out_sc = extract_char_chi2_features(
            [X_tr_texts[i] for i in tr_i], y_tr[tr_i], [X_tr_texts[i] for i in sc_i], k=2000
        )
        outer_cache.append((f_idx, X_out_tr, y_tr[tr_i], X_out_sc, y_tr[sc_i]))

        # Internal group-disjoint split inside outer training fold for ES (outer score fold NEVER touched!)
        sub_texts = [X_tr_texts[i] for i in tr_i]
        sub_y = y_tr[tr_i]
        sub_g = groups_tr[tr_i]
        cv_inner = StratifiedGroupKFold(n_splits=5)
        in_tr_i, in_mon_i = next(cv_inner.split(sub_texts, sub_y, sub_g))
        assert len(set(sub_g[in_tr_i]) & set(sub_g[in_mon_i])) == 0
        assert len(set(sub_g[in_tr_i]) & set(groups_tr[sc_i])) == 0
        assert len(set(sub_g[in_mon_i]) & set(groups_tr[sc_i])) == 0

        X_in_tr, X_in_mon = extract_char_chi2_features(
            [sub_texts[i] for i in in_tr_i], sub_y[in_tr_i], [sub_texts[i] for i in in_mon_i], k=2000
        )
        # Fit outer score fold transform using the SAME inner-train extractor (zero leakage!)
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.feature_selection import chi2
        from src.preprocessing.p3_feature_experiments import SafeSelectKBest
        vec_in = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        X_it_sp = vec_in.fit_transform([sub_texts[i] for i in in_tr_i])
        X_im_sp = vec_in.transform([sub_texts[i] for i in in_mon_i])
        X_sc_sp = vec_in.transform([X_tr_texts[i] for i in sc_i])
        sel_in = SafeSelectKBest(score_func=chi2, k=2000)
        X_in_tr = sel_in.fit_transform(X_it_sp, sub_y[in_tr_i]).toarray().astype(np.float64)
        X_in_mon = sel_in.transform(X_im_sp).toarray().astype(np.float64)
        X_in_sc = sel_in.transform(X_sc_sp).toarray().astype(np.float64)
        inner_cache.append((f_idx, X_in_tr, sub_y[in_tr_i], X_in_mon, sub_y[in_mon_i], X_in_sc, y_tr[sc_i]))

    # Stage 1: Individual Techniques (3 x 9 = 27 CV configs)
    s1_regimes = [
        {"regime_id": "none", "l1": 0.0, "l2": 0.0, "dropout": 0.0, "use_es": False},
        {"regime_id": "l2_1e-4", "l1": 0.0, "l2": 1e-4, "dropout": 0.0, "use_es": False},
        {"regime_id": "l2_1e-3", "l1": 0.0, "l2": 1e-3, "dropout": 0.0, "use_es": False},
        {"regime_id": "l2_1e-2", "l1": 0.0, "l2": 1e-2, "dropout": 0.0, "use_es": False},
        {"regime_id": "l1_1e-5", "l1": 1e-5, "l2": 0.0, "dropout": 0.0, "use_es": False},
        {"regime_id": "l1_1e-4", "l1": 1e-4, "l2": 0.0, "dropout": 0.0, "use_es": False},
        {"regime_id": "dropout_0.2", "l1": 0.0, "l2": 0.0, "dropout": 0.2, "use_es": False},
        {"regime_id": "dropout_0.4", "l1": 0.0, "l2": 0.0, "dropout": 0.4, "use_es": False},
        {"regime_id": "early_stop", "l1": 0.0, "l2": 0.0, "dropout": 0.0, "use_es": True},
    ]
    s1_recs = []
    for base in BASE_CONFIGS:
        for reg in s1_regimes:
            rec = run_cv_regime(f"s1_{base['base_id']}__{reg['regime_id']}", base, outer_cache, inner_cache, reg, args.force)
            s1_recs.append(rec)
        print(f"[STAGE 1 DONE] {base['base_id']}")
    s1_df = pd.DataFrame([{k: v for k, v in r.items() if k != "fold_rows"} for r in s1_recs])
    s1_df.to_csv(TAB_DIR / "p8_stage1_individual_cv.csv", index=False, encoding="utf-8")

    # Stage 2: Bounded Combinations (3 x 3 = 9 CV configs)
    s2_recs = []
    for base in BASE_CONFIGS:
        bid = base["base_id"]
        b_s1 = [r for r in s1_recs if r["base_id"] == bid]
        best_l2 = max([r for r in b_s1 if r["regime_id"].startswith("l2_")], key=lambda r: r["cv_macro_f1_mean"])["l2_lambda"]
        best_dr = max([r for r in b_s1 if r["regime_id"].startswith("dropout_")], key=lambda r: r["cv_macro_f1_mean"])["dropout_rate"]
        combos = [
            {"regime_id": "l2_plus_dropout", "l1": 0.0, "l2": best_l2, "dropout": best_dr, "use_es": False},
            {"regime_id": "l2_plus_es", "l1": 0.0, "l2": best_l2, "dropout": 0.0, "use_es": True},
            {"regime_id": "l2_dropout_es", "l1": 0.0, "l2": best_l2, "dropout": best_dr, "use_es": True},
        ]
        for reg in combos:
            rec = run_cv_regime(f"s2_{bid}__{reg['regime_id']}", base, outer_cache, inner_cache, reg, args.force)
            s2_recs.append(rec)
        print(f"[STAGE 2 DONE] {bid} (l2*={best_l2}, drop*={best_dr})")
    s2_df = pd.DataFrame([{k: v for k, v in r.items() if k != "fold_rows"} for r in s2_recs])
    s2_df.to_csv(TAB_DIR / "p8_stage2_combinations_cv.csv", index=False, encoding="utf-8")

    all_cv_recs = s1_recs + s2_recs
    all_cv_df = pd.concat([s1_df, s2_df], ignore_index=True)

    # Stage 3: Shortlisted Val Evaluation (3 bases x 4 variants x 5 matched seeds = 60 runs)
    X_tr_full, X_va_full = extract_char_chi2_features(X_tr_texts, y_tr, X_va_texts, k=2000)
    # Training-only group-disjoint internal monitor split (84g train / 21g monitor) for val ES
    tr_i_es, mon_i_es = next(StratifiedGroupKFold(n_splits=5).split(X_tr_texts, y_tr, groups_tr))
    assert len(set(groups_tr[tr_i_es]) & set(groups_tr[mon_i_es])) == 0
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.feature_selection import chi2
    from src.preprocessing.p3_feature_experiments import SafeSelectKBest
    vec_es = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    X_es_tr_sp = vec_es.fit_transform([X_tr_texts[i] for i in tr_i_es])
    X_es_mon_sp = vec_es.transform([X_tr_texts[i] for i in mon_i_es])
    X_es_va_sp = vec_es.transform(X_va_texts)
    sel_es = SafeSelectKBest(score_func=chi2, k=2000)
    X_es_tr = sel_es.fit_transform(X_es_tr_sp, y_tr[tr_i_es]).toarray().astype(np.float64)
    X_es_mon = sel_es.transform(X_es_mon_sp).toarray().astype(np.float64)
    X_es_va = sel_es.transform(X_es_va_sp).toarray().astype(np.float64)

    y_va_bin = label_binarize(y_va, classes=list(range(NUM_CLASSES)))
    val_per_seed = []
    val_summary = []
    curves_for_plot = {}

    for base in BASE_CONFIGS:
        bid = base["base_id"]
        b_all = [r for r in all_cv_recs if r["base_id"] == bid]
        unreg_cv = next(r for r in b_all if r["regime_id"] == "none")
        best_no_es_cv = max(
            [r for r in b_all if (not r["use_es"]) and r["regime_id"] != "none"],
            key=lambda r: (r["cv_macro_f1_mean"], -r["cv_macro_f1_std"]),
        )
        best_es_cv = max(
            [r for r in b_all if r["use_es"]],
            key=lambda r: (r["cv_macro_f1_mean"], -r["cv_macro_f1_std"]),
        )
        cv_ep_budget = max(10, int(best_es_cv["cv_median_restored_epoch"]))

        variants = [
            ("unreg_baseline", unreg_cv, "full_150", MAX_EPOCHS, False),
            ("best_reg_no_es", best_no_es_cv, "full_150", MAX_EPOCHS, False),
            ("best_es_internal_mon", best_es_cv, "internal_mon", MAX_EPOCHS, True),
            ("best_es_cv_epoch_refit", best_es_cv, "cv_epoch_refit", cv_ep_budget, False),
        ]

        for vname, cv_ref, mode, ep_budget, use_es in variants:
            seed_recs = []
            for seed in SEEDS:
                ckpt = CKPT_DIR / f"s3_{bid}__{vname}_s{seed}.json"
                if ckpt.exists() and not args.force:
                    srec = json.loads(ckpt.read_text(encoding="utf-8"))
                else:
                    if mode == "internal_mon":
                        Xf, yf, Xm, ym, Xv = X_es_tr, y_tr[tr_i_es], X_es_mon, y_tr[mon_i_es], X_es_va
                        es_obj = EarlyStopping(patience=ES_PATIENCE, min_delta=ES_MIN_DELTA, mode="min")
                    else:
                        Xf, yf, Xm, ym, Xv = X_tr_full, y_tr, None, None, X_va_full
                        es_obj = None

                    model = ScratchDNN(Xf.shape[1], base["hidden_dims"], NUM_CLASSES, activation=base["activation"], init=base["init"], seed=seed)
                    opt = create_optimizer(base["opt_type"], **base["opt_kwargs"])
                    out = train_regularized_dnn(
                        model=model,
                        optimizer=opt,
                        X_train=Xf,
                        y_train=yf,
                        X_monitor=Xm,
                        y_monitor=ym,
                        X_val_eval=Xv,
                        y_val_eval=y_va,
                        batch_size=base["batch_size"],
                        epochs=ep_budget,
                        seed=seed,
                        l1_lambda=cv_ref["l1_lambda"],
                        l2_lambda=cv_ref["l2_lambda"],
                        dropout_rate=cv_ref["dropout_rate"],
                        early_stopping=es_obj,
                    )
                    # Evaluate restored final weights strictly with dropout disabled
                    tr_fin = model.evaluate(Xf, yf)
                    va_fin = model.evaluate(Xv, y_va)
                    probs = model.predict_proba(Xv)
                    preds = np.argmax(probs, axis=1)
                    auc = float(roc_auc_score(y_va_bin, probs, average="macro"))
                    val_acc = float(accuracy_score(y_va, preds))
                    val_mf1 = float(f1_score(y_va, preds, average="macro"))
                    srec = {
                        "base_id": bid,
                        "variant": vname,
                        "regime_id": cv_ref["regime_id"],
                        "seed": seed,
                        "parameter_count": model.count_parameters(),
                        "l1_lambda": cv_ref["l1_lambda"],
                        "l2_lambda": cv_ref["l2_lambda"],
                        "dropout_rate": cv_ref["dropout_rate"],
                        "epochs_budget": ep_budget,
                        "stopped_epoch": out["stopped_epoch"],
                        "restored_epoch": out["restored_epoch"],
                        "cumulative_updates": out["cumulative_updates"],
                        "train_time_sec": out["train_time_sec"],
                        "train_ce_loss": round(tr_fin["loss"], 4),
                        "val_ce_loss": round(va_fin["loss"], 4),
                        "reg_penalty": out["final_reg_penalty"],
                        "total_objective": round(tr_fin["loss"] + out["final_reg_penalty"], 4),
                        "train_acc": round(tr_fin["accuracy"], 4),
                        "train_macro_f1": round(tr_fin["macro_f1"], 4),
                        "val_acc": round(val_acc, 4),
                        "val_macro_f1": round(val_mf1, 4),
                        "val_roc_auc_ovr": round(auc, 4),
                        "acc_gen_gap": round(tr_fin["accuracy"] - val_acc, 4),
                        "f1_gen_gap": round(tr_fin["macro_f1"] - val_mf1, 4),
                        "weight_l2_norm": out["final_weight_l2_norm"],
                        "weight_sparsity": out["final_weight_sparsity"],
                        "diverged": out["diverged"],
                        "history": out["history"] if seed == 42 and vname in ("unreg_baseline", "best_reg_no_es") else [],
                    }
                    ckpt.write_text(json.dumps(srec, indent=2), encoding="utf-8")

                if seed == 42 and vname in ("unreg_baseline", "best_reg_no_es"):
                    curves_for_plot[f"{bid}__{vname}"] = srec["history"]
                seed_recs.append(srec)
                val_per_seed.append({k: v for k, v in srec.items() if k != "history"})

            val_summary.append({
                "base_id": bid,
                "variant": vname,
                "regime_id": cv_ref["regime_id"],
                "parameter_count": seed_recs[0]["parameter_count"],
                "l1_lambda": cv_ref["l1_lambda"],
                "l2_lambda": cv_ref["l2_lambda"],
                "dropout_rate": cv_ref["dropout_rate"],
                "cv_acc_mean": cv_ref["cv_acc_mean"],
                "cv_acc_std": cv_ref["cv_acc_std"],
                "cv_macro_f1_mean": cv_ref["cv_macro_f1_mean"],
                "cv_macro_f1_std": cv_ref["cv_macro_f1_std"],
                "val_acc_mean": round(float(np.mean([r["val_acc"] for r in seed_recs])), 4),
                "val_acc_std": round(float(np.std([r["val_acc"] for r in seed_recs])), 4),
                "val_macro_f1_mean": round(float(np.mean([r["val_macro_f1"] for r in seed_recs])), 4),
                "val_macro_f1_std": round(float(np.std([r["val_macro_f1"] for r in seed_recs])), 4),
                "val_roc_auc_mean": round(float(np.mean([r["val_roc_auc_ovr"] for r in seed_recs])), 4),
                "train_ce_loss_mean": round(float(np.mean([r["train_ce_loss"] for r in seed_recs])), 4),
                "val_ce_loss_mean": round(float(np.mean([r["val_ce_loss"] for r in seed_recs])), 4),
                "reg_penalty_mean": round(float(np.mean([r["reg_penalty"] for r in seed_recs])), 4),
                "total_objective_mean": round(float(np.mean([r["total_objective"] for r in seed_recs])), 4),
                "acc_gen_gap_mean": round(float(np.mean([r["acc_gen_gap"] for r in seed_recs])), 4),
                "f1_gen_gap_mean": round(float(np.mean([r["f1_gen_gap"] for r in seed_recs])), 4),
                "stopped_epoch_mean": round(float(np.mean([r["stopped_epoch"] for r in seed_recs])), 1),
                "restored_epoch_mean": round(float(np.mean([r["restored_epoch"] for r in seed_recs])), 1),
                "updates_mean": int(round(float(np.mean([r["cumulative_updates"] for r in seed_recs])))),
                "train_time_sec_median": round(float(np.median([r["train_time_sec"] for r in seed_recs])), 3),
                "weight_l2_norm_mean": round(float(np.mean([r["weight_l2_norm"] for r in seed_recs])), 3),
                "weight_sparsity_mean": round(float(np.mean([r["weight_sparsity"] for r in seed_recs])), 4),
                "n_diverged_runs": sum(1 for r in seed_recs if r["diverged"]),
            })
        print(f"[STAGE 3 VAL DONE] {bid}")

    val_per_seed_df = pd.DataFrame(val_per_seed)
    val_per_seed_df.to_csv(TAB_DIR / "p8_shortlist_per_seed.csv", index=False, encoding="utf-8")
    val_sum_df = pd.DataFrame(val_summary)
    val_sum_df.to_csv(TAB_DIR / "p8_shortlist_val_summary.csv", index=False, encoding="utf-8")

    summary = {
        "phase": "P8",
        "sealed_test_touched": False,
        "val_used_for_early_stopping": False,
        "all_grad_checks_passed": bool(gc["all_passed"]),
        "early_stopping_patience": ES_PATIENCE,
        "early_stopping_min_delta": ES_MIN_DELTA,
        "regularization_conventions": {
            "ce_loss": "batch-averaged mean categorical cross-entropy",
            "l2_penalty": "(l2_lambda / 2) * sum_l ||W_l||_F^2 (weights only)",
            "l1_penalty": "l1_lambda * sum_l ||W_l||_1 (weights only)",
            "dropout": "inverted dropout on hidden post-activations during training only",
        },
        "shortlist_summary": val_summary,
    }
    (TAB_DIR / "p8_regularization_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    make_plots(all_cv_df, val_sum_df, curves_for_plot)
    print("\n=== P8 SHORTLIST SUMMARY (5-Seed Matched Evaluation) ===")
    cols = ["base_id", "variant", "regime_id", "cv_macro_f1_mean", "val_macro_f1_mean", "val_ce_loss_mean", "acc_gen_gap_mean", "restored_epoch_mean", "weight_l2_norm_mean"]
    print(val_sum_df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
