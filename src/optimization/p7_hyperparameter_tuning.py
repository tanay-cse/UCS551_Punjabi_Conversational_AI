"""P7: Staged Activation, Initialization, and Hyperparameter Tuning (Pure NumPy ScratchDNN).

Strict integrity & zero-leakage guardrails:
- NEVER opens or references data/splits/test_SEALED.csv.
- Uses frozen pure NumPy ScratchDNN, optimizers, and trainer (no DL/sklearn NN libs).
- Fits char_wb (3,5) TF-IDF + Chi2(k=2000) strictly INSIDE each training fold of
  StratifiedGroupKFold(n_splits=5) grouped by group_id.
- Selects hyperparameters using 5-fold group-CV Macro-F1 ONLY. val.csv is NEVER touched
  during Stages 1-4; used exclusively in Stage 5 for shortlisted finalists.
- Early stopping, dropout, L1/L2 regularization, and LR scheduling remain DISABLED (P8).
- Checkpoints every completed config/seed under results/tables/p7_checkpoints/.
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
from src.models.scratch_dnn import ScratchDNN, VALID_ACTIVATIONS, VALID_INITS
from src.optimization.optimizers import create_optimizer
from src.optimization.trainer import train_scratch_dnn_with_optimizer
from src.preprocessing.p2_features import normalize_text

TRAIN_CSV = ROOT / "data/splits/train.csv"
VAL_CSV = ROOT / "data/splits/val.csv"
CKPT_DIR = ROOT / "results/tables/p7_checkpoints"
TAB_DIR = ROOT / "results/tables"
FIG_DIR = ROOT / "results/figures"

NUM_CLASSES = 5
SEEDS = [42, 43, 44, 45, 46]
EPOCHS_BASE = 150
EPOCHS_STAGE4 = 200
EPOCH_CHECKPOINTS = [50, 100, 150, 200]


def count_arch_params(input_dim: int, hidden_dims: list[int], output_dim: int) -> int:
    dims = [input_dim] + list(hidden_dims) + [output_dim]
    return int(sum(dims[i] * dims[i + 1] + dims[i + 1] for i in range(len(dims) - 1)))


def run_cv_config(
    ckpt_name: str,
    fold_cache: list,
    hidden_dims: list[int],
    activation: str,
    init: str,
    opt_type: str,
    opt_kwargs: dict,
    batch_size: int,
    epochs: int,
    force: bool,
    record_epoch_ckpts: list[int] | None = None,
) -> dict:
    ckpt_path = CKPT_DIR / f"{ckpt_name}.json"
    if ckpt_path.exists() and not force:
        return json.loads(ckpt_path.read_text(encoding="utf-8"))

    fold_rows = []
    for f_idx, X_f_tr, y_f_tr, X_f_va, y_f_va in fold_cache:
        model = ScratchDNN(X_f_tr.shape[1], hidden_dims, NUM_CLASSES, activation=activation, init=init, seed=42)
        opt = create_optimizer(opt_type, **opt_kwargs)
        out = train_scratch_dnn_with_optimizer(
            model=model,
            optimizer=opt,
            X_train=X_f_tr,
            y_train=y_f_tr,
            X_val=X_f_va,
            y_val=y_f_va,
            batch_size=batch_size,
            epochs=epochs,
            seed=42,
        )
        hist = out["history"]
        last = hist[-1] if hist else {"train_loss": None, "val_loss": None, "val_acc": 0.0, "val_macro_f1": 0.0, "train_acc": 0.0}
        ep_snaps = {}
        if record_epoch_ckpts:
            by_ep = {int(r["epoch"]): r for r in hist}
            for ec in record_epoch_ckpts:
                r = by_ep.get(ec, last)
                ep_snaps[str(ec)] = {
                    "val_acc": r["val_acc"],
                    "val_macro_f1": r["val_macro_f1"],
                    "val_loss": r["val_loss"],
                    "train_loss": r["train_loss"],
                }
        fold_rows.append({
            "fold": f_idx,
            "diverged": out["diverged"],
            "n_loss_spikes": out["n_loss_spikes"],
            "train_time_sec": out["train_time_sec"],
            "train_loss": last["train_loss"],
            "train_acc": last["train_acc"],
            "val_loss": last["val_loss"],
            "val_acc": last["val_acc"],
            "val_macro_f1": last["val_macro_f1"],
            "epoch_snaps": ep_snaps,
        })

    def safe_mean(vals):
        v = [x for x in vals if x is not None and np.isfinite(x)]
        return round(float(np.mean(v)), 4) if v else None

    def safe_std(vals):
        v = [x for x in vals if x is not None and np.isfinite(x)]
        return round(float(np.std(v)), 4) if v else None

    rec = {
        "config_id": ckpt_name,
        "hidden_dims": list(hidden_dims),
        "n_hidden_layers": len(hidden_dims),
        "parameter_count": count_arch_params(fold_cache[0][1].shape[1], hidden_dims, NUM_CLASSES),
        "activation": activation,
        "init": init,
        "opt_type": opt_type,
        "opt_kwargs": opt_kwargs,
        "batch_size": int(batch_size),
        "epochs": int(epochs),
        "cv_acc_mean": safe_mean([r["val_acc"] for r in fold_rows]),
        "cv_acc_std": safe_std([r["val_acc"] for r in fold_rows]),
        "cv_macro_f1_mean": safe_mean([r["val_macro_f1"] for r in fold_rows]),
        "cv_macro_f1_std": safe_std([r["val_macro_f1"] for r in fold_rows]),
        "cv_train_loss_mean": safe_mean([r["train_loss"] for r in fold_rows]),
        "cv_val_loss_mean": safe_mean([r["val_loss"] for r in fold_rows]),
        "cv_train_acc_mean": safe_mean([r["train_acc"] for r in fold_rows]),
        "mean_fold_time_sec": round(float(np.mean([r["train_time_sec"] for r in fold_rows])), 3),
        "mean_loss_spikes": round(float(np.mean([r["n_loss_spikes"] for r in fold_rows])), 2),
        "n_diverged_folds": sum(1 for r in fold_rows if r["diverged"]),
        "fold_rows": fold_rows,
    }
    ckpt_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return rec


def make_plots(
    s1_df: pd.DataFrame,
    s2_df: pd.DataFrame,
    s3_df: pd.DataFrame,
    s4_df: pd.DataFrame,
    fin_df: pd.DataFrame,
) -> None:
    sns.set_theme(style="whitegrid")

    # 1. Activation x Initialization Heatmap
    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    piv = s1_df.pivot(index="activation", columns="init", values="cv_macro_f1_mean")
    piv = piv.reindex(index=list(VALID_ACTIVATIONS), columns=list(VALID_INITS))
    sns.heatmap(
        piv,
        annot=True,
        fmt=".3f",
        cmap="YlGnBu",
        vmin=0.05,
        vmax=0.86,
        linewidths=0.8,
        ax=ax,
        cbar_kws={"label": "5-Fold Group CV Macro-F1"},
    )
    ax.set_title("P7 Stage 1: Activation x Initialization\n[2000-64-32-5, MBGD lr=0.1, bs=32, 150 ep]", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Weight Initialization")
    ax.set_ylabel("Hidden Activation")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "p7_activation_init_heatmap.png", dpi=150)
    plt.close(fig)

    # 2. Learning-rate & Optimizer Comparison
    fig, ax = plt.subplots(figsize=(11.5, 5.6))
    s2_plot = s2_df.sort_values("cv_macro_f1_mean", ascending=True).copy()
    palette_map = {
        "minibatch_gd": "#ff7f0e",
        "adam": "#1f77b4",
        "rmsprop": "#17becf",
        "momentum": "#2ca02c",
    }
    colors = [palette_map[t] for t in s2_plot["opt_type"]]
    y_pos = np.arange(len(s2_plot))
    bars = ax.barh(
        y_pos,
        s2_plot["cv_macro_f1_mean"],
        xerr=s2_plot["cv_macro_f1_std"],
        capsize=3,
        color=colors,
        alpha=0.88,
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(s2_plot["label"], fontsize=8.8)
    ax.set_xlim(0.0, 0.96)
    ax.set_xlabel("5-Fold Group CV Macro-F1 (mean ± SD)")
    ax.set_title("P7 Stage 2: Bounded Optimizer, Learning Rate & Momentum Comparison (CV Only)", fontsize=12.0, fontweight="bold")
    for rect in bars:
        w = rect.get_width()
        ax.text(w + 0.012, rect.get_y() + rect.get_height() / 2, f"{w:.3f}", va="center", fontsize=8.0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in palette_map.values()]
    ax.legend(handles, ["MBGD", "Adam", "RMSProp", "Momentum"], title="Optimizer", loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "p7_lr_optimizer_comparison.png", dpi=150)
    plt.close(fig)

    # 3. Architecture Depth/Width + Batch Size & Epoch Scaling
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.4))
    x_a = np.arange(len(s3_df))
    b_a = axes[0].bar(
        x_a,
        s3_df["cv_macro_f1_mean"],
        yerr=s3_df["cv_macro_f1_std"],
        capsize=3,
        color="#4C72B0",
        alpha=0.88,
    )
    axes[0].set_xticks(x_a)
    arch_labels = [f"{r['arch_label']}\n({int(r['parameter_count'])//1000}k)" for _, r in s3_df.iterrows()]
    axes[0].set_xticklabels(arch_labels, rotation=24, ha="right", fontsize=8.4)
    axes[0].set_ylim(0.0, 0.95)
    axes[0].set_ylabel("5-Fold Group CV Macro-F1")
    axes[0].set_title("Stage 3: Hidden Architecture Depth/Width vs. CV Macro-F1", fontsize=11.0, fontweight="bold")
    for rect in b_a:
        h = rect.get_height()
        axes[0].text(rect.get_x() + rect.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=7.6)

    for bs, grp in s4_df.groupby("batch_size"):
        grp = grp.sort_values("epoch_ckpt")
        axes[1].plot(grp["epoch_ckpt"], grp["cv_macro_f1_mean"], marker="o", linewidth=2.0, label=f"batch_size={bs}")
    axes[1].set_xticks(EPOCH_CHECKPOINTS)
    axes[1].set_ylim(0.55, 0.92)
    axes[1].set_xlabel("Epoch Budget")
    axes[1].set_ylabel("5-Fold Group CV Macro-F1")
    axes[1].set_title("Stage 4: Batch Size & Epoch-Budget Scaling (CV Only)", fontsize=11.0, fontweight="bold")
    axes[1].legend(frameon=True, fontsize=9.0)

    fig.suptitle("P7: Architecture Capacity, Batch Size & Epoch-Budget Analysis", fontsize=13.0, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "p7_architecture_batch_epoch.png", dpi=150)
    plt.close(fig)

    # 4. Finalists Comparison (CV vs Final Ep-150 Val vs Exploratory Best Val)
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.4))
    x_f = np.arange(len(fin_df))
    w = 0.25
    labels_f = [f"{r['finalist_id']}\n({int(r['parameter_count'])//1000}k)" for _, r in fin_df.iterrows()]
    g1 = axes[0].bar(x_f - w, fin_df["cv_macro_f1_mean"], w, yerr=fin_df["cv_macro_f1_std"], capsize=3, label="5-Fold Group CV F1", color="#4C72B0")
    g2 = axes[0].bar(x_f, fin_df["val_macro_f1_mean"], w, yerr=fin_df["val_macro_f1_std"], capsize=3, label="Final Ep-150 Val F1", color="#55A868")
    g3 = axes[0].bar(x_f + w, fin_df["exploratory_best_val_f1_mean"], w, yerr=fin_df["exploratory_best_val_f1_std"], capsize=3, label="Best Epoch Val F1 (Expl.)", color="#DD8452")
    axes[0].set_xticks(x_f)
    axes[0].set_xticklabels(labels_f, fontsize=8.8)
    axes[0].set_ylim(0.0, 0.98)
    axes[0].set_ylabel("Macro-F1 Score")
    axes[0].set_title("Shortlisted Finalists: CV vs. Validation (Seeds 42-46)", fontsize=11.0, fontweight="bold")
    axes[0].legend(fontsize=8.2, loc="lower right", frameon=True)
    for grp in (g1, g2, g3):
        for rect in grp:
            h = rect.get_height()
            axes[0].text(rect.get_x() + rect.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.0)

    # Right: Accuracy-efficiency tradeoff (params vs Val Macro-F1)
    for _, r in fin_df.iterrows():
        axes[1].scatter(
            r["parameter_count"] / 1000.0,
            r["val_macro_f1_mean"],
            s=190,
            edgecolor="black",
            linewidth=0.8,
            label=f"{r['finalist_id']} (Gap={r['acc_gen_gap_mean']:.2f})",
            zorder=3,
        )
    axes[1].set_xlabel("Trainable Parameters (thousands)")
    axes[1].set_ylabel("Final Epoch-150 Val Macro-F1 (5-Seed Mean)")
    axes[1].set_ylim(0.55, 0.90)
    axes[1].set_title("Accuracy-Efficiency Tradeoff & Generalization Gap", fontsize=11.0, fontweight="bold")
    axes[1].legend(fontsize=8.3, loc="lower right", frameon=True)

    fig.suptitle("P7 Stage 5: Shortlisted Finalist Evaluation on Frozen 100%-Human Val Set", fontsize=13.0, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "p7_finalists_comparison.png", dpi=150)
    plt.close(fig)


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

    y_tr = train_df["intent"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    y_va = val_df["intent"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    groups_tr = train_df["group_id"].values
    X_tr_texts = train_df["norm_text"].tolist()
    X_va_texts = val_df["norm_text"].tolist()

    # Cache 5-fold group CV features (strictly fit inside each training fold!)
    cv = StratifiedGroupKFold(n_splits=5)
    fold_cache = []
    for f_idx, (tr_i, va_i) in enumerate(cv.split(X_tr_texts, y_tr, groups_tr)):
        assert len(set(groups_tr[tr_i]) & set(groups_tr[va_i])) == 0
        X_f_tr, X_f_va = extract_char_chi2_features(
            [X_tr_texts[i] for i in tr_i],
            y_tr[tr_i],
            [X_tr_texts[i] for i in va_i],
            k=2000,
        )
        fold_cache.append((f_idx, X_f_tr, y_tr[tr_i], X_f_va, y_tr[va_i]))

    # ------------------------------------------------------------------
    # STAGE 1: Activation x Initialization (12 configs, CV ONLY)
    # ------------------------------------------------------------------
    s1_recs = []
    for act in VALID_ACTIVATIONS:
        for init in VALID_INITS:
            r = run_cv_config(
                f"s1_{act}_{init}",
                fold_cache,
                hidden_dims=[64, 32],
                activation=act,
                init=init,
                opt_type="minibatch_gd",
                opt_kwargs={"lr": 0.1},
                batch_size=32,
                epochs=EPOCHS_BASE,
                force=args.force,
            )
            s1_recs.append(r)

    s1_df = pd.DataFrame([{k: v for k, v in r.items() if k != "fold_rows"} for r in s1_recs])
    s1_df.to_csv(TAB_DIR / "p7_stage1_activation_init.csv", index=False, encoding="utf-8")
    best_s1 = max(s1_recs, key=lambda r: (r["cv_macro_f1_mean"] or 0.0, -(r["cv_macro_f1_std"] or 9.0)))
    best_act, best_init = best_s1["activation"], best_s1["init"]
    print(f"[STAGE 1 BEST] {best_act} + {best_init} | CV_F1={best_s1['cv_macro_f1_mean']:.4f}±{best_s1['cv_macro_f1_std']:.4f}")

    # ------------------------------------------------------------------
    # STAGE 2: Optimizer, Learning Rate & Momentum Coeff (15 configs, CV ONLY)
    # ------------------------------------------------------------------
    s2_grid = [
        ("mbgd_lr0.1", "MBGD lr=0.1", "minibatch_gd", {"lr": 0.1}),
        ("mbgd_lr0.05", "MBGD lr=0.05", "minibatch_gd", {"lr": 0.05}),
        ("mbgd_lr0.01", "MBGD lr=0.01", "minibatch_gd", {"lr": 0.01}),
        ("mbgd_lr0.001", "MBGD lr=0.001", "minibatch_gd", {"lr": 0.001}),
        ("adam_lr0.01", "Adam lr=0.01", "adam", {"lr": 0.01, "beta1": 0.9, "beta2": 0.999, "eps": 1e-8}),
        ("adam_lr0.003", "Adam lr=0.003", "adam", {"lr": 0.003, "beta1": 0.9, "beta2": 0.999, "eps": 1e-8}),
        ("adam_lr0.001", "Adam lr=0.001", "adam", {"lr": 0.001, "beta1": 0.9, "beta2": 0.999, "eps": 1e-8}),
        ("adam_lr0.0001", "Adam lr=0.0001", "adam", {"lr": 0.0001, "beta1": 0.9, "beta2": 0.999, "eps": 1e-8}),
        ("rmsprop_lr0.01", "RMSProp lr=0.01", "rmsprop", {"lr": 0.01, "rho": 0.9, "eps": 1e-8}),
        ("rmsprop_lr0.001", "RMSProp lr=0.001", "rmsprop", {"lr": 0.001, "rho": 0.9, "eps": 1e-8}),
        ("rmsprop_lr0.0001", "RMSProp lr=0.0001", "rmsprop", {"lr": 0.0001, "rho": 0.9, "eps": 1e-8}),
        ("mom_lr0.05_b0.8", "Momentum lr=0.05, b=0.8", "momentum", {"lr": 0.05, "beta": 0.8}),
        ("mom_lr0.05_b0.9", "Momentum lr=0.05, b=0.9", "momentum", {"lr": 0.05, "beta": 0.9}),
        ("mom_lr0.05_b0.99", "Momentum lr=0.05, b=0.99", "momentum", {"lr": 0.05, "beta": 0.99}),
        ("mom_lr0.01_b0.9", "Momentum lr=0.01, b=0.9", "momentum", {"lr": 0.01, "beta": 0.9}),
    ]
    s2_recs = []
    for cid, label, otype, okw in s2_grid:
        r = run_cv_config(
            f"s2_{cid}",
            fold_cache,
            hidden_dims=[64, 32],
            activation=best_act,
            init=best_init,
            opt_type=otype,
            opt_kwargs=okw,
            batch_size=32,
            epochs=EPOCHS_BASE,
            force=args.force,
        )
        r["label"] = label
        s2_recs.append(r)

    s2_df = pd.DataFrame([{k: v for k, v in r.items() if k != "fold_rows"} for r in s2_recs])
    s2_df.to_csv(TAB_DIR / "p7_stage2_optimizer_lr.csv", index=False, encoding="utf-8")
    best_s2 = max(s2_recs, key=lambda r: (r["cv_macro_f1_mean"] or 0.0, -(r["cv_macro_f1_std"] or 9.0)))
    best_opt_type, best_opt_kwargs = best_s2["opt_type"], best_s2["opt_kwargs"]
    best_mbgd = max([r for r in s2_recs if r["opt_type"] == "minibatch_gd"], key=lambda r: r["cv_macro_f1_mean"] or 0.0)
    best_adam = max([r for r in s2_recs if r["opt_type"] == "adam"], key=lambda r: r["cv_macro_f1_mean"] or 0.0)
    print(f"[STAGE 2 BEST] {best_s2['label']} | CV_F1={best_s2['cv_macro_f1_mean']:.4f}±{best_s2['cv_macro_f1_std']:.4f}")

    # ------------------------------------------------------------------
    # STAGE 3: Architecture Depth & Width (9 configs, CV ONLY)
    # ------------------------------------------------------------------
    s3_archs = [
        [16], [32], [64], [128],
        [32, 16], [64, 32], [128, 64],
        [64, 32, 16], [64, 32, 16, 16],
    ]
    s3_recs = []
    for hdims in s3_archs:
        lbl = "-".join(str(x) for x in hdims)
        r = run_cv_config(
            f"s3_arch_{lbl}",
            fold_cache,
            hidden_dims=hdims,
            activation=best_act,
            init=best_init,
            opt_type=best_opt_type,
            opt_kwargs=best_opt_kwargs,
            batch_size=32,
            epochs=EPOCHS_BASE,
            force=args.force,
        )
        r["arch_label"] = f"[{lbl}]"
        s3_recs.append(r)

    s3_df = pd.DataFrame([{k: v for k, v in r.items() if k != "fold_rows"} for r in s3_recs])
    s3_df.to_csv(TAB_DIR / "p7_stage3_architecture.csv", index=False, encoding="utf-8")
    best_s3 = max(s3_recs, key=lambda r: (r["cv_macro_f1_mean"] or 0.0, -(r["cv_macro_f1_std"] or 9.0)))
    best_arch = best_s3["hidden_dims"]

    # Pick distinct compact/trade-off architecture
    compact_pool = [r for r in s3_recs if r["parameter_count"] <= 65000 and r["hidden_dims"] != best_arch]
    if not compact_pool:
        compact_pool = [r for r in s3_recs if r["hidden_dims"] != best_arch]
    alt_arch_rec = max(compact_pool, key=lambda r: (r["cv_macro_f1_mean"] or 0.0, -r["parameter_count"]))
    alt_arch = alt_arch_rec["hidden_dims"]
    print(f"[STAGE 3 BEST] {best_arch} ({best_s3['parameter_count']} params) | CV_F1={best_s3['cv_macro_f1_mean']:.4f} | Trade-off={alt_arch} ({alt_arch_rec['parameter_count']} params, F1={alt_arch_rec['cv_macro_f1_mean']:.4f})")

    # ------------------------------------------------------------------
    # STAGE 4: Batch Size & Epoch Budget (4 configs x 200 ep, CV ONLY)
    # ------------------------------------------------------------------
    s4_rows = []
    s4_ep150 = []
    for bs in [16, 32, 64, 128]:
        r = run_cv_config(
            f"s4_bs_{bs}",
            fold_cache,
            hidden_dims=best_arch,
            activation=best_act,
            init=best_init,
            opt_type=best_opt_type,
            opt_kwargs=best_opt_kwargs,
            batch_size=bs,
            epochs=EPOCHS_STAGE4,
            force=args.force,
            record_epoch_ckpts=EPOCH_CHECKPOINTS,
        )
        for ec in EPOCH_CHECKPOINTS:
            f1s = [fr["epoch_snaps"][str(ec)]["val_macro_f1"] for fr in r["fold_rows"]]
            accs = [fr["epoch_snaps"][str(ec)]["val_acc"] for fr in r["fold_rows"]]
            vls = [fr["epoch_snaps"][str(ec)]["val_loss"] for fr in r["fold_rows"] if fr["epoch_snaps"][str(ec)]["val_loss"] is not None]
            tls = [fr["epoch_snaps"][str(ec)]["train_loss"] for fr in r["fold_rows"] if fr["epoch_snaps"][str(ec)]["train_loss"] is not None]
            row_ec = {
                "batch_size": bs,
                "epoch_ckpt": ec,
                "cv_acc_mean": round(float(np.mean(accs)), 4),
                "cv_acc_std": round(float(np.std(accs)), 4),
                "cv_macro_f1_mean": round(float(np.mean(f1s)), 4),
                "cv_macro_f1_std": round(float(np.std(f1s)), 4),
                "cv_train_loss_mean": round(float(np.mean(tls)), 4) if tls else None,
                "cv_val_loss_mean": round(float(np.mean(vls)), 4) if vls else None,
                "mean_fold_time_sec": r["mean_fold_time_sec"],
            }
            s4_rows.append(row_ec)
            if ec == 150:
                s4_ep150.append(row_ec)

    s4_df = pd.DataFrame(s4_rows)
    s4_df.to_csv(TAB_DIR / "p7_stage4_batch_epoch.csv", index=False, encoding="utf-8")
    best_s4_150 = max(s4_ep150, key=lambda r: (r["cv_macro_f1_mean"], -r["cv_macro_f1_std"]))
    best_bs = int(best_s4_150["batch_size"])
    print(f"[STAGE 4 BEST @150ep] batch_size={best_bs} | CV_F1={best_s4_150['cv_macro_f1_mean']:.4f}±{best_s4_150['cv_macro_f1_std']:.4f}")

    # ------------------------------------------------------------------
    # STAGE 5: Shortlisted Finalists on Frozen val.csv (4 x 5 seeds)
    # ------------------------------------------------------------------
    alt_opt_rec = best_adam if best_opt_type != "adam" else best_mbgd
    finalists = [
        {
            "finalist_id": "p7_best_cv",
            "hidden_dims": best_arch,
            "activation": best_act,
            "init": best_init,
            "opt_type": best_opt_type,
            "opt_kwargs": best_opt_kwargs,
            "batch_size": best_bs,
        },
        {
            "finalist_id": "p7_compact_tradeoff",
            "hidden_dims": alt_arch,
            "activation": best_act,
            "init": best_init,
            "opt_type": best_opt_type,
            "opt_kwargs": best_opt_kwargs,
            "batch_size": best_bs,
        },
        {
            "finalist_id": "p7_alt_optimizer",
            "hidden_dims": best_arch,
            "activation": best_act,
            "init": best_init,
            "opt_type": alt_opt_rec["opt_type"],
            "opt_kwargs": alt_opt_rec["opt_kwargs"],
            "batch_size": best_bs,
        },
        {
            "finalist_id": "p6_ref_adam",
            "hidden_dims": [64, 32],
            "activation": "relu",
            "init": "he",
            "opt_type": "adam",
            "opt_kwargs": {"lr": 0.001, "beta1": 0.9, "beta2": 0.999, "eps": 1e-8},
            "batch_size": 32,
        },
    ]

    # Fit train-only features once for Stage 5 held-out val evaluation
    X_tr, X_va = extract_char_chi2_features(X_tr_texts, y_tr, X_va_texts, k=2000)
    y_va_bin = label_binarize(y_va, classes=list(range(NUM_CLASSES)))

    fin_per_seed = []
    fin_summary = []

    for fcfg in finalists:
        fid = fcfg["finalist_id"]
        cv_rec = run_cv_config(
            f"s5_cv_{fid}",
            fold_cache,
            hidden_dims=fcfg["hidden_dims"],
            activation=fcfg["activation"],
            init=fcfg["init"],
            opt_type=fcfg["opt_type"],
            opt_kwargs=fcfg["opt_kwargs"],
            batch_size=fcfg["batch_size"],
            epochs=EPOCHS_BASE,
            force=args.force,
        )

        seed_recs = []
        for seed in SEEDS:
            ckpt = CKPT_DIR / f"s5_val_{fid}_s{seed}.json"
            if ckpt.exists() and not args.force:
                srec = json.loads(ckpt.read_text(encoding="utf-8"))
            else:
                model = ScratchDNN(X_tr.shape[1], fcfg["hidden_dims"], NUM_CLASSES, activation=fcfg["activation"], init=fcfg["init"], seed=seed)
                opt = create_optimizer(fcfg["opt_type"], **fcfg["opt_kwargs"])
                out = train_scratch_dnn_with_optimizer(
                    model=model,
                    optimizer=opt,
                    X_train=X_tr,
                    y_train=y_tr,
                    X_val=X_va,
                    y_val=y_va,
                    batch_size=fcfg["batch_size"],
                    epochs=EPOCHS_BASE,
                    seed=seed,
                )
                hist = out["history"]
                last = hist[-1]
                best_ep = max(hist, key=lambda r: r["val_macro_f1"])
                probs = model.predict_proba(X_va)
                preds = np.argmax(probs, axis=1)
                auc = float(roc_auc_score(y_va_bin, probs, average="macro"))
                srec = {
                    "finalist_id": fid,
                    "seed": seed,
                    "parameter_count": model.count_parameters(),
                    "train_time_sec": out["train_time_sec"],
                    "diverged": out["diverged"],
                    "n_loss_spikes": out["n_loss_spikes"],
                    "final_train_loss": last["train_loss"],
                    "final_train_acc": last["train_acc"],
                    "final_val_loss": last["val_loss"],
                    "val_accuracy": round(float(accuracy_score(y_va, preds)), 4),
                    "val_macro_f1": round(float(f1_score(y_va, preds, average="macro")), 4),
                    "val_roc_auc_ovr": round(auc, 4),
                    "exploratory_best_val_f1": best_ep["val_macro_f1"],
                    "exploratory_best_val_epoch": best_ep["epoch"],
                    "acc_gen_gap": round(float(last["train_acc"] - accuracy_score(y_va, preds)), 4),
                    "loss_gen_gap": round(float(last["val_loss"] - last["train_loss"]), 4) if last["val_loss"] is not None else None,
                }
                ckpt.write_text(json.dumps(srec, indent=2), encoding="utf-8")
            seed_recs.append(srec)
            fin_per_seed.append(srec)

        fin_summary.append({
            "finalist_id": fid,
            "hidden_dims": str(fcfg["hidden_dims"]),
            "activation": fcfg["activation"],
            "init": fcfg["init"],
            "opt_type": fcfg["opt_type"],
            "opt_kwargs": json.dumps(fcfg["opt_kwargs"]),
            "batch_size": fcfg["batch_size"],
            "parameter_count": cv_rec["parameter_count"],
            "cv_acc_mean": cv_rec["cv_acc_mean"],
            "cv_acc_std": cv_rec["cv_acc_std"],
            "cv_macro_f1_mean": cv_rec["cv_macro_f1_mean"],
            "cv_macro_f1_std": cv_rec["cv_macro_f1_std"],
            "val_acc_mean": round(float(np.mean([r["val_accuracy"] for r in seed_recs])), 4),
            "val_acc_std": round(float(np.std([r["val_accuracy"] for r in seed_recs])), 4),
            "val_macro_f1_mean": round(float(np.mean([r["val_macro_f1"] for r in seed_recs])), 4),
            "val_macro_f1_std": round(float(np.std([r["val_macro_f1"] for r in seed_recs])), 4),
            "val_roc_auc_mean": round(float(np.mean([r["val_roc_auc_ovr"] for r in seed_recs])), 4),
            "val_roc_auc_std": round(float(np.std([r["val_roc_auc_ovr"] for r in seed_recs])), 4),
            "exploratory_best_val_f1_mean": round(float(np.mean([r["exploratory_best_val_f1"] for r in seed_recs])), 4),
            "exploratory_best_val_f1_std": round(float(np.std([r["exploratory_best_val_f1"] for r in seed_recs])), 4),
            "final_train_loss_mean": round(float(np.mean([r["final_train_loss"] for r in seed_recs])), 4),
            "final_val_loss_mean": round(float(np.mean([r["final_val_loss"] for r in seed_recs])), 4),
            "acc_gen_gap_mean": round(float(np.mean([r["acc_gen_gap"] for r in seed_recs])), 4),
            "loss_gen_gap_mean": round(float(np.mean([r["loss_gen_gap"] for r in seed_recs])), 4),
            "train_time_sec_median": round(float(np.median([r["train_time_sec"] for r in seed_recs])), 3),
            "train_time_sec_mean": round(float(np.mean([r["train_time_sec"] for r in seed_recs])), 3),
            "mean_loss_spikes": round(float(np.mean([r["n_loss_spikes"] for r in seed_recs])), 2),
            "n_diverged_runs": sum(1 for r in seed_recs if r["diverged"]),
        })

    fin_per_seed_df = pd.DataFrame(fin_per_seed)
    fin_per_seed_df.to_csv(TAB_DIR / "p7_finalists_per_seed.csv", index=False, encoding="utf-8")
    fin_df = pd.DataFrame(fin_summary)
    fin_df.to_csv(TAB_DIR / "p7_finalists_summary.csv", index=False, encoding="utf-8")

    summary = {
        "phase": "P7",
        "sealed_test_touched": False,
        "val_touched_during_cv_selection": False,
        "regularization_disabled": True,
        "early_stopping_disabled": True,
        "lr_scheduling_disabled": True,
        "primary_selection_metric": "5-fold StratifiedGroupKFold CV Macro-F1 (mean)",
        "seeds_finalists": SEEDS,
        "selected_decisions": {
            "best_activation": best_act,
            "best_init": best_init,
            "best_opt_type": best_opt_type,
            "best_opt_kwargs": best_opt_kwargs,
            "best_arch": best_arch,
            "compact_tradeoff_arch": alt_arch,
            "best_batch_size_at_150ep": best_bs,
        },
        "finalists": fin_summary,
    }
    (TAB_DIR / "p7_tuning_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    make_plots(s1_df, s2_df, s3_df, s4_df, fin_df)
    print("\n=== P7 FINALISTS SUMMARY (5-Seed Matched Evaluation) ===")
    cols = ["finalist_id", "hidden_dims", "parameter_count", "cv_macro_f1_mean", "val_macro_f1_mean", "val_macro_f1_std", "val_roc_auc_mean", "exploratory_best_val_f1_mean", "acc_gen_gap_mean"]
    print(fin_df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
