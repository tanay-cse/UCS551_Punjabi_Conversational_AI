"""P6: Controlled comparison of six pure NumPy optimization algorithms (+ P5 MBGD ref).

Strict integrity guardrails:
- NEVER opens or references data/splits/test_SEALED.csv.
- Keeps frozen ScratchDNN (src/models/scratch_dnn.py) untouched.
- Fixed architecture [2000 -> 64 -> 32 -> 5], ReLU, He init, char_wb (3,5) TF-IDF + Chi2(k=2000).
- Matched initial weights and deterministic sample shuffle order across all optimizers per seed.
- Fixed 150-epoch budget; zero early stopping, dropout, L1/L2, or LR scheduling.
- Checkpoints every completed (optimizer, seed) and (optimizer, fold) run.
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
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.p5_verify_and_baseline import CLASS_TO_IDX, extract_char_chi2_features
from src.models.scratch_dnn import ScratchDNN
from src.optimization.optimizers import create_optimizer
from src.optimization.trainer import train_scratch_dnn_with_optimizer
from src.preprocessing.p2_features import normalize_text

TRAIN_CSV = ROOT / "data/splits/train.csv"
VAL_CSV = ROOT / "data/splits/val.csv"
P5_RESULTS = ROOT / "results/tables/p5_dnn_baseline_results.json"
CKPT_DIR = ROOT / "results/tables/p6_checkpoints"
TAB_DIR = ROOT / "results/tables"
FIG_DIR = ROOT / "results/figures"

SEEDS = [42, 43, 44, 45, 46]
EPOCHS = 150
HIDDEN_DIMS = [64, 32]
NUM_CLASSES = 5

OPTIMIZER_CONFIGS = [
    {
        "opt_id": "batch_gd",
        "label": "Batch GD (lr=0.5)",
        "opt_type": "batch_gd",
        "opt_kwargs": {"lr": 0.5},
        "batch_size": None,  # full dataset N
        "batch_label": "Full (N)",
    },
    {
        "opt_id": "sgd",
        "label": "SGD (lr=0.01)",
        "opt_type": "sgd",
        "opt_kwargs": {"lr": 0.01},
        "batch_size": 1,
        "batch_label": "1",
    },
    {
        "opt_id": "mbgd_p5_ref",
        "label": "Mini-Batch GD (lr=0.5, P5 Ref)",
        "opt_type": "minibatch_gd",
        "opt_kwargs": {"lr": 0.5},
        "batch_size": 32,
        "batch_label": "32",
    },
    {
        "opt_id": "mbgd_stable",
        "label": "Mini-Batch GD (lr=0.1)",
        "opt_type": "minibatch_gd",
        "opt_kwargs": {"lr": 0.1},
        "batch_size": 32,
        "batch_label": "32",
    },
    {
        "opt_id": "momentum",
        "label": "Momentum (lr=0.05, b=0.9)",
        "opt_type": "momentum",
        "opt_kwargs": {"lr": 0.05, "beta": 0.9},
        "batch_size": 32,
        "batch_label": "32",
    },
    {
        "opt_id": "rmsprop",
        "label": "RMSProp (lr=0.001, rho=0.9)",
        "opt_type": "rmsprop",
        "opt_kwargs": {"lr": 0.001, "rho": 0.9, "eps": 1e-8},
        "batch_size": 32,
        "batch_label": "32",
    },
    {
        "opt_id": "adam",
        "label": "Adam (lr=0.001, b1=0.9, b2=0.999)",
        "opt_type": "adam",
        "opt_kwargs": {"lr": 0.001, "beta1": 0.9, "beta2": 0.999, "eps": 1e-8},
        "batch_size": 32,
        "batch_label": "32",
    },
]

PALETTE = {
    "batch_gd": "#7f7f7f",
    "sgd": "#9467bd",
    "mbgd_p5_ref": "#d62728",
    "mbgd_stable": "#ff7f0e",
    "momentum": "#2ca02c",
    "rmsprop": "#17becf",
    "adam": "#1f77b4",
}


def mean_std_curve(histories: list[list[dict]], key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    epochs = np.arange(1, EPOCHS + 1)
    mat = np.full((len(histories), EPOCHS), np.nan, dtype=np.float64)
    for r_i, h in enumerate(histories):
        for rec in h:
            ep = int(rec["epoch"])
            val = rec.get(key)
            if val is not None and np.isfinite(val):
                mat[r_i, ep - 1] = float(val)
    return epochs, np.nanmean(mat, axis=0), np.nanstd(mat, axis=0)


def make_plots(val_runs_by_opt: dict[str, list[dict]], summary_df: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid")

    # 1. Convergence plot (Train Loss + Val Loss, 5-seed mean ± SD)
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.4), sharex=True)
    for cfg in OPTIMIZER_CONFIGS:
        oid = cfg["opt_id"]
        hists = [r["history"] for r in val_runs_by_opt[oid]]
        color = PALETTE[oid]
        ls = "--" if oid == "mbgd_p5_ref" else "-"
        lw = 1.6 if oid == "mbgd_p5_ref" else 2.0

        ep, tr_m, tr_s = mean_std_curve(hists, "train_loss")
        axes[0].plot(ep, tr_m, label=cfg["label"], color=color, linestyle=ls, linewidth=lw)
        axes[0].fill_between(ep, np.maximum(0.0, tr_m - tr_s), tr_m + tr_s, color=color, alpha=0.10)

        ep, va_m, va_s = mean_std_curve(hists, "val_loss")
        axes[1].plot(ep, va_m, label=cfg["label"], color=color, linestyle=ls, linewidth=lw)
        axes[1].fill_between(ep, np.maximum(0.0, va_m - va_s), va_m + va_s, color=color, alpha=0.10)

    axes[0].set_title("Training Loss (5-Seed Mean ± SD)", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Categorical Cross-Entropy")
    axes[0].set_ylim(0.0, 2.5)

    axes[1].set_title("Validation Loss — 100% Human (5-Seed Mean ± SD)", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Categorical Cross-Entropy")
    axes[1].set_ylim(0.0, 2.8)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=True, fontsize=9.2, bbox_to_anchor=(0.5, -0.05))
    fig.suptitle(
        "P6: Optimizer Convergence Comparison [2000-64-32-5, ReLU, He, 150 Epochs, Matched Seeds 42-46]",
        fontsize=13.0,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(left=0.06, right=0.98, top=0.86, bottom=0.20, wspace=0.18)
    fig.savefig(FIG_DIR / "p6_optimizer_convergence.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. Validation Macro-F1 (Trajectory + Final Epoch 150 vs Exploratory Best)
    fig, axes = plt.subplots(1, 2, figsize=(16.0, 5.6))
    for cfg in OPTIMIZER_CONFIGS:
        oid = cfg["opt_id"]
        hists = [r["history"] for r in val_runs_by_opt[oid]]
        color = PALETTE[oid]
        ls = "--" if oid == "mbgd_p5_ref" else "-"
        ep, f1_m, f1_s = mean_std_curve(hists, "val_macro_f1")
        axes[0].plot(ep, f1_m, label=cfg["label"], color=color, linestyle=ls, linewidth=1.8)
        axes[0].fill_between(ep, np.maximum(0.0, f1_m - f1_s), np.minimum(1.0, f1_m + f1_s), color=color, alpha=0.09)

    axes[0].set_title("Validation Macro-F1 Trajectory (5-Seed Mean ± SD)", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Validation Macro-F1 (n=69)")
    axes[0].set_ylim(0.0, 0.90)
    axes[0].legend(fontsize=8.0, loc="lower right", frameon=True)

    # Right: grouped bars with SD error bars
    x = np.arange(len(summary_df))
    w = 0.36
    short_names = [
        "Batch GD\n(0.5)",
        "SGD\n(0.01)",
        "MBGD P5\n(0.5 Ref)",
        "MBGD\n(0.1)",
        "Momentum\n(0.05)",
        "RMSProp\n(0.001)",
        "Adam\n(0.001)",
    ]
    b1 = axes[1].bar(
        x - w / 2,
        summary_df["val_macro_f1_mean"],
        w,
        yerr=summary_df["val_macro_f1_std"],
        capsize=3,
        label="Final Epoch 150 (Primary)",
        color="#1f77b4",
    )
    b2 = axes[1].bar(
        x + w / 2,
        summary_df["exploratory_best_val_f1_mean"],
        w,
        yerr=summary_df["exploratory_best_val_f1_std"],
        capsize=3,
        label="Best Epoch Observed (Exploratory)",
        color="#ff7f0e",
        alpha=0.88,
    )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short_names, fontsize=8.8)
    axes[1].set_ylim(0.0, 0.98)
    axes[1].set_ylabel("Validation Macro-F1 (n=69)")
    axes[1].set_title("Final Epoch 150 vs. Exploratory Best Val Macro-F1", fontsize=11.5, fontweight="bold")
    axes[1].legend(fontsize=8.8, loc="upper left", frameon=True)
    for bar_grp in (b1, b2):
        for rect in bar_grp:
            h = rect.get_height()
            axes[1].text(rect.get_x() + rect.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.0)

    fig.suptitle("P6: Validation Macro-F1 Across Six Pure NumPy Optimizers (+ P5 Reference)", fontsize=13.0, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "p6_optimizer_val_macro_f1.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3. Efficiency comparison (Training Time + Updates vs Val Macro-F1)
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.2))
    colors = [PALETTE[oid] for oid in summary_df["opt_id"]]
    bars = axes[0].bar(
        x,
        summary_df["train_time_sec_mean"],
        yerr=summary_df["train_time_sec_std"],
        capsize=3,
        color=colors,
    )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_names, fontsize=8.8)
    axes[0].set_ylabel("Wall-Clock Training Time (s)")
    axes[0].set_title("Training Time (150 Epochs, 47,250 Sample Exposures)", fontsize=11.2, fontweight="bold")
    for rect in bars:
        h = rect.get_height()
        axes[0].text(rect.get_x() + rect.get_width() / 2, h + 0.3, f"{h:.1f}s", ha="center", va="bottom", fontsize=8.0)

    for idx, row in summary_df.iterrows():
        oid = row["opt_id"]
        axes[1].scatter(
            row["total_updates"],
            row["val_macro_f1_mean"],
            s=170,
            color=PALETTE[oid],
            edgecolor="black",
            linewidth=0.8,
            label=row["label"],
            zorder=3,
        )
    axes[1].set_xscale("log")
    axes[1].set_ylim(0.0, 0.90)
    axes[1].set_xlabel("Total Parameter Updates (log scale; equal 47,250 samples seen)")
    axes[1].set_ylabel("Final Epoch-150 Val Macro-F1")
    axes[1].set_title("Parameter Updates vs. Final Validation Macro-F1", fontsize=11.2, fontweight="bold")
    axes[1].legend(fontsize=8.0, loc="lower left", frameon=True)

    fig.suptitle("P6: Computational Efficiency & Update-Budget Tradeoffs", fontsize=13.0, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "p6_optimizer_efficiency.png", dpi=150, bbox_inches="tight")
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

    # Pre-fit train-only features once (reusing exact P5 extractor)
    X_tr, X_va = extract_char_chi2_features(X_tr_texts, y_tr, X_va_texts, k=2000)

    # ------------------------------------------------------------------
    # PART A: 5-Seed Controlled Train -> Val Comparison (35 runs)
    # ------------------------------------------------------------------
    val_runs_by_opt: dict[str, list[dict]] = {c["opt_id"]: [] for c in OPTIMIZER_CONFIGS}
    per_seed_rows: list[dict] = []

    for seed in SEEDS:
        # Matched initial weights for all optimizers under this seed
        ref_model = ScratchDNN(X_tr.shape[1], HIDDEN_DIMS, NUM_CLASSES, activation="relu", init="he", seed=seed)
        init_w, init_b = ref_model.get_parameters()

        for cfg in OPTIMIZER_CONFIGS:
            oid = cfg["opt_id"]
            ckpt = CKPT_DIR / f"val_{oid}_s{seed}.json"
            if ckpt.exists() and not args.force:
                run_rec = json.loads(ckpt.read_text(encoding="utf-8"))
            else:
                model = ScratchDNN(X_tr.shape[1], HIDDEN_DIMS, NUM_CLASSES, activation="relu", init="he", seed=seed)
                model.set_parameters(init_w, init_b)
                opt = create_optimizer(cfg["opt_type"], **cfg["opt_kwargs"])
                out = train_scratch_dnn_with_optimizer(
                    model=model,
                    optimizer=opt,
                    X_train=X_tr,
                    y_train=y_tr,
                    X_val=X_va,
                    y_val=y_va,
                    batch_size=cfg["batch_size"],
                    epochs=EPOCHS,
                    seed=seed,
                )
                hist = out["history"]
                if hist:
                    last = hist[-1]
                    best_ep_rec = max(hist, key=lambda r: r["val_macro_f1"])
                    min_vl_rec = min(
                        [r for r in hist if r.get("val_loss") is not None],
                        key=lambda r: r["val_loss"],
                    )
                else:
                    last = {"train_loss": None, "train_acc": 0.0, "val_loss": None, "val_acc": 0.0, "val_macro_f1": 0.0}
                    best_ep_rec = {"epoch": 0, "val_macro_f1": 0.0}
                    min_vl_rec = {"epoch": 0, "val_loss": None}

                run_rec = {
                    "opt_id": oid,
                    "label": cfg["label"],
                    "seed": int(seed),
                    "batch_size": out["batch_size"],
                    "updates_per_epoch": out["updates_per_epoch"],
                    "total_updates": out["cumulative_updates"],
                    "total_samples_seen": out["cumulative_samples_seen"],
                    "epochs_completed": out["epochs_completed"],
                    "train_time_sec": out["train_time_sec"],
                    "diverged": out["diverged"],
                    "diverged_epoch": out["diverged_epoch"],
                    "divergence_reason": out["divergence_reason"],
                    "n_loss_spikes": out["n_loss_spikes"],
                    "max_loss_jump": out["max_loss_jump"],
                    "max_grad_norm_overall": out["max_grad_norm_overall"],
                    "epochs_to_train_acc_90": out["epochs_to_train_acc_90"],
                    "epochs_to_val_f1_65": out["epochs_to_val_f1_65"],
                    "final_train_loss": last["train_loss"],
                    "final_train_acc": last["train_acc"],
                    "final_val_loss": last["val_loss"],
                    "final_val_acc": last["val_acc"],
                    "final_val_macro_f1": last["val_macro_f1"],
                    "exploratory_best_val_f1": best_ep_rec["val_macro_f1"],
                    "exploratory_best_val_epoch": best_ep_rec["epoch"],
                    "exploratory_min_val_loss": min_vl_rec["val_loss"],
                    "exploratory_min_val_loss_epoch": min_vl_rec["epoch"],
                    "history": hist,
                }
                ckpt.write_text(json.dumps(run_rec, indent=2), encoding="utf-8")

            val_runs_by_opt[oid].append(run_rec)
            per_seed_rows.append({k: v for k, v in run_rec.items() if k != "history"})
        print(f"[PART A SEED DONE] seed={seed} (7 optimizers)")

    # Verify exact P5 parity on mbgd_p5_ref seed=42
    p5_ref_data = json.loads(P5_RESULTS.read_text(encoding="utf-8"))
    p6_s42_ref = next(r for r in val_runs_by_opt["mbgd_p5_ref"] if r["seed"] == 42)
    parity_ok = (
        round(p6_s42_ref["final_val_macro_f1"], 4) == round(p5_ref_data["val_macro_f1"], 4)
        and round(p6_s42_ref["exploratory_best_val_f1"], 4) == round(p5_ref_data["best_val_macro_f1_observed"], 4)
        and p6_s42_ref["exploratory_best_val_epoch"] == p5_ref_data["best_val_epoch"]
    )
    assert parity_ok, f"P5 parity mismatch! P6={p6_s42_ref['final_val_macro_f1']} vs P5={p5_ref_data['val_macro_f1']}"
    print(f"[P5 PARITY VERIFIED] mbgd_p5_ref s42: final_val_F1={p6_s42_ref['final_val_macro_f1']:.4f}, best={p6_s42_ref['exploratory_best_val_f1']:.4f} @ ep {p6_s42_ref['exploratory_best_val_epoch']}")

    # ------------------------------------------------------------------
    # PART B: 5-Fold StratifiedGroupKFold CV (seed=42, fold-local fit)
    # ------------------------------------------------------------------
    cv = StratifiedGroupKFold(n_splits=5)
    fold_cache = []
    for f_idx, (tr_i, va_i) in enumerate(cv.split(X_tr_texts, y_tr, groups_tr)):
        assert len(set(groups_tr[tr_i]) & set(groups_tr[va_i])) == 0, f"Fold {f_idx} leakage!"
        X_f_tr, X_f_va = extract_char_chi2_features(
            [X_tr_texts[i] for i in tr_i],
            y_tr[tr_i],
            [X_tr_texts[i] for i in va_i],
            k=2000,
        )
        fold_cache.append((f_idx, X_f_tr, y_tr[tr_i], X_f_va, y_tr[va_i]))

    cv_by_opt: dict[str, list[dict]] = {c["opt_id"]: [] for c in OPTIMIZER_CONFIGS}
    for cfg in OPTIMIZER_CONFIGS:
        oid = cfg["opt_id"]
        for f_idx, X_f_tr, y_f_tr, X_f_va, y_f_va in fold_cache:
            ckpt = CKPT_DIR / f"cv_{oid}_f{f_idx}.json"
            if ckpt.exists() and not args.force:
                rec = json.loads(ckpt.read_text(encoding="utf-8"))
            else:
                model = ScratchDNN(X_f_tr.shape[1], HIDDEN_DIMS, NUM_CLASSES, activation="relu", init="he", seed=42)
                opt = create_optimizer(cfg["opt_type"], **cfg["opt_kwargs"])
                out = train_scratch_dnn_with_optimizer(
                    model=model,
                    optimizer=opt,
                    X_train=X_f_tr,
                    y_train=y_f_tr,
                    X_val=X_f_va,
                    y_val=y_f_va,
                    batch_size=cfg["batch_size"],
                    epochs=EPOCHS,
                    seed=42,
                )
                last = out["history"][-1] if out["history"] else {"val_acc": 0.0, "val_macro_f1": 0.0}
                rec = {
                    "opt_id": oid,
                    "fold": f_idx,
                    "diverged": out["diverged"],
                    "val_acc": last["val_acc"],
                    "val_macro_f1": last["val_macro_f1"],
                    "train_time_sec": out["train_time_sec"],
                }
                ckpt.write_text(json.dumps(rec, indent=2), encoding="utf-8")
            cv_by_opt[oid].append(rec)
        accs = [r["val_acc"] for r in cv_by_opt[oid]]
        f1s = [r["val_macro_f1"] for r in cv_by_opt[oid]]
        print(f"[PART B CV DONE] {oid:12s} | CV_Acc={np.mean(accs):.4f}±{np.std(accs):.4f} | CV_F1={np.mean(f1s):.4f}±{np.std(f1s):.4f}")

    # ------------------------------------------------------------------
    # PART C: P5 Epoch-105 Instability Diagnosis
    # ------------------------------------------------------------------
    ep_window = [r for r in p6_s42_ref["history"] if 100 <= r["epoch"] <= 108]
    spike_summary = {}
    for cfg in OPTIMIZER_CONFIGS:
        oid = cfg["opt_id"]
        runs = val_runs_by_opt[oid]
        spike_summary[oid] = {
            "seeds_with_spikes": sum(1 for r in runs if r["n_loss_spikes"] > 0),
            "mean_loss_spikes": round(float(np.mean([r["n_loss_spikes"] for r in runs])), 2),
            "max_loss_jump_across_seeds": round(float(max(r["max_loss_jump"] for r in runs)), 4),
            "max_grad_norm_across_seeds": round(float(max(r["max_grad_norm_overall"] for r in runs)), 4),
            "n_diverged_runs": sum(1 for r in runs if r["diverged"]),
        }

    instability_diag = {
        "p5_protocol_consistency": {
            "p5_cv_eval_epoch": 150,
            "p5_heldout_eval_epoch": 150,
            "early_stopping_used": False,
            "note": "Both P5 CV and P5 held-out validation were evaluated at fixed epoch 150; the gap (CV 0.8298 vs Val 0.1266) occurred because seed=42 suffered a late mini-batch overshoot at epoch 105 on the full train trajectory.",
        },
        "p5_ref_seed42_epoch_100_to_108": ep_window,
        "root_cause_summary": "At epoch 104, train loss was 0.0358 (acc 0.9905) with max batch grad norm 0.5323. At epoch 105, a single large-step update (lr=0.5) triggered a 15.9x gradient-norm spike (8.4455) and loss jump (+1.8397 to 1.8755), knocking the network into a flat oscillating basin through epoch 150.",
        "optimizer_stability_comparison": spike_summary,
    }
    (TAB_DIR / "p6_p5_instability_diagnosis.json").write_text(json.dumps(instability_diag, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # Aggregate Summary Table & Plots
    # ------------------------------------------------------------------
    summary_rows = []
    for cfg in OPTIMIZER_CONFIGS:
        oid = cfg["opt_id"]
        runs = val_runs_by_opt[oid]
        cv_r = cv_by_opt[oid]
        non_none_tr90 = [r["epochs_to_train_acc_90"] for r in runs if r["epochs_to_train_acc_90"] is not None]
        non_none_vl65 = [r["epochs_to_val_f1_65"] for r in runs if r["epochs_to_val_f1_65"] is not None]
        summary_rows.append({
            "opt_id": oid,
            "label": cfg["label"],
            "hyperparams": json.dumps(cfg["opt_kwargs"]),
            "batch_size": cfg["batch_label"],
            "epochs": EPOCHS,
            "updates_per_epoch": runs[0]["updates_per_epoch"],
            "total_updates": runs[0]["total_updates"],
            "total_samples_seen": runs[0]["total_samples_seen"],
            "cv_acc_mean": round(float(np.mean([r["val_acc"] for r in cv_r])), 4),
            "cv_acc_std": round(float(np.std([r["val_acc"] for r in cv_r])), 4),
            "cv_macro_f1_mean": round(float(np.mean([r["val_macro_f1"] for r in cv_r])), 4),
            "cv_macro_f1_std": round(float(np.std([r["val_macro_f1"] for r in cv_r])), 4),
            "val_acc_mean": round(float(np.mean([r["final_val_acc"] for r in runs])), 4),
            "val_acc_std": round(float(np.std([r["final_val_acc"] for r in runs])), 4),
            "val_macro_f1_mean": round(float(np.mean([r["final_val_macro_f1"] for r in runs])), 4),
            "val_macro_f1_std": round(float(np.std([r["final_val_macro_f1"] for r in runs])), 4),
            "exploratory_best_val_f1_mean": round(float(np.mean([r["exploratory_best_val_f1"] for r in runs])), 4),
            "exploratory_best_val_f1_std": round(float(np.std([r["exploratory_best_val_f1"] for r in runs])), 4),
            "final_train_loss_mean": round(float(np.mean([r["final_train_loss"] for r in runs if r["final_train_loss"] is not None])), 4),
            "final_val_loss_mean": round(float(np.mean([r["final_val_loss"] for r in runs if r["final_val_loss"] is not None])), 4),
            "train_time_sec_mean": round(float(np.mean([r["train_time_sec"] for r in runs])), 3),
            "train_time_sec_std": round(float(np.std([r["train_time_sec"] for r in runs])), 3),
            "n_diverged_runs": sum(1 for r in runs if r["diverged"]),
            "mean_loss_spikes": round(float(np.mean([r["n_loss_spikes"] for r in runs])), 2),
            "epochs_to_train_acc_90_mean": round(float(np.mean(non_none_tr90)), 1) if non_none_tr90 else None,
            "epochs_to_val_f1_65_mean": round(float(np.mean(non_none_vl65)), 1) if non_none_vl65 else None,
        })

    per_seed_df = pd.DataFrame(per_seed_rows)
    per_seed_df.to_csv(TAB_DIR / "p6_optimizer_per_seed.csv", index=False, encoding="utf-8")

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(TAB_DIR / "p6_optimizer_summary.csv", index=False, encoding="utf-8")
    (TAB_DIR / "p6_optimizer_summary.json").write_text(
        json.dumps(
            {
                "phase": "P6",
                "sealed_test_touched": False,
                "p5_parity_verified": bool(parity_ok),
                "architecture": [X_tr.shape[1], *HIDDEN_DIMS, NUM_CLASSES],
                "activation": "relu",
                "init": "he",
                "epochs": EPOCHS,
                "seeds": SEEDS,
                "summary": summary_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    make_plots(val_runs_by_opt, summary_df)
    print("\n=== P6 SUMMARY (5-Seed Matched Initializations) ===")
    cols = ["opt_id", "total_updates", "cv_macro_f1_mean", "val_macro_f1_mean", "val_macro_f1_std", "exploratory_best_val_f1_mean", "train_time_sec_mean", "mean_loss_spikes"]
    print(summary_df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
