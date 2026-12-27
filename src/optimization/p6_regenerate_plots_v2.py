"""Regenerate P6 convergence and efficiency plots (v2) from frozen P6 results.

Does NOT rerun P6 and does NOT overwrite original frozen P6 PNGs.
Fixes:
1. p6_optimizer_convergence_v2.png: expands val_loss y-axis so the complete RMSProp
   validation-loss curve (peak ~4.55) is visible without clipping.
2. p6_optimizer_efficiency_v2.png: plots median training time with asymmetric IQR
   (Q25-Q75) error bars and individual seed scatter points on a log y-axis so no
   misleading negative error bars appear.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[2]
CKPT_DIR = ROOT / "results/tables/p6_checkpoints"
PER_SEED_CSV = ROOT / "results/tables/p6_optimizer_per_seed.csv"
SUMMARY_CSV = ROOT / "results/tables/p6_optimizer_summary.csv"
FIG_DIR = ROOT / "results/figures"

EPOCHS = 150
OPT_ORDER = [
    ("batch_gd", "Batch GD (lr=0.5)", "Batch GD\n(0.5)"),
    ("sgd", "SGD (lr=0.01)", "SGD\n(0.01)"),
    ("mbgd_p5_ref", "Mini-Batch GD (lr=0.5, P5 Ref)", "MBGD P5\n(0.5 Ref)"),
    ("mbgd_stable", "Mini-Batch GD (lr=0.1)", "MBGD\n(0.1)"),
    ("momentum", "Momentum (lr=0.05, b=0.9)", "Momentum\n(0.05)"),
    ("rmsprop", "RMSProp (lr=0.001, rho=0.9)", "RMSProp\n(0.001)"),
    ("adam", "Adam (lr=0.001, b1=0.9, b2=0.999)", "Adam\n(0.001)"),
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


def main() -> None:
    sns.set_theme(style="whitegrid")
    per_seed_df = pd.read_csv(PER_SEED_CSV, encoding="utf-8")
    summary_df = pd.read_csv(SUMMARY_CSV, encoding="utf-8").set_index("opt_id")

    # 1. Convergence v2 (complete RMSProp validation loss visible)
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.6), sharex=True)
    rms_final_vl = None
    for oid, label, _ in OPT_ORDER:
        hists = [
            json.loads(p.read_text(encoding="utf-8"))["history"]
            for p in sorted(CKPT_DIR.glob(f"val_{oid}_s*.json"))
        ]
        color = PALETTE[oid]
        ls = "--" if oid == "mbgd_p5_ref" else "-"
        lw = 1.6 if oid == "mbgd_p5_ref" else 2.0

        ep, tr_m, tr_s = mean_std_curve(hists, "train_loss")
        axes[0].plot(ep, tr_m, label=label, color=color, linestyle=ls, linewidth=lw)
        axes[0].fill_between(ep, np.maximum(0.0, tr_m - tr_s), tr_m + tr_s, color=color, alpha=0.10)

        ep, va_m, va_s = mean_std_curve(hists, "val_loss")
        axes[1].plot(ep, va_m, label=label, color=color, linestyle=ls, linewidth=lw)
        axes[1].fill_between(ep, np.maximum(0.0, va_m - va_s), va_m + va_s, color=color, alpha=0.10)
        if oid == "rmsprop":
            rms_final_vl = float(va_m[-1])

    axes[0].set_title("Training Loss (5-Seed Mean ± SD)", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Categorical Cross-Entropy")
    axes[0].set_ylim(0.0, 2.5)

    axes[1].set_title("Validation Loss — 100% Human (5-Seed Mean ± SD, Full Scale)", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Categorical Cross-Entropy")
    axes[1].set_ylim(0.0, 4.9)
    if rms_final_vl is not None:
        axes[1].annotate(
            f"RMSProp unregularized drift\n(final val loss = {rms_final_vl:.2f})",
            xy=(148, rms_final_vl),
            xytext=(92, 4.30),
            arrowprops={"arrowstyle": "->", "color": PALETTE["rmsprop"], "lw": 1.3},
            fontsize=8.6,
            color="#0b6e78",
            bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": PALETTE["rmsprop"], "alpha": 0.9},
        )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=True, fontsize=9.2, bbox_to_anchor=(0.5, -0.05))
    fig.suptitle(
        "P6: Optimizer Convergence Comparison (v2 — Full RMSProp Validation Loss Visible)",
        fontsize=13.0,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(left=0.06, right=0.98, top=0.86, bottom=0.20, wspace=0.18)
    out1 = FIG_DIR / "p6_optimizer_convergence_v2.png"
    fig.savefig(out1, dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 2. Efficiency v2 (Median + IQR asymmetric error bars + individual seed scatter on log scale)
    fig, axes = plt.subplots(1, 2, figsize=(15.2, 5.4))
    x = np.arange(len(OPT_ORDER))
    short_names = [s for _, _, s in OPT_ORDER]
    medians, q25_err, q75_err, colors = [], [], [], []
    rng = np.random.default_rng(0)

    for i, (oid, _, _) in enumerate(OPT_ORDER):
        vals = per_seed_df.loc[per_seed_df["opt_id"] == oid, "train_time_sec"].to_numpy(dtype=np.float64)
        med = float(np.median(vals))
        q25 = float(np.percentile(vals, 25))
        q75 = float(np.percentile(vals, 75))
        medians.append(med)
        q25_err.append(max(0.0, med - q25))
        q75_err.append(max(0.0, q75 - med))
        colors.append(PALETTE[oid])

    bars = axes[0].bar(
        x,
        medians,
        color=colors,
        alpha=0.82,
        edgecolor="#333333",
        linewidth=0.6,
        zorder=2,
    )
    axes[0].errorbar(
        x,
        medians,
        yerr=[q25_err, q75_err],
        fmt="none",
        ecolor="#111111",
        elinewidth=1.6,
        capsize=5,
        zorder=4,
        label="IQR (Q25–Q75)",
    )
    for i, (oid, _, _) in enumerate(OPT_ORDER):
        vals = per_seed_df.loc[per_seed_df["opt_id"] == oid, "train_time_sec"].to_numpy(dtype=np.float64)
        jitter = rng.uniform(-0.16, 0.16, size=len(vals))
        axes[0].scatter(
            np.full_like(vals, i, dtype=np.float64) + jitter,
            vals,
            color="white",
            edgecolor="#111111",
            s=36,
            linewidth=0.9,
            zorder=5,
            label="Individual seed (n=5)" if i == 0 else None,
        )

    axes[0].set_yscale("log")
    axes[0].set_ylim(0.8, 280.0)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_names, fontsize=8.8)
    axes[0].set_ylabel("Training Time per 150-Epoch Run (s, log scale)")
    axes[0].set_title("Median Training Time, IQR & Individual Seeds (No Negative Bars)", fontsize=10.8, fontweight="bold")
    axes[0].legend(fontsize=8.5, loc="upper left", frameon=True)
    for i, med in enumerate(medians):
        axes[0].text(i, 0.92, f"med\n{med:.1f}s", ha="center", va="bottom", fontsize=7.6, color="#222222", fontweight="bold")

    for oid, label, _ in OPT_ORDER:
        row = summary_df.loc[oid]
        axes[1].scatter(
            row["total_updates"],
            row["val_macro_f1_mean"],
            s=170,
            color=PALETTE[oid],
            edgecolor="black",
            linewidth=0.8,
            label=label,
            zorder=3,
        )
    axes[1].set_xscale("log")
    axes[1].set_ylim(0.0, 0.90)
    axes[1].set_xlabel("Total Parameter Updates (log scale; equal 47,250 samples seen)")
    axes[1].set_ylabel("Final Epoch-150 Val Macro-F1")
    axes[1].set_title("Parameter Updates vs. Final Validation Macro-F1", fontsize=11.0, fontweight="bold")
    axes[1].legend(fontsize=8.0, loc="lower left", frameon=True)

    fig.suptitle("P6: Computational Efficiency & Update-Budget Tradeoffs (v2 — Median/IQR + Seed Points)", fontsize=13.0, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out2 = FIG_DIR / "p6_optimizer_efficiency_v2.png"
    fig.savefig(out2, dpi=160, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved {out1}")
    print(f"Saved {out2}")


if __name__ == "__main__":
    main()
