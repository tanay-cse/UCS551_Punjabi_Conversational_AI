"""Regenerate P9 efficiency & bootstrap plot (v2) with non-overlapping Adam labels.

Reads strictly from frozen results/tables/p9_comparative_efficiency_and_bootstrap.json.
Preserves original p9_efficiency_and_bootstrap.png unchanged.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[2]
IN_JSON = ROOT / "results/tables/p9_comparative_efficiency_and_bootstrap.json"
OUT_PNG = ROOT / "results/figures/p9_efficiency_and_bootstrap_v2.png"


def main() -> None:
    data = json.loads(IN_JSON.read_text(encoding="utf-8"))
    eff_df = pd.DataFrame(data["efficiency"])
    boot_info = data["group_bootstrap"]

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(16.0, 5.6))

    y_pos = list(range(len(eff_df)))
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
    axes[0].set_title("Exploratory Group-Bootstrap CIs (Seed SD Shown Separately)", fontsize=10.8, fontweight="bold")

    axes[1].scatter(
        eff_df["e2e_train_time_ms_median"],
        eff_df["serialized_full_kb"],
        s=185,
        color="#55A868",
        edgecolor="black",
        linewidth=0.8,
        zorder=3,
    )
    offsets = {
        "ml_naive_bayes": (8, 8),
        "ml_linear_svm": (8, -14),
        "ml_logistic_regression": (8, 4),
        "dnn_compact_mbgd_es": (8, -4),
        "dnn_adam_unreg": (-108, -18),
        "dnn_adam_l2": (-92, 14),
    }
    for _, r in eff_df.iterrows():
        mid = r["model_id"]
        dx, dy = offsets.get(mid, (6, 4))
        use_arrow = mid in ("dnn_adam_unreg", "dnn_adam_l2")
        axes[1].annotate(
            mid,
            (r["e2e_train_time_ms_median"], r["serialized_full_kb"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.4,
            arrowprops={"arrowstyle": "->", "color": "#555555", "lw": 0.9} if use_arrow else None,
        )

    axes[1].set_xscale("log")
    axes[1].set_xlim(22.0, 9500.0)
    axes[1].set_ylim(420.0, 1560.0)
    axes[1].set_xlabel("End-to-End Train Time Median (ms, log scale)")
    axes[1].set_ylabel("Serialized Full Pipeline Size (KB)")
    axes[1].set_title("Training Time vs. Serialized Deployment Size (v2 — Clean Labels)", fontsize=10.8, fontweight="bold")

    fig.suptitle("P9: Statistical Uncertainty (Group Bootstrap) & Computational Efficiency (v2)", fontsize=13.0, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT_PNG}")


if __name__ == "__main__":
    main()
