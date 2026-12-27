"""Regenerate P3 feature-selection & SVD heatmap (v2) from frozen CSV results.

Does NOT rerun P3 and does NOT overwrite the original frozen PNG.
Fixes:
- Aligns all three panels on the exact same 9 rows (including svd_50, svd_100, svd_200).
- Displays Naive Bayes SVD exclusions cleanly as masked gray cells ("N/A\\n(nonneg)").
- Eliminates overlapping x-axis tick labels and clipped y-axis rows via dedicated colorbar axis.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[2]
P3_CSV = ROOT / "results/tables/p3_feature_comparison.csv"
OUT_PNG = ROOT / "results/figures/p3_feature_selection_dimred_comparison_v2.png"

REGIME_ORDER = [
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
VEC_ORDER = ["word_bow", "word_tfidf", "char_bow", "char_tfidf"]
MODELS = [
    ("Logistic Regression", "Logistic Regression"),
    ("Linear SVM", "Linear SVM"),
    ("Naive Bayes", "Naive Bayes (Nonnegative Only; SVD Excluded)"),
]


def main() -> None:
    df = pd.read_csv(P3_CSV, encoding="utf-8")
    ok = df[df["status"] == "ok"].copy()

    sns.set_theme(style="white")
    fig = plt.figure(figsize=(18.5, 7.6))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 0.05], wspace=0.14)
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    cbar_ax = fig.add_subplot(gs[0, 3])

    cmap = plt.get_cmap("YlGnBu").copy()
    cmap.set_bad(color="#e6e6e6")

    for idx, (model_key, panel_title) in enumerate(MODELS):
        ax = axes[idx]
        sub = ok[ok["model"] == model_key]
        piv = sub.pivot_table(
            index="regime_label",
            columns="vectorizer",
            values="cv_macro_f1_mean",
            aggfunc="mean",
        )
        piv = piv.reindex(index=REGIME_ORDER, columns=VEC_ORDER)
        mask = piv.isna()

        sns.heatmap(
            piv,
            mask=mask,
            annot=True,
            fmt=".3f",
            annot_kws={"size": 9.5},
            cmap=cmap,
            vmin=0.52,
            vmax=0.86,
            cbar=(idx == 2),
            cbar_ax=(cbar_ax if idx == 2 else None),
            cbar_kws={"label": "5-Fold Group CV Macro-F1"} if idx == 2 else None,
            ax=ax,
            linewidths=0.8,
            linecolor="white",
        )

        # Render masked Naive Bayes SVD cells clearly in light gray with crisp labels
        for r_i in range(len(REGIME_ORDER)):
            for c_i in range(len(VEC_ORDER)):
                if mask.iloc[r_i, c_i]:
                    ax.add_patch(
                        plt.Rectangle(
                            (c_i, r_i),
                            1,
                            1,
                            facecolor="#e6e6e6",
                            edgecolor="white",
                            linewidth=0.8,
                            zorder=1,
                        )
                    )
                    ax.text(
                        c_i + 0.5,
                        r_i + 0.5,
                        "N/A\n(nonneg)",
                        ha="center",
                        va="center",
                        fontsize=7.8,
                        color="#555555",
                        fontstyle="italic",
                        zorder=2,
                    )

        ax.set_title(panel_title, fontsize=11.5, fontweight="bold", pad=12)
        ax.set_xlabel("Base Vectorizer", fontsize=10.5, labelpad=10)
        ax.set_xticks(np.arange(len(VEC_ORDER)) + 0.5)
        ax.set_xticklabels(VEC_ORDER, rotation=22, ha="right", rotation_mode="anchor", fontsize=9.8)

        ax.set_yticks(np.arange(len(REGIME_ORDER)) + 0.5)
        if idx == 0:
            ax.set_yticklabels(REGIME_ORDER, rotation=0, fontsize=9.8)
            ax.set_ylabel("Selection / Dimensionality Reduction", fontsize=10.5, labelpad=10)
        else:
            ax.set_yticklabels([])
            ax.set_ylabel("")
            ax.tick_params(axis="y", length=0)

        # Subtle horizontal divider above SVD rows
        ax.axhline(6, color="#333333", linewidth=1.2, linestyle="--", alpha=0.65)

    fig.suptitle(
        "P3: 5-Fold StratifiedGroupKFold CV Macro-F1 Across Feature Regimes (v2 — All 9 Regimes Aligned; Fit Inside Fold Only)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(left=0.085, right=0.935, top=0.86, bottom=0.14)
    fig.savefig(OUT_PNG, dpi=160)
    plt.close(fig)
    print(f"Saved regenerated P3 heatmap v2 -> {OUT_PNG}")


if __name__ == "__main__":
    main()
