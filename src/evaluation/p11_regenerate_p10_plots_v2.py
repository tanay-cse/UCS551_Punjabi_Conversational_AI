"""P11: Regenerate corrected v2 P10 figures and reconciliation audit from saved predictions.

STRICTLY reads ONLY persisted P10/P9 tables and prediction JSONs.
NEVER imports model classes, retrains models, or opens data/splits/test_SEALED.csv.
Preserves all original v1 P10 figures untouched.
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
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

ROOT = Path(__file__).resolve().parents[2]
TAB_DIR = ROOT / "results/tables"
FIG_DIR = ROOT / "results/figures"

CLASSES = ["Admission", "Fees", "Examination", "Hostel", "Placement"]
SHORT_LBL = ["Adm", "Fees", "Exam", "Host", "Plac"]
NUM_CLASSES = 5
PRINCIPAL_IDS = [
    "ml_naive_bayes",
    "ml_linear_svm",
    "ml_logistic_regression",
    "dnn_adam_unreg",
    "dnn_adam_l2",
    "dnn_compact_mbgd_es",
]


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    raw = json.loads((TAB_DIR / "p10_test_predictions_raw.json").read_text(encoding="utf-8"))
    metrics_df = pd.read_csv(TAB_DIR / "p10_final_test_metrics.csv").set_index("model_id")
    boot_info = json.loads((TAB_DIR / "p10_paired_bootstrap_test.json").read_text(encoding="utf-8"))
    err_json = json.loads((TAB_DIR / "p10_error_analysis_test.json").read_text(encoding="utf-8"))
    err_df = pd.read_csv(TAB_DIR / "p10_error_analysis_test.csv")

    meta = raw["test_meta"]
    y_true = np.array(meta["y_true"], dtype=np.int64)
    y_bin = label_binarize(y_true, classes=list(range(NUM_CLASSES)))

    preds_s42: dict[str, np.ndarray] = {}
    scores_s42: dict[str, np.ndarray] = {}
    recon_rows: dict[str, dict] = {}
    fpr_grid = np.linspace(0.0, 1.0, 200)

    total_wrong_s42 = 0
    for mid in PRINCIPAL_IDS:
        mdata = raw["models"][mid]
        sd = mdata["per_seed"]["42"]
        yp = np.array(sd["y_pred"], dtype=np.int64)
        sc = np.array(sd["scores"], dtype=np.float64)
        preds_s42[mid] = yp
        scores_s42[mid] = sc

        acc42 = float(accuracy_score(y_true, yp))
        f142 = float(f1_score(y_true, yp, average="macro", zero_division=0))
        auc42_exact = float(roc_auc_score(y_bin, sc, average="macro"))
        tprs = [np.interp(fpr_grid, *roc_curve(y_bin[:, c], sc[:, c])[:2]) for c in range(NUM_CLASSES)]
        mean_tpr = np.mean(tprs, axis=0)
        mean_tpr[0], mean_tpr[-1] = 0.0, 1.0
        auc42_interp200 = float(auc(fpr_grid, mean_tpr))

        mrow = metrics_df.loc[mid]
        n_wrong = int(np.sum(yp != y_true))
        total_wrong_s42 += n_wrong

        recon_rows[mid] = {
            "n_seeds": int(mrow["n_seeds"]),
            "is_deterministic_ml": bool(int(mrow["n_seeds"]) == 1),
            "seed42_accuracy": acc42,
            "seed42_macro_f1": f142,
            "seed42_roc_auc_exact": auc42_exact,
            "seed42_roc_auc_interp200": auc42_interp200,
            "auc_interp_minus_exact": auc42_interp200 - auc42_exact,
            "five_seed_accuracy_mean": float(mrow["accuracy_mean"]),
            "five_seed_accuracy_sd": float(mrow["accuracy_sd"]),
            "five_seed_macro_f1_mean": float(mrow["macro_f1_mean"]),
            "five_seed_macro_f1_sd": float(mrow["macro_f1_sd"]),
            "five_seed_roc_auc_ovr_mean": float(mrow["roc_auc_ovr_mean"]),
            "seed42_n_wrong": n_wrong,
        }

    # Verify top headline rankings from unrounded/table metrics
    all_ranked = metrics_df.sort_values("macro_f1_mean", ascending=False)
    principal_ranked = metrics_df[metrics_df["is_principal"]].sort_values("macro_f1_mean", ascending=False)
    dnn_ranked = metrics_df[metrics_df["family"].str.contains("DNN", case=False, na=False)].sort_values(
        "macro_f1_mean", ascending=False
    )

    # Error-analysis denominator reconciliation
    n_models = len(PRINCIPAL_IDS)
    n_utt = int(len(y_true))
    n_slots = n_models * n_utt
    sum_top_conf = sum(int(p["count"]) for p in err_json["top_confusion_pairs"])
    all_crosses_zero = all(bool(v["crosses_zero"]) for v in boot_info["paired_deltas"].values())

    audit = {
        "source_artifacts": [
            "results/tables/p10_test_predictions_raw.json",
            "results/tables/p10_final_test_metrics.csv",
            "results/tables/p10_paired_bootstrap_test.json",
            "results/tables/p10_error_analysis_test.json",
            "results/tables/p10_error_analysis_test.csv",
        ],
        "test_sealed_csv_opened": False,
        "models_retrained": False,
        "principal_model_reconciliation": recon_rows,
        "headline_rankings_verified": {
            "highest_overall_test_model": str(all_ranked.index[0]),
            "highest_overall_test_macro_f1": float(all_ranked.iloc[0]["macro_f1_mean"]),
            "highest_principal_candidate": str(principal_ranked.index[0]),
            "highest_principal_macro_f1": float(principal_ranked.iloc[0]["macro_f1_mean"]),
            "highest_scratch_dnn": str(dnn_ranked.index[0]),
            "highest_scratch_dnn_macro_f1": float(dnn_ranked.iloc[0]["macro_f1_mean"]),
            "highest_scratch_dnn_macro_f1_sd": float(dnn_ranked.iloc[0]["macro_f1_sd"]),
            "all_paired_bootstrap_95ci_cross_zero": all_crosses_zero,
            "n_paired_bootstrap_comparisons": len(boot_info["paired_deltas"]),
        },
        "error_analysis_denominator_reconciliation": {
            "n_principal_models": n_models,
            "n_test_utterances": n_utt,
            "total_model_utterance_slots": n_slots,
            "total_wrong_predictions_seed42": total_wrong_s42,
            "n_utterances_misclassified_by_any_principal": int(err_json["n_misclassified_by_any_principal"]),
            "pct_utterances_misclassified_by_any": round(100.0 * int(err_json["n_misclassified_by_any_principal"]) / n_utt, 2),
            "n_consensus_hard_ge4_wrong": int(err_json["n_consensus_hard_ge4_wrong"]),
            "pct_all_utterances_consensus_hard": round(100.0 * int(err_json["n_consensus_hard_ge4_wrong"]) / n_utt, 2),
            "pct_misclassified_that_are_consensus_hard": round(
                100.0 * int(err_json["n_consensus_hard_ge4_wrong"]) / int(err_json["n_misclassified_by_any_principal"]), 2
            ),
            "sum_top10_confusion_pair_counts": sum_top_conf,
            "top_two_confusion_pairs": [
                {
                    "pair": p["pair"],
                    "count": int(p["count"]),
                    "pct_of_396_slots": round(100.0 * int(p["count"]) / n_slots, 2),
                    "pct_of_total_wrong_seed42": round(100.0 * int(p["count"]) / total_wrong_s42, 2),
                }
                for p in err_json["top_confusion_pairs"][:2]
            ],
            "n_rows_error_csv": int(len(err_df)),
        },
        "corrections_applied_in_v2_figures": [
            "p10_test_confusion_matrices_v2.png: primary titles now display exact seed-42 Accuracy/Macro-F1 matching the matrix counts; 5-seed mean shown separately on subtitle line for DNNs.",
            "p10_test_roc_curves_v2.png: legend reconciles exact sklearn roc_auc_score(average='macro') for both seed=42 and 5-seed mean; footnote documents 200-pt linear interpolation vs exact AUC.",
            "p10_test_bootstrap_and_efficiency_v2.png: widened left-panel x-axis from [0.45, 0.98] to [0.28, 0.88] so no lower 95% CI (min=0.3328 for dnn_adam_l2) or upper 95% CI (max=0.7909 for dnn_compact_mbgd_es) is clipped.",
        ],
    }
    (TAB_DIR / "p11_p10_reconciliation_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )

    sns.set_theme(style="whitegrid")

    # ------------------------------------------------------------------
    # Fig 1 (v2): Confusion matrices with exact seed-42 titles
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 9.2))
    for ax, mid in zip(axes.ravel(), PRINCIPAL_IDS):
        yp = preds_s42[mid]
        cm = confusion_matrix(y_true, yp, labels=list(range(NUM_CLASSES)))
        rec = recon_rows[mid]
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=SHORT_LBL,
            yticklabels=SHORT_LBL,
            ax=ax,
            annot_kws={"fontsize": 10.0},
        )
        if rec["is_deterministic_ml"]:
            sub = "Deterministic ML (n=1 seed)"
        else:
            sub = f"5-seed mean: Acc={rec['five_seed_accuracy_mean']:.3f} | F1={rec['five_seed_macro_f1_mean']:.3f}"
        ax.set_title(
            f"{mid}\nSeed-42: Acc={rec['seed42_accuracy']:.3f} | Macro-F1={rec['seed42_macro_f1']:.3f}\n{sub}",
            fontsize=9.4,
            fontweight="bold",
            pad=8,
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
    fig.suptitle(
        "P10 (v2 Corrected): Sealed-Test Confusion Matrices — Seed-42 Counts & Matched Seed-42 Metrics (n=66)",
        fontsize=12.6,
        fontweight="bold",
        y=1.01,
    )
    fig.text(
        0.5,
        -0.015,
        "Note: v2 corrects v1 titles that previously displayed 5-seed means alongside seed-42 matrix counts. Total seed-42 errors across all 6 principal models: "
        f"{total_wrong_s42}/{n_slots} model-utterance slots.",
        ha="center",
        fontsize=8.6,
        color="#444444",
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "p10_test_confusion_matrices_v2.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 2 (v2): ROC curves with reconciled exact AUC values
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9.2, 6.6))
    for mid in PRINCIPAL_IDS:
        sc = scores_s42[mid]
        rec = recon_rows[mid]
        tprs = [np.interp(fpr_grid, *roc_curve(y_bin[:, c], sc[:, c])[:2]) for c in range(NUM_CLASSES)]
        mean_tpr = np.mean(tprs, axis=0)
        mean_tpr[0], mean_tpr[-1] = 0.0, 1.0
        if rec["is_deterministic_ml"]:
            lbl = f"{mid} (exact AUC={rec['seed42_roc_auc_exact']:.3f})"
        else:
            lbl = f"{mid} (s42 exact={rec['seed42_roc_auc_exact']:.3f} | 5-seed={rec['five_seed_roc_auc_ovr_mean']:.3f})"
        ax.plot(fpr_grid, mean_tpr, linewidth=2.0, label=lbl)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, alpha=0.6, label="Chance (AUC=0.500)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(
        "P10 (v2 Corrected): Macro-Average OvR ROC Curves on Sealed Test Set (n=66)",
        fontsize=12.0,
        fontweight="bold",
    )
    ax.legend(fontsize=8.3, loc="lower right", frameon=True)
    fig.text(
        0.5,
        -0.02,
        "Curves show seed-42 200-pt macro-interpolated OvR trajectories. Legend reports exact sklearn roc_auc_score(average='macro')\n"
        "(~0.0006–0.0010 above 200-pt linear interpolation) reconciled with 5-seed means in p10_final_test_metrics.csv.",
        ha="center",
        fontsize=8.1,
        color="#444444",
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "p10_test_roc_curves_v2.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 3 (v2): Unclipped 22-group bootstrap CIs & efficiency
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(16.4, 5.8))
    p_met = metrics_df.loc[PRINCIPAL_IDS].copy()
    y_pos = np.arange(len(PRINCIPAL_IDS))
    pts, lo_e, hi_e = [], [], []
    for mid in PRINCIPAL_IDS:
        bi = boot_info["single_model_ci"][mid]
        pts.append(bi["point_macro_f1"])
        lo_e.append(max(0.0, bi["point_macro_f1"] - bi["ci_low_95"]))
        hi_e.append(max(0.0, bi["ci_high_95"] - bi["point_macro_f1"]))
    axes[0].errorbar(
        pts,
        y_pos,
        xerr=[lo_e, hi_e],
        fmt="o",
        markersize=8,
        capsize=4.5,
        color="#1f77b4",
        ecolor="#333333",
        elinewidth=1.6,
    )
    for i, mid in enumerate(PRINCIPAL_IDS):
        bi = boot_info["single_model_ci"][mid]
        axes[0].text(bi["ci_low_95"] - 0.006, i, f"{bi['ci_low_95']:.3f}", va="center", ha="right", fontsize=7.6, color="#444444")
        axes[0].text(bi["ci_high_95"] + 0.006, i, f"{bi['ci_high_95']:.3f}", va="center", ha="left", fontsize=7.6, color="#444444")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(
        [f"{mid}\n(5-seed SD={p_met.loc[mid, 'macro_f1_sd']:.3f})" for mid in PRINCIPAL_IDS],
        fontsize=8.4,
    )
    axes[0].set_xlim(0.28, 0.88)
    axes[0].set_xlabel("Sealed-Test Macro-F1 (Seed 42 Point) with 95% Group-Bootstrap CI (B=2,000, n=22 groups)")
    axes[0].set_title("Test Sampling Uncertainty (All CIs Unclipped)", fontsize=10.8, fontweight="bold")

    axes[1].scatter(
        p_met["e2e_train_ms_median"],
        p_met["serialized_full_kb"],
        s=180,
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
        "dnn_adam_unreg": (-110, -18),
        "dnn_adam_l2": (-94, 14),
    }
    for mid in PRINCIPAL_IDS:
        r = p_met.loc[mid]
        dx, dy = offsets.get(mid, (6, 4))
        use_a = mid in ("dnn_adam_unreg", "dnn_adam_l2")
        axes[1].annotate(
            mid,
            (r["e2e_train_ms_median"], r["serialized_full_kb"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.2,
            arrowprops={"arrowstyle": "->", "color": "#555555", "lw": 0.9} if use_a else None,
        )
    axes[1].set_xscale("log")
    axes[1].set_xlim(22.0, 9500.0)
    axes[1].set_ylim(420.0, 1560.0)
    axes[1].set_xlabel("End-to-End Train Time Median (ms, log scale)")
    axes[1].set_ylabel("Serialized Full Pipeline Size (KB)")
    axes[1].set_title("Training Time vs. Serialized Pipeline Size", fontsize=10.8, fontweight="bold")
    fig.suptitle(
        "P10 (v2 Corrected): Sealed-Test Statistical Uncertainty & Deployment Efficiency",
        fontsize=13.0,
        fontweight="bold",
        y=1.01,
    )
    fig.text(
        0.5,
        -0.02,
        "Note: v2 widens left-panel x-axis to [0.28, 0.88] (min ci_low_95 = 0.3328 for dnn_adam_l2; max ci_high_95 = 0.7909 for dnn_compact_mbgd_es). "
        "All 5 paired bootstrap 95% CIs cross zero.",
        ha="center",
        fontsize=8.2,
        color="#444444",
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "p10_test_bootstrap_and_efficiency_v2.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print("P11 v2 P10 figures regenerated and reconciliation audit saved.")
    print(f"Total wrong seed-42 predictions across 6 principal models: {total_wrong_s42}/{n_slots}")
    print(f"Headline overall: {audit['headline_rankings_verified']['highest_overall_test_model']} = {audit['headline_rankings_verified']['highest_overall_test_macro_f1']:.4f}")
    print(f"Headline principal: {audit['headline_rankings_verified']['highest_principal_candidate']} = {audit['headline_rankings_verified']['highest_principal_macro_f1']:.4f}")
    print(f"Headline scratch DNN: {audit['headline_rankings_verified']['highest_scratch_dnn']} = {audit['headline_rankings_verified']['highest_scratch_dnn_macro_f1']:.4f} +/- {audit['headline_rankings_verified']['highest_scratch_dnn_macro_f1_sd']:.4f}")


if __name__ == "__main__":
    main()
