"""P10: Post-evaluation metrics, bootstrap, error analysis, and plots from persisted predictions.

STRICTLY reads ONLY saved prediction JSONs (ZERO retraining, ZERO model imports,
ZERO re-evaluation on data/splits/test_SEALED.csv).
"""

from __future__ import annotations

import json
import sys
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
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

ROOT = Path(__file__).resolve().parents[2]
TAB_DIR = ROOT / "results/tables"
FIG_DIR = ROOT / "results/figures"

CLASSES = ["Admission", "Fees", "Examination", "Hostel", "Placement"]
REPS = ["gurmukhi", "romanized", "code_mixed"]
NUM_CLASSES = 5
BOOTSTRAP_B = 2000


def compute_consistency(meta: dict, preds: np.ndarray) -> dict:
    df = pd.DataFrame({
        "group_id": meta["group_id"],
        "intent": meta["intent"],
        "rep": meta["linguistic_representation"],
        "y_true": meta["y_true"],
        "y_pred": preds,
    })
    n_g = all3_c = all3_i = part = dis = 0
    pw = {"gur_rom": 0, "gur_cm": 0, "rom_cm": 0}
    per_intent = {c: {"n": 0, "all3_corr": 0, "all3_incorr": 0, "partial": 0, "all_dis": 0} for c in CLASSES}
    for _, grp in df.groupby("group_id"):
        by_rep = {r["rep"]: int(r["y_pred"]) for _, r in grp.iterrows()}
        yt = int(grp["y_true"].iloc[0])
        inm = str(grp["intent"].iloc[0])
        pg, pr, pc = by_rep["gurmukhi"], by_rep["romanized"], by_rep["code_mixed"]
        uniq = len({pg, pr, pc})
        n_g += 1
        per_intent[inm]["n"] += 1
        if pg == pr: pw["gur_rom"] += 1
        if pg == pc: pw["gur_cm"] += 1
        if pr == pc: pw["rom_cm"] += 1
        if uniq == 1:
            if pg == yt:
                all3_c += 1; per_intent[inm]["all3_corr"] += 1
            else:
                all3_i += 1; per_intent[inm]["all3_incorr"] += 1
        elif uniq == 2:
            part += 1; per_intent[inm]["partial"] += 1
        else:
            dis += 1; per_intent[inm]["all_dis"] += 1
    return {
        "n_groups": n_g,
        "overall_consistency_rate": round((all3_c + all3_i) / n_g, 4),
        "all_three_correct_rate": round(all3_c / n_g, 4),
        "consistent_incorrect_rate": round(all3_i / n_g, 4),
        "partial_agreement_rate": round(part / n_g, 4),
        "all_disagree_rate": round(dis / n_g, 4),
        "agree_gur_rom": round(pw["gur_rom"] / n_g, 4),
        "agree_gur_cm": round(pw["gur_cm"] / n_g, 4),
        "agree_rom_cm": round(pw["rom_cm"] / n_g, 4),
        "per_intent": per_intent,
    }


def group_bootstrap(meta: dict, preds_map: dict[str, np.ndarray], pairs: list[tuple[str, str]], n_boot: int = BOOTSTRAP_B, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    gids = sorted(set(meta["group_id"]))
    g_arr = np.array(meta["group_id"])
    y_true = np.array(meta["y_true"], dtype=np.int64)
    g_idx = {g: np.where(g_arr == g)[0] for g in gids}
    labels = list(range(NUM_CLASSES))

    boot = {k: np.empty(n_boot, dtype=np.float64) for k in preds_map}
    for b in range(n_boot):
        drawn = rng.choice(gids, size=len(gids), replace=True)
        idx = np.concatenate([g_idx[g] for g in drawn])
        yt_b = y_true[idx]
        for k, p in preds_map.items():
            boot[k][b] = f1_score(yt_b, p[idx], average="macro", labels=labels, zero_division=0)

    single = {}
    for k, arr in boot.items():
        pt = float(f1_score(y_true, preds_map[k], average="macro", labels=labels, zero_division=0))
        lo, hi = np.percentile(arr, [2.5, 97.5])
        single[k] = {"point_macro_f1": round(pt, 4), "ci_low_95": round(float(lo), 4), "ci_high_95": round(float(hi), 4)}
    paired = {}
    for a, b in pairs:
        diff = boot[a] - boot[b]
        pt = float(single[a]["point_macro_f1"] - single[b]["point_macro_f1"])
        lo, hi = np.percentile(diff, [2.5, 97.5])
        paired[f"{a}__minus__{b}"] = {"point_delta": round(pt, 4), "ci_low_95": round(float(lo), 4), "ci_high_95": round(float(hi), 4), "crosses_zero": bool(lo <= 0.0 <= hi)}
    return {"n_boot": n_boot, "n_groups": len(gids), "single_model_ci": single, "paired_deltas": paired}


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    raw = json.loads((TAB_DIR / "p10_test_predictions_raw.json").read_text(encoding="utf-8"))
    timing_df = pd.read_csv(TAB_DIR / "p10_test_timing_and_sizes.json") if False else pd.DataFrame(json.loads((TAB_DIR / "p10_test_timing_and_sizes.json").read_text(encoding="utf-8")))
    tb = json.loads((TAB_DIR / "p10_test_transfer_and_budget.json").read_text(encoding="utf-8"))

    meta = raw["test_meta"]
    y_true = np.array(meta["y_true"], dtype=np.int64)
    reps = np.array(meta["linguistic_representation"])
    y_bin = label_binarize(y_true, classes=list(range(NUM_CLASSES)))

    # 1. Final test metrics across all 13 models
    metric_rows = []
    classwise_rows = []
    cons_rows = []
    cons_intent_rows = []
    preds_s42_principal = {}
    scores_s42_principal = {}

    for mid, mdata in raw["models"].items():
        seeds = mdata["seeds"]
        accs, m_p, m_r, m_f1, w_p, w_r, w_f1, aucs = [], [], [], [], [], [], [], []
        rep_acc = {r: [] for r in REPS}
        rep_f1 = {r: [] for r in REPS}
        seed_cons = []

        for s in seeds:
            sd = mdata["per_seed"][str(s)]
            yp = np.array(sd["y_pred"], dtype=np.int64)
            sc = np.array(sd["scores"], dtype=np.float64)
            accs.append(float(accuracy_score(y_true, yp)))
            m_p.append(float(precision_score(y_true, yp, average="macro", zero_division=0)))
            m_r.append(float(recall_score(y_true, yp, average="macro", zero_division=0)))
            m_f1.append(float(f1_score(y_true, yp, average="macro", zero_division=0)))
            w_p.append(float(precision_score(y_true, yp, average="weighted", zero_division=0)))
            w_r.append(float(recall_score(y_true, yp, average="weighted", zero_division=0)))
            w_f1.append(float(f1_score(y_true, yp, average="weighted", zero_division=0)))
            aucs.append(float(roc_auc_score(y_bin, sc, average="macro")))
            for rep in REPS:
                mask = reps == rep
                rep_acc[rep].append(float(accuracy_score(y_true[mask], yp[mask])))
                rep_f1[rep].append(float(f1_score(y_true[mask], yp[mask], average="macro", labels=list(range(NUM_CLASSES)), zero_division=0)))
            if mdata["is_principal"]:
                seed_cons.append(compute_consistency(meta, yp))
                if s == seeds[0]:
                    preds_s42_principal[mid] = yp
                    scores_s42_principal[mid] = sc

        trow = timing_df[timing_df["model_id"] == mid].iloc[0]
        metric_rows.append({
            "model_id": mid,
            "label": mdata["label"],
            "family": mdata["family"],
            "is_principal": mdata["is_principal"],
            "n_seeds": len(seeds),
            "accuracy_mean": round(float(np.mean(accs)), 4),
            "accuracy_sd": round(float(np.std(accs)), 4),
            "macro_precision_mean": round(float(np.mean(m_p)), 4),
            "macro_recall_mean": round(float(np.mean(m_r)), 4),
            "macro_f1_mean": round(float(np.mean(m_f1)), 4),
            "macro_f1_sd": round(float(np.std(m_f1)), 4),
            "weighted_precision_mean": round(float(np.mean(w_p)), 4),
            "weighted_recall_mean": round(float(np.mean(w_r)), 4),
            "weighted_f1_mean": round(float(np.mean(w_f1)), 4),
            "roc_auc_ovr_mean": round(float(np.mean(aucs)), 4),
            "gur_acc": round(float(np.mean(rep_acc["gurmukhi"])), 4),
            "gur_f1": round(float(np.mean(rep_f1["gurmukhi"])), 4),
            "rom_acc": round(float(np.mean(rep_acc["romanized"])), 4),
            "rom_f1": round(float(np.mean(rep_f1["romanized"])), 4),
            "cm_acc": round(float(np.mean(rep_acc["code_mixed"])), 4),
            "cm_f1": round(float(np.mean(rep_f1["code_mixed"])), 4),
            "parameter_count": trow["parameter_count"],
            "serialized_model_kb": trow["serialized_model_kb"],
            "serialized_full_kb": trow["serialized_full_kb"],
            "e2e_train_ms_median": trow["e2e_train_ms_median"],
            "model_train_ms_median": trow["model_train_ms_median"],
            "e2e_infer_ms_median": trow["e2e_infer_ms_median"],
            "model_infer_ms_median": trow["model_infer_ms_median"],
        })

        if mdata["is_principal"]:
            yp42 = preds_s42_principal[mid]
            rep_d = classification_report(y_true, yp42, target_names=CLASSES, output_dict=True, zero_division=0)
            for cname in CLASSES:
                classwise_rows.append({"model_id": mid, "intent": cname, **rep_d[cname]})
            cons_rows.append({
                "model_id": mid,
                "n_groups": seed_cons[0]["n_groups"],
                "overall_consistency_rate": round(float(np.mean([c["overall_consistency_rate"] for c in seed_cons])), 4),
                "all_three_correct_rate": round(float(np.mean([c["all_three_correct_rate"] for c in seed_cons])), 4),
                "consistent_incorrect_rate": round(float(np.mean([c["consistent_incorrect_rate"] for c in seed_cons])), 4),
                "partial_agreement_rate": round(float(np.mean([c["partial_agreement_rate"] for c in seed_cons])), 4),
                "all_disagree_rate": round(float(np.mean([c["all_disagree_rate"] for c in seed_cons])), 4),
                "agree_gur_rom": round(float(np.mean([c["agree_gur_rom"] for c in seed_cons])), 4),
                "agree_gur_cm": round(float(np.mean([c["agree_gur_cm"] for c in seed_cons])), 4),
                "agree_rom_cm": round(float(np.mean([c["agree_rom_cm"] for c in seed_cons])), 4),
            })
            for inm, d in seed_cons[0]["per_intent"].items():
                cons_intent_rows.append({"model_id": mid, "intent": inm, **d})

    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(TAB_DIR / "p10_final_test_metrics.csv", index=False, encoding="utf-8")
    (TAB_DIR / "p10_final_test_metrics.json").write_text(json.dumps(metric_rows, indent=2), encoding="utf-8")
    pd.DataFrame(classwise_rows).to_csv(TAB_DIR / "p10_classwise_report.csv", index=False, encoding="utf-8")
    cons_df = pd.DataFrame(cons_rows)
    cons_df.to_csv(TAB_DIR / "p10_semantic_consistency_test.csv", index=False, encoding="utf-8")
    (TAB_DIR / "p10_semantic_consistency_test.json").write_text(json.dumps(cons_rows, indent=2), encoding="utf-8")
    pd.DataFrame(cons_intent_rows).to_csv(TAB_DIR / "p10_semantic_consistency_per_intent_test.csv", index=False, encoding="utf-8")

    # 2. Val vs Test comparison
    p4_best = pd.read_csv(TAB_DIR / "p4_ml_best_per_model.csv").set_index("model")
    p6_sum = pd.read_csv(TAB_DIR / "p6_optimizer_summary.csv").set_index("opt_id")
    p9_eff = pd.read_csv(TAB_DIR / "p9_comparative_efficiency_and_bootstrap.csv").set_index("model_id")
    val_map = {
        "ml_naive_bayes": (float(p4_best.loc["Naive Bayes", "val_macro_f1"]), float(p4_best.loc["Naive Bayes", "val_accuracy"])),
        "ml_linear_svm": (float(p4_best.loc["Linear SVM", "val_macro_f1"]), float(p4_best.loc["Linear SVM", "val_accuracy"])),
        "ml_logistic_regression": (float(p4_best.loc["Logistic Regression", "val_macro_f1"]), float(p4_best.loc["Logistic Regression", "val_accuracy"])),
        "ml_knn": (float(p4_best.loc["KNN", "val_macro_f1"]), float(p4_best.loc["KNN", "val_accuracy"])),
        "ml_decision_tree": (float(p4_best.loc["Decision Tree", "val_macro_f1"]), float(p4_best.loc["Decision Tree", "val_accuracy"])),
        "ml_random_forest": (float(p4_best.loc["Random Forest", "val_macro_f1"]), float(p4_best.loc["Random Forest", "val_accuracy"])),
        "dnn_adam_unreg": (float(p9_eff.loc["dnn_adam_unreg", "val_f1_seed_mean"]), 0.7768),
        "dnn_adam_l2": (float(p9_eff.loc["dnn_adam_l2", "val_f1_seed_mean"]), 0.7507),
        "dnn_compact_mbgd_es": (float(p9_eff.loc["dnn_compact_mbgd_es", "val_f1_seed_mean"]), 0.7362),
        "dnn_p6_mbgd_stable": (float(p6_sum.loc["mbgd_stable", "val_macro_f1_mean"]), float(p6_sum.loc["mbgd_stable", "val_acc_mean"])),
        "dnn_p6_momentum": (float(p6_sum.loc["momentum", "val_macro_f1_mean"]), float(p6_sum.loc["momentum", "val_acc_mean"])),
        "dnn_p6_rmsprop": (float(p6_sum.loc["rmsprop", "val_macro_f1_mean"]), float(p6_sum.loc["rmsprop", "val_acc_mean"])),
        "dnn_p6_adam": (float(p6_sum.loc["adam", "val_macro_f1_mean"]), float(p6_sum.loc["adam", "val_acc_mean"])),
    }
    vt_rows = []
    for _, r in metrics_df.iterrows():
        vf1, vacc = val_map[r["model_id"]]
        vt_rows.append({
            "model_id": r["model_id"], "family": r["family"],
            "val_macro_f1": round(vf1, 4), "test_macro_f1": r["macro_f1_mean"],
            "delta_test_minus_val_f1": round(r["macro_f1_mean"] - vf1, 4),
            "val_acc": round(vacc, 4), "test_acc": r["accuracy_mean"],
        })
    vt_df = pd.DataFrame(vt_rows)
    vt_df.to_csv(TAB_DIR / "p10_val_vs_test_comparison.csv", index=False, encoding="utf-8")

    # 3. Paired group bootstrap on 22 test groups
    pairs = [
        ("dnn_adam_unreg", "ml_naive_bayes"),
        ("dnn_adam_unreg", "ml_linear_svm"),
        ("dnn_adam_l2", "ml_linear_svm"),
        ("dnn_compact_mbgd_es", "ml_naive_bayes"),
        ("dnn_adam_unreg", "dnn_compact_mbgd_es"),
    ]
    boot_info = group_bootstrap(meta, preds_s42_principal, pairs, n_boot=BOOTSTRAP_B, seed=42)
    (TAB_DIR / "p10_paired_bootstrap_test.json").write_text(json.dumps(boot_info, indent=2), encoding="utf-8")

    # 4. Error analysis across the 6 principal candidates (seed 42)
    err_rows = []
    conf_pairs: dict[str, int] = {}
    p_ids = list(preds_s42_principal.keys())
    for i in range(len(y_true)):
        wrong_by = [m for m in p_ids if int(preds_s42_principal[m][i]) != int(y_true[i])]
        if wrong_by:
            pred_labels = {m: CLASSES[int(preds_s42_principal[m][i])] for m in p_ids}
            for m in wrong_by:
                key = f"{meta['intent'][i]} -> {pred_labels[m]}"
                conf_pairs[key] = conf_pairs.get(key, 0) + 1
            err_rows.append({
                "sample_id": meta["sample_id"][i],
                "group_id": meta["group_id"][i],
                "representation": meta["linguistic_representation"][i],
                "true_intent": meta["intent"][i],
                "n_principal_wrong": len(wrong_by),
                "wrong_models": ";".join(wrong_by),
                "text": meta["text"][i],
            })
    err_df = pd.DataFrame(err_rows).sort_values(["n_principal_wrong", "group_id"], ascending=[False, True])
    err_df.to_csv(TAB_DIR / "p10_error_analysis_test.csv", index=False, encoding="utf-8")
    top_confs = sorted(conf_pairs.items(), key=lambda x: x[1], reverse=True)[:10]
    (TAB_DIR / "p10_error_analysis_test.json").write_text(
        json.dumps({
            "n_total_test_utterances": int(len(y_true)),
            "n_misclassified_by_any_principal": int(len(err_df)),
            "n_consensus_hard_ge4_wrong": int((err_df["n_principal_wrong"] >= 4).sum()) if len(err_df) else 0,
            "errors_by_rep": err_df["representation"].value_counts().to_dict() if len(err_df) else {},
            "errors_by_intent": err_df["true_intent"].value_counts().to_dict() if len(err_df) else {},
            "top_confusion_pairs": [{"pair": k, "count": v} for k, v in top_confs],
        }, indent=2),
        encoding="utf-8",
    )

    # 5. Sealed-test transfer & equal-budget summaries
    y_te_all = np.array(tb["y_true_all"], dtype=np.int64)
    tr_df_raw = pd.DataFrame(tb["transfer_rows"])
    tr_sum = []
    for (vec_name, mid, src_rep, tgt_rep), grp in tr_df_raw.groupby(["vectorizer", "model_id", "source_rep", "target_rep"]):
        f1s = [f1_score(r["y_true"], r["y_pred"], average="macro", labels=list(range(NUM_CLASSES)), zero_division=0) for _, r in grp.iterrows()]
        accs = [accuracy_score(r["y_true"], r["y_pred"]) for _, r in grp.iterrows()]
        tr_sum.append({
            "vectorizer": vec_name, "model_id": mid, "source_rep": src_rep, "target_rep": tgt_rep,
            "all_zero_rate": float(grp["all_zero_vector_rate"].iloc[0]),
            "test_acc_mean": round(float(np.mean(accs)), 4),
            "test_macro_f1_mean": round(float(np.mean(f1s)), 4),
        })
    tr_sum_df = pd.DataFrame(tr_sum)
    # Compact family-level summary
    t_agg = []
    for (vec_name, mid), grp in tr_sum_df.groupby(["vectorizer", "model_id"]):
        diag = grp[grp["source_rep"] == grp["target_rep"]]["test_macro_f1_mean"].mean()
        cross_s = grp[((grp["source_rep"] == "gurmukhi") & (grp["target_rep"] != "gurmukhi")) | ((grp["source_rep"] != "gurmukhi") & (grp["target_rep"] == "gurmukhi"))]
        same_s = grp[((grp["source_rep"] == "romanized") & (grp["target_rep"] == "code_mixed")) | ((grp["source_rep"] == "code_mixed") & (grp["target_rep"] == "romanized"))]
        t_agg.append({
            "vectorizer": vec_name, "model_id": mid,
            "in_rep_f1": round(float(diag), 4),
            "same_script_cross_f1": round(float(same_s["test_macro_f1_mean"].mean()), 4),
            "cross_script_f1": round(float(cross_s["test_macro_f1_mean"].mean()), 4),
            "cross_script_zero_vec": round(float(cross_s["all_zero_rate"].mean()), 4),
        })
    t_agg_df = pd.DataFrame(t_agg)
    t_agg_df.to_csv(TAB_DIR / "p10_test_transfer_summary.csv", index=False, encoding="utf-8")

    eq_raw = pd.DataFrame(tb["equal_budget_rows"])
    eq_sum = []
    for (reg, mid), grp in eq_raw.groupby(["regime", "model_id"]):
        f1s = [f1_score(y_te_all, r["y_pred"], average="macro", labels=list(range(NUM_CLASSES)), zero_division=0) for _, r in grp.iterrows()]
        eq_sum.append({"regime": reg, "model_id": mid, "test_macro_f1_mean": round(float(np.mean(f1s)), 4), "test_macro_f1_std": round(float(np.std(f1s)), 4), "human_pct_mean": round(float(grp["human_pct"].mean()), 2)})
    # Add single-rep avg overall test F1 under char_tfidf
    for mid, grp in tr_df_raw[tr_df_raw["vectorizer"] == "char_tfidf"].groupby("model_id"):
        ov_f1s = [f1_score(y_te_all, r["overall_y_pred"], average="macro", labels=list(range(NUM_CLASSES)), zero_division=0) for _, r in grp[grp["target_rep"] == "gurmukhi"].iterrows()]
        eq_sum.append({"regime": "single_rep_105u", "model_id": mid, "test_macro_f1_mean": round(float(np.mean(ov_f1s)), 4), "test_macro_f1_std": 0.0, "human_pct_mean": 72.38})
    eq_sum_df = pd.DataFrame(eq_sum)
    eq_sum_df.to_csv(TAB_DIR / "p10_test_equal_budget_summary.csv", index=False, encoding="utf-8")

    # ------------------------------------------------------------------
    # 6. Figures (all read strictly from saved predictions/summaries)
    # ------------------------------------------------------------------
    sns.set_theme(style="whitegrid")

    # Fig 1: ML vs DNN Performance (Val vs Sealed Test across all 13 models)
    fig, ax = plt.subplots(figsize=(15.5, 5.8))
    x = np.arange(len(vt_df))
    w = 0.36
    ax.bar(x - w / 2, vt_df["val_macro_f1"], w, label="Validation Macro-F1 (n=69, Frozen)", color="#4C72B0", alpha=0.88)
    ax.bar(x + w / 2, vt_df["test_macro_f1"], w, yerr=metrics_df["macro_f1_sd"], capsize=3, label="Sealed Test Macro-F1 (n=66, 5-Seed SD)", color="#55A868", alpha=0.92)
    ax.set_xticks(x)
    ax.set_xticklabels(vt_df["model_id"], rotation=28, ha="right", fontsize=8.4)
    ax.set_ylim(0.0, 0.96)
    ax.set_ylabel("Macro-F1 Score")
    ax.set_title("P10 (Task 9): Validation vs. Sealed-Test Macro-F1 — All Six ML Models & Seven Pure NumPy DNNs", fontsize=12.5, fontweight="bold")
    ax.legend(frameon=True, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "p10_ml_vs_dnn_test_comparison.png", dpi=150)
    plt.close(fig)

    # Fig 2: 2x3 Confusion Matrices on test_SEALED.csv
    short_lbl = ["Adm", "Fees", "Exam", "Host", "Plac"]
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.6))
    for ax, mid in zip(axes.ravel(), p_ids):
        yp = preds_s42_principal[mid]
        cm = confusion_matrix(y_true, yp, labels=list(range(NUM_CLASSES)))
        mrow = metrics_df[metrics_df["model_id"] == mid].iloc[0]
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, xticklabels=short_lbl, yticklabels=short_lbl, ax=ax)
        ax.set_title(f"{mid}\nTest Acc={mrow['accuracy_mean']:.3f} | Macro-F1={mrow['macro_f1_mean']:.3f}", fontsize=10.0, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
    fig.suptitle("P10: Sealed-Test Confusion Matrices (6 Principal Candidates, n=66, Seed 42 for DNNs)", fontsize=13.0, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "p10_test_confusion_matrices.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Fig 3: Macro-Average OvR ROC Curves
    fig, ax = plt.subplots(figsize=(8.4, 6.2))
    fpr_grid = np.linspace(0, 1, 200)
    for mid in p_ids:
        sc = scores_s42_principal[mid]
        tprs = []
        for c in range(NUM_CLASSES):
            fpr, tpr, _ = roc_curve(y_bin[:, c], sc[:, c])
            tprs.append(np.interp(fpr_grid, fpr, tpr))
        mean_tpr = np.mean(tprs, axis=0)
        mean_tpr[0], mean_tpr[-1] = 0.0, 1.0
        macro_auc = auc(fpr_grid, mean_tpr)
        ax.plot(fpr_grid, mean_tpr, linewidth=2.0, label=f"{mid} (macro AUC={macro_auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, alpha=0.6, label="Chance (AUC=0.500)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("P10: Macro-Average OvR ROC Curves on Sealed Test Set (n=66)", fontsize=12.0, fontweight="bold")
    ax.legend(fontsize=8.8, loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "p10_test_roc_curves.png", dpi=150)
    plt.close(fig)

    # Fig 4: Per-Representation F1 & Triplet Consistency
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.4))
    p_met = metrics_df[metrics_df["is_principal"]].copy()
    rep_melt = p_met.melt(id_vars="model_id", value_vars=["gur_f1", "rom_f1", "cm_f1"], var_name="rep", value_name="f1")
    rep_melt["rep"] = rep_melt["rep"].map({"gur_f1": "Gurmukhi", "rom_f1": "Romanized", "cm_f1": "Code-Mixed"})
    sns.barplot(data=rep_melt, x="model_id", y="f1", hue="rep", ax=axes[0], palette="Set2")
    axes[0].set_ylim(0.0, 1.0)
    axes[0].tick_params(axis="x", rotation=22)
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Sealed-Test Macro-F1 (22 utt./rep)")
    axes[0].set_title("Per-Representation Performance on Sealed Test", fontsize=11.0, fontweight="bold")
    axes[0].legend(title="Representation", frameon=True)

    xc = np.arange(len(cons_df))
    cc = cons_df["all_three_correct_rate"].to_numpy()
    ci = cons_df["consistent_incorrect_rate"].to_numpy()
    cp = cons_df["partial_agreement_rate"].to_numpy()
    cd = cons_df["all_disagree_rate"].to_numpy()
    axes[1].bar(xc, cc, label="All-3 Correct", color="#55A868")
    axes[1].bar(xc, ci, bottom=cc, label="Consistent Incorrect", color="#C44E52")
    axes[1].bar(xc, cp, bottom=cc + ci, label="Partial (2-of-3)", color="#DD8452")
    axes[1].bar(xc, cd, bottom=cc + ci + cp, label="All-3 Disagree", color="#8C8C8C")
    axes[1].set_xticks(xc)
    axes[1].set_xticklabels(cons_df["model_id"], rotation=22, ha="right", fontsize=8.4)
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_ylabel("Fraction of Test Triplets (n=22 groups)")
    axes[1].set_title("Semantic Consistency on Sealed Test Triplets", fontsize=11.0, fontweight="bold")
    axes[1].legend(fontsize=8.0, loc="lower left", frameon=True)
    fig.suptitle("P10: Representation Robustness & Semantic Prediction Consistency (Sealed Test)", fontsize=13.0, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "p10_test_per_rep_and_consistency.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Fig 5: Sealed-Test Transfer & Equal-Budget Verification
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.4))
    tc = t_agg_df[t_agg_df["vectorizer"] == "char_tfidf"].melt(id_vars="model_id", value_vars=["in_rep_f1", "same_script_cross_f1", "cross_script_f1"], var_name="regime", value_name="f1")
    tc["regime"] = tc["regime"].map({"in_rep_f1": "In-Rep", "same_script_cross_f1": "Same-Script Cross", "cross_script_f1": "Cross-Script (96-100% 0-vec)"})
    sns.barplot(data=tc, x="model_id", y="f1", hue="regime", ax=axes[0], palette="muted")
    axes[0].set_ylim(0.0, 0.92)
    axes[0].tick_params(axis="x", rotation=22)
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Sealed-Test Macro-F1")
    axes[0].set_title("RQ1: Cross-Rep Transfer Collapse (char_tfidf)", fontsize=11.0, fontweight="bold")
    axes[0].legend(fontsize=8.0, frameon=True)

    reg_ord = ["single_rep_105u", "mixed_105_35groups", "mixed_105_1per_group", "mixed_315_all"]
    reg_lbl = {"single_rep_105u": "Single-Rep (105u)", "mixed_105_35groups": "Parallel (105u/35g)", "mixed_105_1per_group": "Diverse (105u/105g)", "mixed_315_all": "Full (315u/105g)"}
    eq_p = eq_sum_df.copy()
    eq_p["reg_lbl"] = eq_p["regime"].map(reg_lbl)
    sns.barplot(data=eq_p, x="model_id", y="test_macro_f1_mean", hue="reg_lbl", hue_order=[reg_lbl[r] for r in reg_ord], ax=axes[1], palette="Set2")
    axes[1].set_ylim(0.0, 0.92)
    axes[1].tick_params(axis="x", rotation=22)
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Overall Sealed-Test Macro-F1 (n=66)")
    axes[1].set_title("RQ3: Equal-Budget Mixed Training (char_tfidf)", fontsize=11.0, fontweight="bold")
    axes[1].legend(fontsize=7.8, loc="upper left", frameon=True)
    fig.suptitle("P10: Sealed-Test Replication of RQ1-RQ3 Robustness Findings", fontsize=13.0, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "p10_test_transfer_and_equal_budget.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Fig 6: 22-Group Bootstrap CIs & Efficiency
    fig, axes = plt.subplots(1, 2, figsize=(16.0, 5.5))
    y_pos = np.arange(len(p_met))
    pts, lo_e, hi_e = [], [], []
    for _, r in p_met.iterrows():
        bi = boot_info["single_model_ci"][r["model_id"]]
        pts.append(bi["point_macro_f1"])
        lo_e.append(max(0.0, bi["point_macro_f1"] - bi["ci_low_95"]))
        hi_e.append(max(0.0, bi["ci_high_95"] - bi["point_macro_f1"]))
    axes[0].errorbar(pts, y_pos, xerr=[lo_e, hi_e], fmt="o", markersize=8, capsize=4, color="#1f77b4", ecolor="#333333", elinewidth=1.6)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([f"{r['model_id']}\n(seed SD={r['macro_f1_sd']:.3f})" for _, r in p_met.iterrows()], fontsize=8.4)
    axes[0].set_xlim(0.45, 0.98)
    axes[0].set_xlabel("Sealed-Test Macro-F1 with 95% Group-Bootstrap CI (B=2000, n=22 groups)")
    axes[0].set_title("Test Uncertainty (Seed SD Shown Separately)", fontsize=10.8, fontweight="bold")

    axes[1].scatter(p_met["e2e_train_ms_median"], p_met["serialized_full_kb"], s=180, color="#55A868", edgecolor="black", linewidth=0.8, zorder=3)
    offsets = {"ml_naive_bayes": (8, 8), "ml_linear_svm": (8, -14), "ml_logistic_regression": (8, 4), "dnn_compact_mbgd_es": (8, -4), "dnn_adam_unreg": (-108, -18), "dnn_adam_l2": (-92, 14)}
    for _, r in p_met.iterrows():
        mid = r["model_id"]
        dx, dy = offsets.get(mid, (6, 4))
        use_a = mid in ("dnn_adam_unreg", "dnn_adam_l2")
        axes[1].annotate(mid, (r["e2e_train_ms_median"], r["serialized_full_kb"]), xytext=(dx, dy), textcoords="offset points", fontsize=8.2, arrowprops={"arrowstyle": "->", "color": "#555555", "lw": 0.9} if use_a else None)
    axes[1].set_xscale("log")
    axes[1].set_xlim(22.0, 9500.0)
    axes[1].set_ylim(420.0, 1560.0)
    axes[1].set_xlabel("End-to-End Train Time Median (ms, log scale)")
    axes[1].set_ylabel("Serialized Full Pipeline Size (KB)")
    axes[1].set_title("Training Time vs. Serialized Pipeline Size", fontsize=10.8, fontweight="bold")
    fig.suptitle("P10: Sealed-Test Statistical Uncertainty & Deployment Efficiency", fontsize=13.0, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "p10_test_bootstrap_and_efficiency.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print("=== P10 FINAL SEALED-TEST RESULTS (ALL 13 FROZEN MODELS, n=66) ===")
    cols = ["model_id", "accuracy_mean", "macro_f1_mean", "macro_f1_sd", "weighted_f1_mean", "roc_auc_ovr_mean", "gur_f1", "rom_f1", "cm_f1"]
    print(metrics_df[cols].to_string(index=False))
    print("\n=== P10 SEMANTIC CONSISTENCY (22 TEST TRIPLETS) ===")
    print(cons_df[["model_id", "overall_consistency_rate", "all_three_correct_rate", "consistent_incorrect_rate", "partial_agreement_rate"]].to_string(index=False))


if __name__ == "__main__":
    main()
