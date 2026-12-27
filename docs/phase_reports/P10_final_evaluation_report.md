# Phase Report: P10 — Final Sealed-Test Evaluation (UCS551 Task 9)

**Date:** 2026-12-27  
**Project:** Beyond Accuracy: Linguistic Robustness and Generalization of Lightweight Intent Classifiers for Low-Resource Punjabi Conversational AI  
**Status:** `P10 COMPLETE — TEST SET OFFICIALLY EVALUATED & PRESERVED — AWAITING AUTHORIZATION FOR P11`

---

## 1. Authorized Unsealing & Integrity Audit
- **Frozen Protocol:** [p10_frozen_evaluation_protocol.json](file:///c:/UCS551_Punjabi_Conversational_AI/configs/p10_frozen_evaluation_protocol.json) (`v1.0.0`).
- **Actual Unsealing Timestamp:** **`2026-12-27T19:34:07.481895+05:30`**.
- **Sealed Test Set:** `data/splits/test_SEALED.csv` (`66` utterances / `22` groups, **100% independently human-authored**, `0` AI-assisted rows).
- **Verified SHA-256 (Pre- & Post-Evaluation):** `706554b305143d5809663343789a475dc5afbaa6d811d4c3e92ddaaee97779af` (unchanged).
- **Leakage & Refit Flags:** `train_only_fit_verified = true`, `zero_group_overlap_verified = true`, `test_used_for_tuning = false`, `train_plus_val_refit = false`.
- **Preliminary Fix:** Regenerated [p9_efficiency_and_bootstrap_v2.png](file:///c:/UCS551_Punjabi_Conversational_AI/results/figures/p9_efficiency_and_bootstrap_v2.png) with non-overlapping Adam leader labels (original PNG preserved).
- **Persisted Raw Predictions:** [p10_test_predictions_raw.json](file:///c:/UCS551_Punjabi_Conversational_AI/results/tables/p10_test_predictions_raw.json) — all metrics, plots, bootstrap CIs, and error analyses were computed **strictly from persisted predictions** without retraining or re-evaluating test.

---

## 2. Complete Task 9 Sealed-Test Comparison (All 13 Frozen Models, `n=66`, `char_tfidf + chi2_k2000`)

| Model ID | Family | Principal | Acc (Mean ± SD) | Macro-F1 (Mean ± SD) | Weighted F1 | ROC-AUC (OvR) | Gur F1 | Rom F1 | CM F1 | Val F1 → Test F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ml_random_forest`** | Traditional ML | — | **0.6818** | **0.6710** | **0.6731** | 0.8560 | 0.5941 | **0.6610** | 0.7586 | 0.6898 → 0.6710 |
| **`ml_decision_tree`** | Traditional ML | — | 0.6667 | 0.6544 | 0.6596 | 0.7845 | 0.5962 | 0.5698 | **0.8000** | 0.6686 → 0.6544 |
| **`ml_logistic_regression`** | Traditional ML | Yes | 0.6515 | **0.6179** | 0.6248 | **0.8971** | 0.5969 | 0.5974 | 0.6586 | 0.7168 → 0.6179 |
| **`dnn_compact_mbgd_es`** | Scratch DNN | Yes | 0.6485 | **0.6173 ± 0.0181** | 0.6263 | 0.8963 | 0.6107 | 0.5969 | 0.6387 | 0.7353 → 0.6173 |
| `dnn_p6_momentum` | Scratch DNN | — | 0.6485 | 0.6135 ± 0.0283 | 0.6227 | 0.8937 | 0.6450 | 0.5842 | 0.6085 | 0.7322 → 0.6135 |
| **`dnn_adam_l2`** | Scratch DNN | Yes | 0.6424 | 0.6121 ± 0.0217 | 0.6198 | 0.8883 | 0.6035 | 0.5944 | 0.6373 | 0.7451 → 0.6121 |
| **`ml_linear_svm`** | Traditional ML | Yes | 0.6364 | 0.6062 | 0.6152 | 0.8837 | 0.6019 | 0.5650 | 0.6507 | 0.7296 → 0.6062 |
| `dnn_p6_adam` | Scratch DNN | — | 0.6364 | 0.5997 ± 0.0109 | 0.6085 | **0.8983** | 0.6691 | 0.5650 | 0.5741 | 0.7379 → 0.5997 |
| `ml_knn` | Traditional ML | — | 0.6212 | 0.5984 | 0.6085 | 0.8391 | 0.6730 | 0.6212 | 0.4978 | 0.7411 → 0.5984 |
| `dnn_p6_mbgd_stable` | Scratch DNN | — | 0.6364 | 0.5981 ± 0.0201 | 0.6072 | 0.8964 | 0.6253 | 0.5956 | 0.5679 | 0.7270 → 0.5981 |
| **`dnn_adam_unreg`** | Scratch DNN | Yes | 0.6242 | 0.5906 ± 0.0115 | 0.6002 | 0.8850 | 0.6186 | 0.5694 | 0.5865 | 0.7699 → 0.5906 |
| `dnn_p6_rmsprop` | Scratch DNN | — | 0.6273 | 0.5829 ± 0.0151 | 0.5927 | 0.8436 | **0.7055** | 0.5751 | 0.4610 | 0.7239 → 0.5829 |
| **`ml_naive_bayes`** | Traditional ML | Yes | 0.5909 | 0.5672 | 0.5776 | 0.8551 | 0.5764 | 0.5638 | 0.5695 | 0.7657 → 0.5672 |

### Key Generalization Findings
1. **CV Predicted Test Better Than Small-Sample `val`:** On the true unseen test set, **regularized and compact DNNs** (`dnn_compact_mbgd_es`: `0.6173`, `dnn_adam_l2`: `0.6121`) clearly outperformed unregularized `dnn_adam_unreg` (`0.5906`), reversing the small-sample `val.csv` ordering and matching **5-fold CV** (`l2_1e-2: 0.8285 > unreg: 0.7950`).
2. **Honest ML vs. DNN Comparison:** Among the 6 principal candidates, `ml_logistic_regression` (`0.6179`, AUC `0.8971`) and `dnn_compact_mbgd_es` (`0.6173`, AUC `0.8963`) are virtually tied. Across all 13 models, tree-based models (`ml_random_forest: 0.6710`, `ml_decision_tree: 0.6544`) scored highest on this 22-group test slice. All 5 paired 95% group-bootstrap CIs cross zero — **no claim of statistical significance is made**.

---

## 3. Semantic Consistency (`22` Test Triplets) & RQ1–RQ3 Replication
| Model | Overall Consist. | All-3 Correct | Consistent Incorr. | Partial (2-of-3) |
| :--- | :---: | :---: | :---: | :---: |
| **`ml_logistic_regression`** | **0.8182** | **0.5909** | 0.2273 | **0.0909** |
| **`dnn_compact_mbgd_es`** | 0.7909 | 0.5818 | 0.2091 | 0.1818 |
| **`dnn_adam_l2`** | 0.7909 | 0.5637 | 0.2273 | 0.1636 |
| `ml_linear_svm` | 0.7727 | 0.5455 | 0.2273 | 0.1818 |
| `dnn_adam_unreg` | 0.7364 | 0.5455 | **0.1909** | 0.2000 |
| `ml_naive_bayes` | 0.6818 | 0.4545 | 0.2273 | 0.2273 |

- **RQ1 (Cross-Script Collapse) REPLICATED on Sealed Test:** All 6 principal candidates collapse to `~0.06–0.07` Macro-F1 across Gurmukhi ↔ Latin (`96–100%` all-zero vectors).
- **RQ3 (Equal-Budget Mixed Training) REPLICATED on Sealed Test:** Exact monotonic ordering holds across all 6 principal candidates: **`Single-Rep (105u) < Parallel (105u/35g) < Diverse (105u/105g) < Full (315u/105g)`**.

---

## 4. Error Analysis & Bootstrap Uncertainty (`22` Test Groups)
- **Consensus-Hard Errors:** `28/66` test utterances were misclassified by `>=1` principal candidate, and **`25/28` were missed by `>=4/6` models** — showing consistent semantic-boundary errors rather than random noise.
- **Top Confusion Pairs:** `Examination → Hostel` (`38`), `Fees → Hostel` (`37`), `Fees → Admission` (`17`), `Examination → Admission` (`12`), `Admission → Examination` (`12`). Errors were evenly balanced across scripts (`code_mixed: 10`, `gurmukhi: 9`, `romanized: 9`), confirming the primary challenge is **domain lexical overlap** (e.g., `Fees` and `Examination` queries mentioning hostel/institutional terms).
- **Statistical Uncertainty (`B=2,000` group bootstrap, `n=22` groups):** 95% CI widths are `~0.33–0.41` (dwarfing DNN seed SD `0.011–0.028` by ~15–30×). All 5 paired `Δ Macro-F1` 95% CIs cross zero (e.g., `dnn_compact_mbgd_es − ml_naive_bayes = +0.0600 [-0.0574, +0.1624]`; `dnn_adam_unreg − ml_linear_svm = -0.0231 [-0.0685, +0.0232]`).

---

## 5. Verification & Artifacts
- **Pytest:** `.\.venv\Scripts\python.exe -m pytest tests/ -q` → **`69 passed`** (all prior 65 + 4 new P10 tests).
- **Key Tables:** [p10_final_test_metrics.csv](file:///c:/UCS551_Punjabi_Conversational_AI/results/tables/p10_final_test_metrics.csv), [p10_classwise_report.csv](file:///c:/UCS551_Punjabi_Conversational_AI/results/tables/p10_classwise_report.csv), [p10_val_vs_test_comparison.csv](file:///c:/UCS551_Punjabi_Conversational_AI/results/tables/p10_val_vs_test_comparison.csv), [p10_semantic_consistency_test.csv](file:///c:/UCS551_Punjabi_Conversational_AI/results/tables/p10_semantic_consistency_test.csv), [p10_paired_bootstrap_test.json](file:///c:/UCS551_Punjabi_Conversational_AI/results/tables/p10_paired_bootstrap_test.json), [p10_error_analysis_test.csv](file:///c:/UCS551_Punjabi_Conversational_AI/results/tables/p10_error_analysis_test.csv), [p10_evaluation_audit.json](file:///c:/UCS551_Punjabi_Conversational_AI/results/tables/p10_evaluation_audit.json).
- **Key Plots:** [p10_ml_vs_dnn_test_comparison.png](file:///c:/UCS551_Punjabi_Conversational_AI/results/figures/p10_ml_vs_dnn_test_comparison.png), [p10_test_confusion_matrices.png](file:///c:/UCS551_Punjabi_Conversational_AI/results/figures/p10_test_confusion_matrices.png), [p10_test_roc_curves.png](file:///c:/UCS551_Punjabi_Conversational_AI/results/figures/p10_test_roc_curves.png), [p10_test_per_rep_and_consistency.png](file:///c:/UCS551_Punjabi_Conversational_AI/results/figures/p10_test_per_rep_and_consistency.png), [p10_test_transfer_and_equal_budget.png](file:///c:/UCS551_Punjabi_Conversational_AI/results/figures/p10_test_transfer_and_equal_budget.png), [p10_test_bootstrap_and_efficiency.png](file:///c:/UCS551_Punjabi_Conversational_AI/results/figures/p10_test_bootstrap_and_efficiency.png).

## 6. Next-Step Gate
**STOPPED after P10.** No further optimization or test-driven experimentation permitted. Awaiting authorization for **P11 (Final Research Report, Notebooks & Submission ZIP Packaging)**.
