# Phase Report: P3 (Feature Engineering) & P4 (Traditional Machine Learning)

**Date:** 2026-12-27  
**Project:** Beyond Accuracy: Linguistic Robustness and Generalization of Lightweight Intent Classifiers for Low-Resource Punjabi Conversational AI  
**Status:** `P3 & P4 COMPLETE — AWAITING AUTHORIZATION FOR P5 (SCRATCH NUMPY DNN)`  
**Sealed Test Set:** `data/splits/test_SEALED.csv` (`SHA-256: 706554b305143d5809663343789a475dc5afbaa6d811d4c3e92ddaaee97779af`) — **COMPLETELY UNTOUCHED**

---

## 1. Governance & Integrity Preconditions
- **Manifest Exception Recorded (`v1.8.1`):** `data/processed/expansion_100_rereview_G062_G126_v2.csv` is recorded as `Documented Exception — Filled In Place` (preserving original blank SHA-256 `834526d2c3e45066cd877d885db946b49703fe17da522a8df1ed793ca6ae89e1` in `historical_sha256`; current filled SHA-256 `e033fb9e9bfb3901442d48972be3e7e22b047dd33dc84d0042a45b7e1dac4e56`).
- **Zero-Leakage Protocol:** All vectorizers, feature selectors (`Chi2`, `Mutual Information`), and `TruncatedSVD` transformers were fit **strictly inside each training fold** of `StratifiedGroupKFold(n_splits=5)` grouped by `group_id` on `data/splits/train.csv` (`315` utterances, `105` groups). Validation (`data/splits/val.csv`: `69` utterances, `23` groups, **`100%` human-authored**) was used strictly for evaluation/reporting.
- **Naive Bayes Nonnegativity Guard:** `MultinomialNB` was evaluated strictly on nonnegative features (`none`, `chi2`, `mutual_info`). All `TruncatedSVD` runs were explicitly skipped and logged as `skipped_nonnegative_constraint` (`12` in P3, `1` in P4).
- **Linear SVM ROC-AUC (`DEC-PEND-02`):** Computed via macro OvR `roc_auc_score` directly on `LinearSVC.decision_function` continuous margins (no `predict_proba`).

---

## 2. P3 Results: Feature Selection & Dimensionality Reduction
- **Script:** `src/preprocessing/p3_feature_experiments.py` (`96` completed experiments, `12` skipped `NB+SVD` runs).
- **Tokenization:** Reused `normalize_text` and `WORD_PATTERN = r"(?u)\b[\w\u0A00-\u0A7F]+\b"` from `src/preprocessing/p2_features.py` so Gurmukhi combining marks stay intact.
- **MI Efficiency Note:** Fold-internal `mutual_info_classif` scores were computed once per `(vectorizer, fold)` strictly on training-fold indices (zero leakage). Continuous dense MI was used for `word_tfidf`, integer discrete MI for `*_bow`, and binary-presence discrete MI for high-dimensional sparse `char_tfidf` (`11,248` cols) for tractability.

| Best Regime (by 5-Fold Group CV) | Vectorizer | Regime | Probe Model | CV Macro-F1 | Val Acc | Val Macro-F1 |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| **Best Overall / Best Chi2** | `char_tfidf` | `chi2_k2000` | Linear SVM | **0.8417 ± 0.0402** | 0.7391 | 0.7319 |
| **Best Mutual Information** | `char_tfidf` | `mi_k1500` | Linear SVM | 0.8124 ± 0.0386 | 0.7391 | **0.7360** |
| **Best TruncatedSVD** | `char_tfidf` | `svd_200` | Linear SVM | 0.8188 ± 0.0445 | 0.6667 | 0.6697 |

- **Key Artifacts:** [p3_feature_comparison.csv](file:///c:/UCS551_Punjabi_Conversational_AI/results/tables/p3_feature_comparison.csv), [p3_feature_comparison.json](file:///c:/UCS551_Punjabi_Conversational_AI/results/tables/p3_feature_comparison.json), [p3_top_chi2_terms.json](file:///c:/UCS551_Punjabi_Conversational_AI/results/tables/p3_top_chi2_terms.json), [p3_feature_selection_dimred_comparison.png](file:///c:/UCS551_Punjabi_Conversational_AI/results/figures/p3_feature_selection_dimred_comparison.png).

---

## 3. P4 Part A Results: Six Approved Traditional ML Models (`val.csv`, `n=69`)
- **Script:** `src/models/p4_traditional_ml.py` (bounded `GridSearchCV` inside `Pipeline` with 5-fold `StratifiedGroupKFold`; `35` completed, `1` skipped `NB+SVD`).
- **Consistency Finding:** Every single model achieved its highest group-CV Macro-F1 on **`char_tfidf_chi2_k2000`**.

| Model | Best Config | Best Params | CV Macro-F1 | Val Acc | Val Macro-F1 | Val W-F1 | Val ROC-AUC (OvR) | Gur F1 | Rom F1 | CM F1 | Fit (s) | Infer (ms) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Linear SVM** | `char_tfidf_chi2_k2000` | `C=2.0` | **0.8536 ± 0.0243** | 0.7391 | 0.7296 | 0.7366 | 0.9157 | 0.7294 | 0.7354 | 0.7195 | 0.0453 | 6.055 |
| **Logistic Regression** | `char_tfidf_chi2_k2000` | `C=10.0` | 0.8392 ± 0.0364 | 0.7246 | 0.7168 | 0.7236 | 0.9314 | 0.7294 | 0.7354 | 0.6851 | 0.1480 | 6.383 |
| **KNN** | `char_tfidf_chi2_k2000` | `k=11, distance, cosine` | 0.8100 ± 0.0820 | 0.7391 | 0.7411 | 0.7431 | 0.8844 | 0.7249 | 0.7112 | 0.7869 | 0.0394 | 6.981 |
| **Random Forest** | `char_tfidf_chi2_k2000` | `n_est=200, depth=None` | 0.7930 ± 0.0363 | 0.6957 | 0.6898 | 0.6968 | 0.8882 | 0.7294 | 0.6910 | 0.6471 | 0.3736 | 22.328 |
| **Naive Bayes** *(Nonneg)* | `char_tfidf_chi2_k2000` | `alpha=0.1` | 0.7889 ± 0.0870 | **0.7681** | **0.7657** | **0.7731** | **0.9339** | 0.6907 | 0.7492 | **0.8669** | 0.0396 | 5.678 |
| **Decision Tree** | `char_tfidf_chi2_k2000` | `gini, depth=None` | 0.6974 ± 0.0303 | 0.6812 | 0.6686 | 0.6717 | 0.8041 | 0.5967 | 0.7264 | 0.6786 | 0.0494 | 5.804 |

- **Diagnostic Note (CV-to-Val Gap):** Linear SVM / Logistic Regression show an ~0.12 gap between 5-fold group CV on `train.csv` and `val.csv` (`100%` human-authored, `23` groups). Two plausible contributors are (i) small validation sample variance (`n=23` per representation) and (ii) domain/style shift from the `87` AI-assisted/edited pilot rows present exclusively in `train.csv` (`27.6%`). This remains an explicit limitation and must not be tuned away using test data.
- **Key Artifacts:** [p4_ml_best_per_model.csv](file:///c:/UCS551_Punjabi_Conversational_AI/results/tables/p4_ml_best_per_model.csv), [p4_ml_val_results.csv](file:///c:/UCS551_Punjabi_Conversational_AI/results/tables/p4_ml_val_results.csv), [p4_val_predictions.json](file:///c:/UCS551_Punjabi_Conversational_AI/results/tables/p4_val_predictions.json), [p4_ml_model_comparison.png](file:///c:/UCS551_Punjabi_Conversational_AI/results/figures/p4_ml_model_comparison.png), [p4_ml_val_confusion_matrices.png](file:///c:/UCS551_Punjabi_Conversational_AI/results/figures/p4_ml_val_confusion_matrices.png), [p4_ml_training_time.png](file:///c:/UCS551_Punjabi_Conversational_AI/results/figures/p4_ml_training_time.png).

---

## 4. P4 Part B Results: 3×3 Cross-Representation Transfer & Equal-Budget Mixed Training
- **Script:** `src/models/p4_transfer_and_equal_budget.py` (`108` transfer cells + `66` equal-budget/full runs across 5 fixed seeds `42–46`).

### 4.1 3×3 Single-Representation Transfer Matrix (Source-Only Vectorizer Fit, `n=105` Train)
| Vectorizer | Model | In-Rep Mean F1 | Same-Script Cross (`rom↔cm`) F1 | Cross-Script (`gur↔rom/cm`) F1 | Cross-Script 0-Vec % | Single-Rep Avg Overall Val F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `char_tfidf` | **Linear SVM** | **0.695** | 0.493 | 0.071 | 96.7% | 0.4340 |
| `char_tfidf` | **Logistic Regression** | 0.666 | **0.510** | 0.071 | 96.7% | 0.4226 |
| `char_tfidf` | **Naive Bayes** | 0.694 | 0.507 | 0.061 | 96.7% | **0.4403** |
| `char_tfidf` | **Random Forest** | 0.625 | 0.490 | 0.065 | 96.7% | 0.3989 |
| `char_tfidf` | **Decision Tree** | 0.613 | 0.392 | 0.071 | 96.7% | 0.3770 |
| `char_tfidf` | **KNN** | 0.573 | 0.428 | 0.059 | 96.7% | 0.3759 |
| `word_tfidf` | **Logistic Regression** | 0.6688 | 0.4581 | 0.0728 | 97.8% | 0.4181 |
| `word_tfidf` | **Linear SVM** | 0.6688 | 0.4825 | 0.0728 | 97.8% | 0.4159 |

- **Empirical Takeaway:** Cross-script transfer completely collapses (`96.7%–97.8%` all-zero feature vectors; Macro-F1 `0.059–0.073`). Even same-script cross-representation (`romanized ↔ code_mixed`) loses ~16–20 F1 points due to English lexical switching.

### 4.2 Equal-Budget Mixed-Representation Training (`n=105`, Exact `21`/Intent, `35`/Rep, 5 Seeds)
Full `train.csv` human-authored baseline: **`72.38%` (`228/315`)**.

| Model (`char_tfidf`) | Single-Rep Avg (`105u`) | Mixed 1-per-Group (`105u / 105g`) | Mixed Parallel (`105u / 35g`) | Full Mixed (`315u / 105g`) | Human % (`1-per-g` / `35g`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Linear SVM** | 0.4340 | **0.6327 ± 0.0440** | 0.5917 ± 0.0620 | 0.7091 | 71.0% / 73.0% |
| **Logistic Regression** | 0.4226 | **0.6279 ± 0.0434** | 0.5685 ± 0.0623 | 0.6658 | 71.0% / 73.0% |
| **Naive Bayes** | 0.4403 | **0.6173 ± 0.0141** | 0.5344 ± 0.0605 | 0.7120 | 71.0% / 73.0% |

- **Key Provenance & Budget Disclosure:** Across seeds `42–46`, `mixed_105_1per_group` averaged `71.0%` human-authored (range `65.71%–76.19%`; mean delta `-1.33%` vs. full train) and `mixed_105_35groups` averaged `73.0%` (range `69.52%–80.95%`; mean delta `+0.57%`). At the **exact same `105`-utterance budget**, mixed training improves overall validation Macro-F1 by **+18 to +20 points** over single-representation training, and **`105` diverse groups (1 rep/group)** beats **`35` parallel groups (3 reps/group)** by **+4.1 to +8.3 F1 points** across the top three models.
- **Key Artifacts:** [p4_transfer_matrix_val.csv](file:///c:/UCS551_Punjabi_Conversational_AI/results/tables/p4_transfer_matrix_val.csv), [p4_transfer_matrix_val.json](file:///c:/UCS551_Punjabi_Conversational_AI/results/tables/p4_transfer_matrix_val.json), [p4_equal_budget_val.csv](file:///c:/UCS551_Punjabi_Conversational_AI/results/tables/p4_equal_budget_val.csv), [p4_equal_budget_val.json](file:///c:/UCS551_Punjabi_Conversational_AI/results/tables/p4_equal_budget_val.json), [p4_transfer_matrix_heatmap.png](file:///c:/UCS551_Punjabi_Conversational_AI/results/figures/p4_transfer_matrix_heatmap.png), [p4_equal_budget_comparison.png](file:///c:/UCS551_Punjabi_Conversational_AI/results/figures/p4_equal_budget_comparison.png).

---

## 5. Verification & Regression Suite
- **Pytest:** `.\.venv\Scripts\python.exe -m pytest tests/ -v` → **`34 passed in 4.84s`** (all 27 prior tests + 7 new P3/P4 leakage, NB nonnegativity, transfer, equal-budget, and sealed-test checks).
- **Git State:** Zero files staged or committed (`git diff --cached --name-status` empty).

## 6. Next-Step Gate
**STOPPED after P4.** Awaiting explicit user authorization before proceeding to **P5 (Scratch NumPy-Only DNN Implementation)**.
