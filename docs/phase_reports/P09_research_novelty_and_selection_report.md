# Phase Report: P9 — Research Novelty Experiments & Pre-Test Model Selection

**Date:** 2026-12-27  
**Project:** Beyond Accuracy: Linguistic Robustness and Generalization of Lightweight Intent Classifiers for Low-Resource Punjabi Conversational AI  
**Status:** `P9 COMPLETE — MODELS FROZEN & P10 PROTOCOL READY — AWAITING AUTHORIZATION TO UNSEAL TEST SET`  
**Sealed Test Set:** `data/splits/test_SEALED.csv` (`SHA-256: 706554b305143d5809663343789a475dc5afbaa6d811d4c3e92ddaaee97779af`) — **COMPLETELY UNTOUCHED**

---

## 1. Preliminary Clarifications on P8 Findings
1. **Restored Checkpoint Epochs vs. Executed Epochs:** In P8 early-stopping runs (`patience=15`), training ran until `stopped_epoch` (e.g., `112.6` mean for `p7_best_cv`, `108.8` for `p7_compact_tradeoff`) and then **restored the exact weights** from `restored_epoch` (`97.6` and `93.8`). Thus, compute cost reflects `stopped_epoch` (901 / 870 updates), whereas evaluated predictions come from `restored_epoch`.
2. **Sparsity vs. Computational Compression:** `l1=1e-5` raised near-zero weight fraction (`|W| < 1e-4`) from `0.0021` to `0.0152` (`7.2×`). Because our pure NumPy `ScratchDNN` performs dense `float64` matrix multiplies, this sparsity **does not** automatically compress serialized size or accelerate inference without explicit sparse storage/pruning.
3. **CV vs. Validation Generalization Trade-Off:** Carving `~17` inner-monitor groups out of `84`-group outer CV folds dropped inner training to `~67` groups, explaining lower ES CV scores (`~0.75` vs `~0.83`). Meanwhile, `l2=1e-2` lifted `Adam` 5-fold CV by `+3.35` pts (`0.7950 → 0.8285`) and halved `||W||_F` (`21.92 → 10.97`), even though unregularized `Adam(1e-4)` achieved higher point Val Macro-F1 (`0.7699` vs `0.7451`) on the small 69-row `val.csv` slice.

---

## 2. RQ1 & RQ2 — 3×3 Cross-Representation Transfer (Source-Only Fit, `n=105` Train)
- Source vocabularies for `word_tfidf (1,2g)` are `1,390` (`gurmukhi`), `1,597` (`romanized`), and `1,419` (`code_mixed`) — all `< 2,000`, so `SafeSelectKBest` transparently clamped `effective_feature_dim = min(2000, source_vocab_raw)` without touching target data. `char_tfidf (3,5g)` exceeded `2,000` (`4,402 / 4,852 / 4,568`) and selected `2,000` features.

| Vectorizer | Model | Family | In-Rep F1 | Same-Script Cross (`rom↔cm`) | Cross-Script (`gur↔rom/cm`) | Cross-Script 0-Vec % | Single-Rep Avg Overall |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `word_tfidf` | `ml_linear_svm` | ML (P4) | 0.6688 | 0.4825 | 0.0728 | 97.8% | 0.4159 |
| `word_tfidf` | `ml_logistic_regression` | ML (P4) | 0.6688 | 0.4581 | 0.0728 | 97.8% | 0.4181 |
| `word_tfidf` | `ml_naive_bayes` | ML (P4) | 0.5958 | 0.3947 | 0.0604 | 97.8% | 0.3646 |
| `word_tfidf` | `dnn_compact_mbgd_es` | DNN (P9) | 0.6380 | 0.4529 | 0.0707 | 97.8% | 0.4015 |
| `word_tfidf` | `dnn_adam_l2` | DNN (P9) | 0.5695 | 0.4443 | 0.0722 | 97.8% | 0.3708 |
| `word_tfidf` | `dnn_adam_unreg` | DNN (P9) | 0.5603 | 0.4429 | 0.0716 | 97.8% | 0.3720 |
| `char_tfidf` | `ml_naive_bayes` | ML (P4) | 0.6943 | 0.5072 | 0.0609 | 96.7% | 0.4403 |
| `char_tfidf` | `ml_linear_svm` | ML (P4) | 0.6948 | 0.4932 | 0.0714 | 96.7% | 0.4340 |
| `char_tfidf` | `ml_logistic_regression` | ML (P4) | 0.6658 | 0.5102 | 0.0714 | 96.7% | 0.4226 |
| `char_tfidf` | **`dnn_adam_unreg`** | DNN (P9) | **0.7452** | 0.4404 | 0.0638 | 96.7% | 0.4412 |
| `char_tfidf` | `dnn_adam_l2` | DNN (P9) | 0.7378 | 0.4417 | 0.0657 | 96.7% | 0.4409 |
| `char_tfidf` | **`dnn_compact_mbgd_es`** | DNN (P9) | 0.7364 | **0.5067** | 0.0647 | 96.7% | **0.4474** |

- **Core Finding:** Cross-script collapse (`96.7%–97.8%` all-zero vectors, Macro-F1 `0.060–0.073`) hits **pure NumPy DNNs identically to traditional ML**, demonstrating that script vocabulary mismatch is a fundamental representation bottleneck rather than a model-capacity limitation.

---

## 3. RQ3 — Equal-Budget Mixed-Representation Training (Matched Seeds `42–46`)
Across **all 6 principal candidates** and **both vectorizers**, the exact same monotonic ordering holds (full table: [p9_equal_budget_ml_vs_dnn.csv](file:///c:/UCS551_Punjabi_Conversational_AI/results/tables/p9_equal_budget_ml_vs_dnn.csv), figure: [p9_equal_budget_ml_vs_dnn.png](file:///c:/UCS551_Punjabi_Conversational_AI/results/figures/p9_equal_budget_ml_vs_dnn.png)):
**`Single-Rep Avg (105u) < Mixed Parallel (105u/35g) < Mixed Diverse (105u/105g) < Full Mixed (315u/105g)`**.
- Exact provenance confounders are identical to P4 (`mixed_105_1per_group`: `71.0%` mean human vs. `72.38%` full train; `mixed_105_35groups`: `73.0%` mean human).

---

## 4. Semantic Prediction Consistency Across `group_id` Triplets (`val.csv`, `n=23` Groups)
| Model (`char_tfidf + chi2_k2000`) | Overall Consist. | All-3 Correct | Consistent Incorr. | Partial (2-of-3) | Gur↔Rom | Rom↔CM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ml_naive_bayes` | 0.6957 | 0.6522 | **0.0435** | 0.1739 | 0.7826 | 0.7826 |
| `ml_linear_svm` | 0.7826 | 0.6522 | 0.1304 | 0.1739 | 0.8261 | 0.9130 |
| `ml_logistic_regression` | 0.7826 | 0.6522 | 0.1304 | 0.2174 | 0.8261 | 0.9130 |
| **`dnn_adam_unreg`** | 0.7913 | **0.6957** | 0.0957 | **0.1217** | 0.8261 | 0.8783 |
| **`dnn_adam_l2`** | 0.7913 | **0.6957** | 0.0957 | 0.2000 | 0.8174 | **0.9304** |
| **`dnn_compact_mbgd_es`** | **0.8174** | 0.6783 | 0.1391 | 0.1565 | **0.8609** | 0.9043 |

---

## 5. Comparative Efficiency & Exploratory Paired Group-Bootstrap CIs (`B=2,000`, `n=23` Groups)
| Model | Params | Full / Model Size (KB) | E2E / Model Train (ms) | E2E / Model Infer (ms) | Seed Mean ± SD | Point F1 (`s42`) & 95% Group-Boot CI |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ml_naive_bayes` | 10,005 | 560.9 / 156.9 | **32.9** / **3.1** | **5.20** / **0.39** | 0.7657 ± 0.0000 | 0.7657 `[0.5597, 0.8880]` |
| `ml_linear_svm` | 10,005 | **482.8** / **78.8** | 34.5 / 6.2 | 5.37 / 0.51 | 0.7296 ± 0.0000 | 0.7296 `[0.5120, 0.8782]` |
| `ml_logistic_regression` | 10,005 | 482.9 / 78.9 | 180.8 / 149.6 | 5.32 / 0.40 | 0.7168 ± 0.0000 | 0.7168 `[0.4889, 0.8730]` |
| `dnn_adam_unreg` | 130,309 | 1,422.4 / 1,018.4 | 4,027.1 / 3,998.1 | 5.79 / 0.68 | **0.7699** ± 0.0103 | 0.7764 `[0.5714, 0.9092]` |
| `dnn_adam_l2` | 130,309 | 1,422.4 / 1,018.4 | 4,945.7 / 4,915.3 | 5.78 / 0.78 | 0.7451 ± 0.0066 | 0.7497 `[0.5233, 0.8936]` |
| `dnn_compact_mbgd_es` | 64,645 | 909.4 / 505.4 | 522.7 / 492.9 | 5.93 / 0.45 | 0.7353 ± 0.0078 | 0.7319 `[0.4981, 0.8862]` |

- **Uncertainty & Statistical Caution:** On `n=23` validation groups, **dataset-sampling uncertainty (CI width `~0.32–0.38`) dwarfs seed variance (`0.0066–0.0103`) by >30×**. All 5 paired `Δ Macro-F1` 95% CIs cross zero (`dnn_adam_unreg − ml_naive_bayes = +0.0107 [-0.1087, +0.1349]`; `dnn_adam_unreg − ml_linear_svm = +0.0468 [0.0000, +0.1103]`). Accordingly, **no claim of statistical significance is made**.

---

## 6. Limitations Disclosure
1. **Small Dataset Size:** `150` groups / `450` utterances total (`23` groups in `val.csv`, `22` in `test_SEALED.csv`), producing wide group-level CIs.
2. **AI-Assisted Training Provenance:** `87/315` (`27.6%`) training utterances are AI-assisted/edited (validation and sealed test are **100% independently human-authored**).
3. **Single-Annotator Elicited Corpus:** All human authoring and review reflect one fluent Gurmukhi speaker; intra-annotator consistency was measured, not inter-annotator agreement.
4. **Representation Boundaries & Script Mismatch:** Lexical/character features cannot bridge disjoint Unicode scripts (`U+0A00–U+0A7F` vs. Latin) without transliteration or multilingual encoders.

---

## 7. Pre-Test Frozen Selections & Proposed P10 Protocol
All 6 principal candidates plus the additional UCS551 Task 9 comparison models (`KNN`, `Decision Tree`, `Random Forest`, and P6 optimizer refs `MBGD`, `Momentum`, `RMSProp`, `Adam`) are locked in [p10_frozen_evaluation_protocol.json](file:///c:/UCS551_Punjabi_Conversational_AI/configs/p10_frozen_evaluation_protocol.json) with **zero test peeking**, fixed multi-seed policy `[42, 43, 44, 45, 46]`, and full metric/plot/error-analysis specifications.

---

## 8. Verification & Artifacts
- **Pytest:** `.\.venv\Scripts\python.exe -m pytest tests/ -v` → **`65 passed in 3.70s`** (61 prior + 4 new P9 tests).
- **Plots:** [p9_dnn_transfer_heatmaps.png](file:///c:/UCS551_Punjabi_Conversational_AI/results/figures/p9_dnn_transfer_heatmaps.png), [p9_equal_budget_ml_vs_dnn.png](file:///c:/UCS551_Punjabi_Conversational_AI/results/figures/p9_equal_budget_ml_vs_dnn.png), [p9_semantic_consistency.png](file:///c:/UCS551_Punjabi_Conversational_AI/results/figures/p9_semantic_consistency.png), [p9_efficiency_and_bootstrap.png](file:///c:/UCS551_Punjabi_Conversational_AI/results/figures/p9_efficiency_and_bootstrap.png).
- **Tables & Code:** [p9_novelty_and_selection.py](file:///c:/UCS551_Punjabi_Conversational_AI/src/evaluation/p9_novelty_and_selection.py), [p9_dnn_transfer_matrix_val.csv](file:///c:/UCS551_Punjabi_Conversational_AI/results/tables/p9_dnn_transfer_matrix_val.csv), [p9_transfer_ml_vs_dnn.csv](file:///c:/UCS551_Punjabi_Conversational_AI/results/tables/p9_transfer_ml_vs_dnn.csv), [p9_equal_budget_ml_vs_dnn.csv](file:///c:/UCS551_Punjabi_Conversational_AI/results/tables/p9_equal_budget_ml_vs_dnn.csv), [p9_semantic_consistency_val.csv](file:///c:/UCS551_Punjabi_Conversational_AI/results/tables/p9_semantic_consistency_val.csv), [p9_comparative_efficiency_and_bootstrap.json](file:///c:/UCS551_Punjabi_Conversational_AI/results/tables/p9_comparative_efficiency_and_bootstrap.json), [test_p9_novelty_and_selection.py](file:///c:/UCS551_Punjabi_Conversational_AI/tests/test_p9_novelty_and_selection.py).

## 9. Next-Step Gate
**STOPPED after P9.** `data/splits/test_SEALED.csv` remains sealed. Awaiting explicit authorization to unseal the test set and execute **P10 (Final Evaluation — Task 9)**.
