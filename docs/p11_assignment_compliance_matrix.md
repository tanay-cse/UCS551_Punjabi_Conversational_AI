# UCS551 Assignment Compliance Matrix (Phase P11 Audit)

**Project:** *Beyond Accuracy: Linguistic Robustness and Generalization of Lightweight Intent Classifiers for Low-Resource Punjabi Conversational AI*  
**Course:** UCS551 — Conversational AI (Accelerated Data Science Mini Project)  
**Authoritative Assignment Source:** `Lab-Assignment-Mini-Project-UCS551.pdf`  
**Audit Date:** 2026-12-27 (Phase `P11` — read-only audit of frozen `P0`–`P10` artifacts)  
**Submission Deadline:** December 31, 2026 (see [p0_deadline_schedule_amendment_v1.md](p0_deadline_schedule_amendment_v1.md))

---

## 1. Task-Wise Compliance Matrix (`Tasks 1–9`)

| UCS551 Task | Mandatory Sub-Requirement | Implementing Code / Symbols | Report Section | Result Tables / Artifacts | Figure(s) | Notebook & Section | Verification Test | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Task 1** | Problem definition, 5 intents, 3 Punjabi representations | `docs/phase1/`, `docs/p0_*_amendment_v1.md` | §§2–5 | `data/processed/punjabi_intent_final_150g_v1.csv` (150 groups / 450 utt.) | `p2_class_representation_distribution.png` | `01_preprocessing_eda.ipynb` §1 | `test_p1_pilot_tools.py`, `test_human_completion_v3.py` | **Complete** |
| **Task 1** | Data collection, annotation guidelines, provenance & ethics | `src/data_collection/` (pilot/hybrid/v3/v4/v5/expansion QA tools) | §§5–6 | `data/raw/*.csv`, `data/processed/pilot_*`, `data/processed/expansion_100_*`, `docs/p0_provenance_reconciliation_amendment_v1.md` | `p2_provenance_composition.png` | `01_preprocessing_eda.ipynb` §2 | `test_hybrid_pilot_tools.py`, `test_hybrid_review_v2.py`, `test_representation_qa_v4.py` | **Complete** *(363 human + 87 AI-assisted/edited confined strictly to train)* |
| **Task 2** | Missing values, duplicates, class statistics, length EDA | `src/preprocessing/p2_merge_and_split.py`, `src/preprocessing/p2_features.py` | §7 | `results/tables/p2_eda_summary.json`, `results/tables/p2_split_summary.json` | `p2_class_representation_distribution.png`, `p2_train_length_distribution.png` | `01_preprocessing_eda.ipynb` §3 | `test_p2_splits_and_features.py` | **Complete** |
| **Task 2** | Normalization, tokenization, leakage-free train/val/test split | `src/preprocessing/p2_merge_and_split.py` (`group_id` + `scenario_family_id` stratified 70/15/15) | §§6–7 | `data/splits/train.csv` (105g/315u), `val.csv` (23g/69u), `test_SEALED.csv` (22g/66u), `split_metadata.json` | — | `01_preprocessing_eda.ipynb` §4 | `test_p2_splits_and_features.py` | **Complete** *(val & test 100% human-authored)* |
| **Task 3** | BoW vs. TF-IDF feature extraction (word & char n-grams) | `src/preprocessing/p2_features.py`, `src/preprocessing/p3_feature_experiments.py` | §8 | `results/tables/p3_feature_comparison.csv`, `p3_feature_comparison.json` | `p3_feature_selection_dimred_comparison_v2.png` | `01_preprocessing_eda.ipynb` §5 | `test_p3_p4_pipeline.py` | **Complete** *(96 valid + 12 NB+SVD skipped)* |
| **Task 3** | Feature selection & dimensionality reduction (Chi², MI, TruncatedSVD) | `src/preprocessing/p3_feature_experiments.py` (`SafeSelectKBest`, `TruncatedSVD`) | §8 | `results/tables/p3_top_chi2_terms.json`, `p3_feature_comparison.csv` | `p3_feature_selection_dimred_comparison_v2.png` | `01_preprocessing_eda.ipynb` §5 | `test_p3_p4_pipeline.py` | **Complete** *(`char_tfidf + Chi2(k=2000)` selected, CV 0.8417)* |
| **Task 4** | Traditional ML: KNN, Decision Tree, Random Forest, Naive Bayes + approved Logistic Regression & Linear SVM | `src/models/p4_traditional_ml.py` | §9 | `results/tables/p4_ml_best_per_model.csv`, `p4_ml_val_results.csv` | `p4_ml_model_comparison.png`, `p4_ml_val_confusion_matrices.png`, `p4_ml_training_time.png` | `02_ml_baselines.ipynb` §§1–3 | `test_p3_p4_pipeline.py` | **Complete** *(fold-local CV tuning; NB nonnegative)* |
| **Task 4+** | Cross-representation 3×3 transfer & equal-budget mixed baselines | `src/models/p4_transfer_and_equal_budget.py` | §§14–15 | `results/tables/p4_transfer_matrix_val.csv`, `p4_equal_budget_val.csv` | `p4_transfer_matrix_heatmap.png`, `p4_equal_budget_comparison.png` | `02_ml_baselines.ipynb` §4 | `test_p3_p4_pipeline.py` | **Complete** |
| **Task 5** | Scratch DNN in **NumPy only** (configurable layers/neurons, Random/Xavier/He init, Sigmoid/Tanh/ReLU/Leaky ReLU, stable Softmax, CCE, manual backprop, mini-batch, monitoring) | `src/models/scratch_dnn.py` (`ScratchDNN`), `src/models/p5_verify_and_baseline.py` | §10 | `results/tables/p5_gradient_check.json`, `p5_dnn_baseline_results.json`, `p5_tiny_overfit_sanity.json` | `p5_tiny_overfit_sanity.png`, `p5_dnn_baseline_curves.png`, `p5_dnn_val_confusion_matrix.png` | `03_dnn_experiments.ipynb` §§1–2 | `test_p5_scratch_dnn.py` | **Complete** *(12/12 + 2/2 grad checks passed; zero PyTorch/TF/Keras/sklearn-NN)* |
| **Task 6** | Six optimization algorithms from scratch (BGD, SGD, MBGD, Momentum, RMSProp, Adam) with controlled comparison | `src/optimization/optimizers.py`, `src/optimization/trainer.py`, `src/optimization/p6_optimizer_comparison.py` | §11 | `results/tables/p6_optimizer_summary.csv`, `p6_optimizer_cv_results.csv` | `p6_optimizer_convergence_v2.png`, `p6_optimizer_val_macro_f1.png`, `p6_optimizer_efficiency_v2.png` | `03_dnn_experiments.ipynb` §3 | `test_p6_optimizers.py` | **Complete** *(5 matched seeds + 5-fold group CV; P5 epoch-105 diagnosed)* |
| **Task 7** | Hyperparameter tuning (layers, neurons, LR, batch size, epochs, activation, init, optimizer, momentum coeff) | `src/optimization/p7_hyperparameter_tuning.py` | §12 | `results/tables/p7_finalists_summary.csv`, `p7_stage1_*.csv`–`p7_stage4_*.csv` | `p7_activation_init_heatmap.png`, `p7_lr_optimizer_comparison.png`, `p7_architecture_batch_epoch.png`, `p7_finalists_comparison.png` | `03_dnn_experiments.ipynb` §4 | `test_p7_hyperparameter_tuning.py` | **Complete** *(4-stage CV-only search + 4 finalists × 5 seeds)* |
| **Task 8** | Regularization & generalization from scratch (L1, L2, inverted dropout, early stopping, learning curves, before/after comparison) | `src/optimization/regularization.py`, `src/optimization/p8_regularization_experiments.py` | §13 | `results/tables/p8_shortlist_val_summary.csv`, `p8_stage1_individual_cv.csv`, `p8_stage2_combinations_cv.csv`, `p8_reg_gradient_check.json` | `p8_regularization_comparison.png`, `p8_overfitting_learning_curves.png`, `p8_generalization_gap_and_norms.png`, `p8_early_stopping_and_tradeoff.png` | `03_dnn_experiments.ipynb` §5 | `test_p8_regularization.py` | **Complete** *(4/4 grad checks ≤ 2.49e-10; internal-monitor ES)* |
| **P9 Novelty** | DNN vs. ML 3×3 transfer, equal-budget mixed, semantic triplet consistency, paired bootstrap CIs, unified timing/size | `src/evaluation/p9_novelty_and_selection.py`, `src/evaluation/p9_regenerate_efficiency_plot_v2.py` | §§14–16, §18 | `results/tables/p9_*.{csv,json}`, `configs/p10_frozen_evaluation_protocol.json` | `p9_dnn_transfer_heatmaps.png`, `p9_equal_budget_ml_vs_dnn.png`, `p9_semantic_consistency.png`, `p9_efficiency_and_bootstrap_v2.png` | `04_final_evaluation_and_novelty.ipynb` §2 | `test_p9_novelty_and_selection.py` | **Complete** |
| **Task 9** | Official one-shot sealed-test evaluation (Accuracy, Macro & Weighted P/R/F1, class-wise report, OvR ROC-AUC, confusion matrices, train/infer time, error analysis, ML vs. DNN comparison) | `src/evaluation/p10_run_sealed_test_eval.py`, `src/evaluation/p10_analyze_and_plot.py`, `src/evaluation/p11_regenerate_p10_plots_v2.py` | §§17–18 | `results/tables/p10_final_test_metrics.csv`, `p10_classwise_report.csv`, `p10_val_vs_test_comparison.csv`, `p10_semantic_consistency_test.csv`, `p10_paired_bootstrap_test.json`, `p10_error_analysis_test.{csv,json}`, `p11_p10_reconciliation_audit.json` | `p10_ml_vs_dnn_test_comparison.png`, `p10_test_confusion_matrices_v2.png`, `p10_test_roc_curves_v2.png`, `p10_test_per_rep_and_consistency.png`, `p10_test_transfer_and_equal_budget.png`, `p10_test_bootstrap_and_efficiency_v2.png` | `04_final_evaluation_and_novelty.ipynb` §§3–6 *(loads saved outputs only)* | `test_p10_final_evaluation.py`, `test_p11_submission_integrity.py` | **Complete** *(unsealed once at `2026-12-27T19:34:07+05:30`; SHA-256 unchanged)* |

---

## 2. Mandatory & Recommended Visualizations Audit (PDF Section 5)

| PDF Visualization Requirement | Authoritative Figure Path(s) | Status |
| :--- | :--- | :--- |
| Optimizer comparison (Mini-batch GD, Momentum, Adam + BGD, SGD, RMSProp) | `results/figures/p6_optimizer_convergence_v2.png`, `p6_optimizer_val_macro_f1.png`, `p6_optimizer_efficiency_v2.png` | **Complete** |
| Overfitting analysis (Training vs. Validation loss curves) | `results/figures/p8_overfitting_learning_curves.png` | **Complete** |
| Activation function comparison | `results/figures/p7_activation_init_heatmap.png` | **Complete** |
| ML vs. DNN performance comparison | `results/figures/p10_ml_vs_dnn_test_comparison.png` | **Complete** |
| Learning rate comparison | `results/figures/p7_lr_optimizer_comparison.png` | **Complete** |
| Batch size & architecture comparison | `results/figures/p7_architecture_batch_epoch.png` | **Complete** |
| Confusion matrices (Val & Sealed Test) | `results/figures/p4_ml_val_confusion_matrices.png`, `p5_dnn_val_confusion_matrix.png`, `p10_test_confusion_matrices_v2.png` | **Complete** |
| Class & representation distributions | `results/figures/p2_class_representation_distribution.png`, `p2_provenance_composition.png`, `p2_train_length_distribution.png` | **Complete** |
| Regularization impact & generalization gap | `results/figures/p8_regularization_comparison.png`, `p8_generalization_gap_and_norms.png`, `p8_early_stopping_and_tradeoff.png` | **Complete** |
| Training time & deployment efficiency | `results/figures/p4_ml_training_time.png`, `p6_optimizer_efficiency_v2.png`, `p9_efficiency_and_bootstrap_v2.png`, `p10_test_bootstrap_and_efficiency_v2.png` | **Complete** |
| OvR ROC curves (Sealed Test) | `results/figures/p10_test_roc_curves_v2.png` | **Complete** |
| Cross-representation transfer & equal-budget plots | `results/figures/p4_transfer_matrix_heatmap.png`, `p4_equal_budget_comparison.png`, `p9_dnn_transfer_heatmaps.png`, `p9_equal_budget_ml_vs_dnn.png`, `p10_test_transfer_and_equal_budget.png` | **Complete** |
| Semantic prediction consistency | `results/figures/p9_semantic_consistency.png`, `p10_test_per_rep_and_consistency.png` | **Complete** |

---

## 3. Submission Deliverables Audit (PDF Section 6 — Single ZIP)

| # | Mandatory Deliverable | Repository / Submission Path | Contents Summary | Status |
| :--- | :--- | :--- | :--- | :--- |
| 1 | Raw dataset with source info | `data/raw/` | 5 authorized human-collected pilot & expansion CSVs (no unapproved AI draft files) | **Complete** |
| 2 | Processed dataset (cleaned & annotated) | `data/processed/`, `data/splits/` | Final 150g/450u dataset, review logs, blind keys, frozen `train.csv` / `val.csv` / `test_SEALED.csv` / `split_metadata.json` | **Complete** |
| 3 | Data collection code | `src/data_collection/` | Pilot, hybrid, v3–v5, and expansion QA/validation Python modules | **Complete** |
| 4 | Preprocessing notebook | `notebooks/01_preprocessing_eda.ipynb` | Executed & verified nbformat 4.5 notebook (Tasks 1–3) | **Complete** |
| 5 | ML notebook | `notebooks/02_ml_baselines.ipynb` | Executed & verified nbformat 4.5 notebook (Task 4 + P4/P9 ML novelty) | **Complete** |
| 6 | DNN notebook | `notebooks/03_dnn_experiments.ipynb` (+ `04_final_evaluation_and_novelty.ipynb`) | Executed & verified nbformat 4.5 notebooks (Tasks 5–8 & Task 9/P9–P10 read-only reporting) | **Complete** |
| 7 | Optimization module | `src/optimization/` | Pure NumPy optimizers, trainer, regularization, tuning & experiment scripts | **Complete** |
| 8 | Experimental results (tables & graphs) | `results/tables/`, `results/figures/` | All P2–P11 CSV/JSON tables and PNG figures (including corrected `v2` plots) | **Complete** |
| 9 | Project report | `report/UCS551_Punjabi_Intent_Research_Report.{md,html}` | Comprehensive 19-section academic report with equations, tables, captions, and verified references | **Complete** |

**Gaps Found:** None. All mandatory UCS551 Tasks 1–9, Section 5 visualizations, and Section 6 deliverables are satisfied using existing verified `P0`–`P10` artifacts without retraining or re-evaluating `test_SEALED.csv`.
