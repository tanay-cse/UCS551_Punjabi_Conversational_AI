# Requirement Traceability Matrix (UCS551)

**Status:** All Phases `P0`–`P11` Complete (`v2.6.0` Submission Ready)  
**Authoritative Source:** `Lab-Assignment-Mini-Project-UCS551.pdf`  
**Detailed Compliance Audit:** [p11_assignment_compliance_matrix.md](p11_assignment_compliance_matrix.md)

## 1. Assignment Tasks (`Tasks 1–9`)
| UCS551 Task | Requirement Summary | Roadmap Phase | Target Artifacts | Current Status |
| :--- | :--- | :--- | :--- | :--- |
| **Task 1** | Data collection & annotation (problem definition, collection, methodology, ethics/privacy) | `P0`–`P1` | `data/processed/punjabi_intent_final_150g_v1.csv` | **Complete (`150` groups / `450` utt. merged & approved)** |
| **Task 2** | EDA & preprocessing (missing/duplicates, class stats, normalization, tokenization, imbalance, plots, train/val/test split) | `P2` | `src/preprocessing/p2_merge_and_split.py`, `src/preprocessing/p2_features.py`, `data/splits/`, `results/figures/p2_*.png`, `results/tables/p2_eda_summary.json` | **Complete (Splits Frozen & Test Sealed; Train-Only Features Fit)** |
| **Task 3** | Feature extraction & dimensionality reduction (BoW vs TF-IDF; Chi2/MI/PCA/TruncatedSVD comparison) | `P3` | `src/preprocessing/p3_feature_experiments.py`, `results/tables/p3_feature_comparison.{csv,json}`, `results/tables/p3_top_chi2_terms.json`, `results/figures/p3_feature_selection_dimred_comparison_v2.png` | **Complete (`96` ok, `12` NB+SVD skipped)** |
| **Task 4** | Traditional ML models (KNN, Decision Tree, Random Forest, Naive Bayes + approved Logistic Regression & Linear SVM + CV tuning) | `P4` | `src/models/p4_traditional_ml.py`, `src/models/p4_transfer_and_equal_budget.py`, `results/tables/p4_*.{csv,json}`, `results/figures/p4_*.png`, `notebooks/02_ml_baselines.ipynb` | **Complete (`val` evaluated; notebook verified in P11)** |
| **Task 5** | Scratch DNN in NumPy only (configurable layers/neurons; Random/Xavier/He init; Sigmoid/Tanh/ReLU/Leaky ReLU; Softmax; CCE; manual backprop; mini-batch; prediction; monitoring) | `P5` | `src/models/scratch_dnn.py`, `src/models/p5_verify_and_baseline.py`, `tests/test_p5_scratch_dnn.py`, `results/tables/p5_*.{csv,json}`, `results/figures/p5_*.png`, `notebooks/03_dnn_experiments.ipynb` | **Complete (Pure NumPy verified; 12/12 + 2/2 grad checks; notebook verified)** |
| **Task 6** | Optimization algorithms from scratch (BGD, SGD, MBGD, Momentum, RMSProp, Adam; controlled comparison on convergence, time, updates, loss, metrics, stability) | `P6` | `src/optimization/optimizers.py`, `src/optimization/trainer.py`, `src/optimization/p6_optimizer_comparison.py`, `tests/test_p6_optimizers.py`, `results/tables/p6_*.{csv,json}`, `results/figures/p6_*_v2.png` | **Complete (Pure NumPy verified; 5-seed & 5-fold CV)** |
| **Task 7** | Hyperparameter tuning for scratch DNN (layers, neurons, LR, batch size, epochs, activation, init, optimizer, momentum coeff) | `P7` | `src/optimization/p7_hyperparameter_tuning.py`, `tests/test_p7_hyperparameter_tuning.py`, `results/tables/p7_*.{csv,json}`, `results/figures/p7_*.png` | **Complete (CV-only staged search + 4 finalists × 5 seeds)** |
| **Task 8** | Regularization & generalization from scratch (L1, L2, inverted dropout, early stopping; overfitting/underfitting learning curves; before/after comparison) | `P8` | `src/optimization/regularization.py`, `src/optimization/p8_regularization_experiments.py`, `tests/test_p8_regularization.py`, `results/tables/p8_*.{csv,json}`, `results/figures/p8_*.png` | **Complete (Pure NumPy, 4/4 grad checks)** |
| **Task 9** | Final evaluation & comparative analysis on sealed test set (Accuracy, Precision, Recall, Macro & Weighted F1, Confusion Matrix, ROC-AUC, train/inference time, error analysis) | `P10`–`P11` | `src/evaluation/p10_run_sealed_test_eval.py`, `p10_analyze_and_plot.py`, `p11_regenerate_p10_plots_v2.py`, `results/tables/p10_*.{csv,json}`, `p11_p10_reconciliation_audit.json`, `results/figures/p10_*_v2.png`, `notebooks/04_final_evaluation_and_novelty.ipynb` | **Complete (One-shot sealed test frozen; `v2` plots reconciled)** |

## 2. Mandatory Visualizations (PDF Section 5)
| Visualization | Roadmap Phase | Target Path | Current Status |
| :--- | :--- | :--- | :--- |
| Optimizer comparison (Mini-batch GD, Momentum, Adam + BGD, SGD, RMSProp) | `P6` / `P10` | `results/figures/p6_optimizer_convergence_v2.png`, `p6_optimizer_val_macro_f1.png`, `p6_optimizer_efficiency_v2.png` | **Complete** |
| Overfitting analysis (Training loss vs. Validation loss) | `P8` / `P10` | `results/figures/p8_overfitting_learning_curves.png` | **Complete** |
| Activation function comparison | `P7` / `P10` | `results/figures/p7_activation_init_heatmap.png` | **Complete** |
| ML vs. DNN performance | `P10` | `results/figures/p10_ml_vs_dnn_test_comparison.png` | **Complete** |
| Additional recommended: LR, batch size, confusion matrices, class distribution, regularization, training time, ROC curves | `P2`, `P7`, `P8`, `P10`, `P11` | `results/figures/p2_*.png`, `p4_*.png`, `p7_*.png`, `p8_*.png`, `p10_test_confusion_matrices_v2.png`, `p10_test_roc_curves_v2.png`, `p10_test_bootstrap_and_efficiency_v2.png` | **Complete** |

## 3. Submission Deliverables (PDF Section 6 — Single ZIP)
| # | Deliverable | Target Path | Current Status |
| :--- | :--- | :--- | :--- |
| 1 | Raw dataset with source info | `data/raw/` | **Complete (Packaged in ZIP)** |
| 2 | Processed dataset (cleaned & annotated) | `data/processed/`, `data/splits/` | **Complete (Packaged in ZIP)** |
| 3 | Data collection code | `src/data_collection/` | **Complete (Packaged in ZIP)** |
| 4 | Preprocessing notebook | `notebooks/01_preprocessing_eda.ipynb` | **Complete (Executed & Packaged)** |
| 5 | ML notebook | `notebooks/02_ml_baselines.ipynb` | **Complete (Executed & Packaged)** |
| 6 | DNN notebook (+ Final Eval notebook) | `notebooks/03_dnn_experiments.ipynb`, `notebooks/04_final_evaluation_and_novelty.ipynb` | **Complete (Executed & Packaged)** |
| 7 | Optimization module | `src/optimization/` | **Complete (Packaged in ZIP)** |
| 8 | Experimental results (tables & graphs) | `results/tables/`, `results/figures/` | **Complete (Packaged in ZIP)** |
| 9 | Project report | `report/UCS551_Punjabi_Intent_Research_Report.{md,html}` | **Complete (Packaged in ZIP)** |
