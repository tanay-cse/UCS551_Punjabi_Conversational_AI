# Requirement Traceability Matrix (UCS551)

**Status:** Approved & Frozen (`P0` Baseline `v1.0`)  
**Authoritative Source:** `Lab-Assignment-Mini-Project-UCS551.pdf`  

## 1. Assignment Tasks (`Tasks 1–9`)
| UCS551 Task | Requirement Summary | Roadmap Phase | Target Artifacts | Current Status |
| :--- | :--- | :--- | :--- | :--- |
| **Task 1** | Data collection & annotation (problem definition, collection, methodology, ethics/privacy) | `P0`–`P1` | `docs/phase1/02..06`, `docs/p0_methodological_amendment.md`, `docs/p0_hybrid_dataset_amendment_v1.md`, `docs/dataset_schema_amendment_v2.md`, `configs/dataset_schema_v2.json`, `prompts/linguistic_rewrite_v1.md`, `src/data_collection/`, `data/templates/`, `data/raw/`, `data/processed/` | `P0` frozen (`82ba14f`); **Gate P1-A approved & registered** (`hybrid_review_worksheet_v2.csv` extension proposed for P1-B); awaiting human base queries |
| **Task 2** | EDA & preprocessing (missing/duplicates, class stats, normalization, tokenization, imbalance, plots, train/val/test split) | `P2` | `src/preprocessing/`, `notebooks/01_preprocessing_eda.ipynb`, `data/splits/` | **Not Started** |
| **Task 3** | Feature extraction & dimensionality reduction (BoW vs TF-IDF; Chi2/MI/PCA/TruncatedSVD comparison) | `P3` | `src/preprocessing/`, `results/tables/`, `results/figures/` | **Not Started** |
| **Task 4** | Traditional ML models (KNN, Decision Tree, Random Forest, Naive Bayes + approved Logistic Regression & Linear SVM + CV tuning) | `P4` | `src/models/`, `notebooks/02_ml_baselines.ipynb` | **Not Started** |
| **Task 5** | Scratch DNN in NumPy only (configurable layers/neurons; Random/Xavier/He init; Sigmoid/Tanh/ReLU/Leaky ReLU; Softmax; CCE; manual backprop; mini-batch; prediction; monitoring) | `P5` | `src/models/`, `notebooks/03_dnn_experiments.ipynb`, `tests/` | **Not Started** |
| **Task 6** | Optimization algorithms from scratch (BGD, SGD, MBGD, Momentum, RMSProp, Adam; controlled comparison on convergence, time, updates, loss, metrics, stability) | `P6` | `src/optimization/`, `notebooks/03_dnn_experiments.ipynb`, `results/` | **Not Started** |
| **Task 7** | Hyperparameter tuning for scratch DNN (layers, neurons, LR, batch size, epochs, activation, init, optimizer, momentum coeff) | `P7` | `notebooks/03_dnn_experiments.ipynb`, `results/` | **Not Started** |
| **Task 8** | Regularization & generalization from scratch (L1, L2, inverted dropout, early stopping; overfitting/underfitting learning curves; before/after comparison) | `P8` | `src/models/`, `notebooks/03_dnn_experiments.ipynb`, `results/` | **Not Started** |
| **Task 9** | Final evaluation & comparative analysis on sealed test set (Accuracy, Precision, Recall, Macro & Weighted F1, Confusion Matrix, ROC-AUC, train/inference time, error analysis) | `P10` | `src/evaluation/`, `results/tables/`, `results/figures/` | **Not Started** |

## 2. Mandatory Visualizations (PDF Section 5)
| Visualization | Roadmap Phase | Target Path | Current Status |
| :--- | :--- | :--- | :--- |
| Optimizer comparison (Mini-batch GD, Momentum, Adam + BGD, SGD, RMSProp) | `P6` / `P10` | `results/figures/` | **Not Started** |
| Overfitting analysis (Training loss vs. Validation loss) | `P8` / `P10` | `results/figures/` | **Not Started** |
| Activation function comparison | `P7` / `P10` | `results/figures/` | **Not Started** |
| ML vs. DNN performance | `P10` | `results/figures/` | **Not Started** |
| Additional recommended: LR, batch size, confusion matrices, class distribution, regularization, training time | `P2`, `P7`, `P8`, `P10` | `results/figures/` | **Not Started** |

## 3. Submission Deliverables (PDF Section 6 — Single ZIP)
| # | Deliverable | Target Path | Current Status |
| :--- | :--- | :--- | :--- |
| 1 | Raw dataset with source info | `data/raw/` | **Not Started** |
| 2 | Processed dataset (cleaned & annotated) | `data/processed/` | **Not Started** |
| 3 | Data collection code | `src/data_collection/` | **Not Started** |
| 4 | Preprocessing notebook | `notebooks/01_preprocessing_eda.ipynb` | **Not Started** |
| 5 | ML notebook | `notebooks/02_ml_baselines.ipynb` | **Not Started** |
| 6 | DNN notebook | `notebooks/03_dnn_experiments.ipynb` | **Not Started** |
| 7 | Optimization module | `src/optimization/` | **Not Started** |
| 8 | Experimental results (tables & graphs) | `results/tables/`, `results/figures/` | **Not Started** |
| 9 | Project report | `report/` | **Not Started** |
