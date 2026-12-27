# Beyond Accuracy: Linguistic Robustness and Generalization of Lightweight Intent Classifiers for Low-Resource Punjabi Conversational AI

**Course:** UCS551 — Conversational AI (Accelerated Data Science Mini Project)  
**Submission Deadline:** December 31, 2026  
**Environment:** Python `3.12.6` (NumPy, pandas, SciPy, scikit-learn, Matplotlib, Seaborn, pytest) — **Zero PyTorch / TensorFlow / Keras / sklearn neural networks** in the scratch DNN pipeline.

---

## 1. Key Verified Findings (Official Sealed-Test Evaluation, `n = 66` utterances / `22` 100%-human triplets)

| Role | Model ID | Test Accuracy | Test Macro-F1 (± SD) | OvR ROC-AUC | Triplet Consistency |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Highest Overall Observed** | `ml_random_forest` | 0.6818 | **0.6710** | 0.8560 | — |
| **Highest Principal Candidate** | `ml_logistic_regression` | 0.6515 | **0.6179** | **0.8971** | **0.8182** |
| **Highest Scratch NumPy DNN** | `dnn_compact_mbgd_es` (`[32,16]`, 64,645 params) | 0.6485 | **0.6173 ± 0.0181** | 0.8963 | 0.7909 |

- **Statistical Uncertainty:** All five paired 22-group bootstrap 95% confidence intervals cross zero (`p10_paired_bootstrap_test.json`), so no model is claimed statistically superior on this 22-group test set.
- **RQ1 (Cross-Script Collapse):** Gurmukhi ↔ Latin zero-shot transfer collapses to `~0.06–0.09` Macro-F1 with **97.72%** all-zero target vectors.
- **RQ3 (Scenario Diversity):** Exact monotonic ordering `Single-Rep (105u) < Parallel (105u/35g) < Diverse (105u/105g) < Full (315u)` replicated across all 6 principal candidates.

---

## 2. Repository / Submission Structure (Mapped to UCS551 PDF Section 6)

| Deliverable | Path | Description |
| :--- | :--- | :--- |
| 1. Raw dataset | `data/raw/` | 5 authorized human-collected pilot & expansion CSVs |
| 2. Processed dataset & splits | `data/processed/`, `data/splits/` | Final `150g / 450u` dataset, review logs, frozen 70/15/15 splits (`test_SEALED.csv` SHA-256 `706554b3…`) |
| 3. Data collection code | `src/data_collection/` | Pilot, hybrid, v3–v5 & expansion QA/validation scripts |
| 4. Preprocessing notebook | `notebooks/01_preprocessing_eda.ipynb` | Tasks 1–3: provenance, EDA, train-only normalization, BoW/TF-IDF, Chi²/MI/SVD |
| 5. ML notebook | `notebooks/02_ml_baselines.ipynb` | Task 4: 6 traditional ML baselines + P4 transfer & equal-budget |
| 6. DNN & Eval notebooks | `notebooks/03_dnn_experiments.ipynb`, `notebooks/04_final_evaluation_and_novelty.ipynb` | Tasks 5–8 (pure NumPy ScratchDNN, 6 optimizers, tuning, regularization) & Task 9 (read-only P10 reporting) |
| 7. Optimization module | `src/optimization/` | Pure NumPy optimizers, trainer, regularization, P7/P8 scripts |
| 8. Experimental results | `results/tables/`, `results/figures/` | All CSV/JSON tables and PNG plots (including corrected `v2` plots) |
| 9. Project report | `report/` | `UCS551_Punjabi_Intent_Research_Report.md` & `.html` |
| Reproducibility & tests | `configs/`, `docs/`, `manifests/`, `tests/` | Frozen protocol, compliance matrix, phase reports, SHA-256 manifest, pytest suite |

---

## 3. Environment Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## 4. Exact Reproducibility Commands

> **Sealed-Test Safety:** Do **not** re-run `src/evaluation/p10_run_sealed_test_eval.py` unless explicitly performing an archival reproduction from scratch in a separate copy. Official P10 predictions are already persisted in `results/tables/p10_test_predictions_raw.json`.

```powershell
# 1. Run full automated regression, gradient-check, leakage & submission integrity tests
.\.venv\Scripts\python.exe -m pytest tests/ -v

# 2. Regenerate corrected v2 P10 figures & reconciliation audit from saved predictions (zero retraining)
.\.venv\Scripts\python.exe src/evaluation/p11_regenerate_p10_plots_v2.py

# 3. Rebuild & execute all 4 task-wise notebooks cleanly
.\.venv\Scripts\python.exe src/evaluation/p11_build_and_verify_notebooks.py

# 4. Render standalone HTML report from Markdown
.\.venv\Scripts\python.exe src/evaluation/p11_render_report_html.py

# 5. Reproduce P2-P9 pipelines from scratch (if desired; P2-P9 never touch test_SEALED.csv)
.\.venv\Scripts\python.exe src/preprocessing/p2_features.py
.\.venv\Scripts\python.exe src/preprocessing/p3_feature_experiments.py
.\.venv\Scripts\python.exe src/models/p4_traditional_ml.py
.\.venv\Scripts\python.exe src/models/p5_verify_and_baseline.py
.\.venv\Scripts\python.exe src/optimization/p6_optimizer_comparison.py
.\.venv\Scripts\python.exe src/optimization/p7_hyperparameter_tuning.py
.\.venv\Scripts\python.exe src/optimization/p8_regularization_experiments.py
.\.venv\Scripts\python.exe src/evaluation/p9_novelty_and_selection.py
```

---

## 5. Provenance & Ethical Disclosures
- **Authorship:** 363 independently human-authored utterances (`80.7%`) + 87 human-reviewed AI-assisted/edited utterances from personal OpenAI ChatGPT Plus (`19.3%`, strictly isolated inside `train.csv`).
- **Validation & Test Sets:** `val.csv` (`23g / 69u`) and `test_SEALED.csv` (`22g / 66u`) are **100% independently human-authored**.
- **Documented Negative Results:** Local LLM rewrite trials (`Qwen3-4B-Instruct`, `Qwen2.5-7B-Instruct`) produced 0/6 usable Punjabi rewrites and were excluded from the classifier dataset.
- **Compliance Matrix:** See `docs/p11_assignment_compliance_matrix.md`.
