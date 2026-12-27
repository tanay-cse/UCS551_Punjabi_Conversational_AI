<div align="center">

# 🇮🇳 Beyond Accuracy: Linguistic Robustness and Generalization of Lightweight Intent Classifiers for Low-Resource Punjabi Conversational AI

**UCS551 — Conversational AI: Accelerated Data Science Mini Project**

[![Python](https://img.shields.io/badge/Python-3.12.6-3776AB?logo=python&logoColor=white)](requirements_p11_frozen.txt)
[![NumPy](https://img.shields.io/badge/Scratch_DNN-Pure_NumPy_Only-013243?logo=numpy&logoColor=white)](src/models/scratch_dnn.py)
[![Tests](https://img.shields.io/badge/pytest-75%2F75_passing-2ea44f)](tests/)
[![Dataset](https://img.shields.io/badge/Dataset-150_Groups_%2F_450_Utterances-orange)](data/processed/punjabi_intent_final_150g_v1.csv)
[![Sealed Test](https://img.shields.io/badge/Test_Set-100%25_Human_Sealed-red)](data/splits/test_SEALED.csv)
[![Manifest](https://img.shields.io/badge/Artifacts-244%2F244_SHA--256_Verified-blueviolet)](manifests/artifact_manifest.json)

*Building a university student-assistance intent classifier from scratch — with zero PyTorch, zero TensorFlow, zero shortcuts, and full honesty about every bug, failed experiment, and negative result along the way.*

---

[Overview](#-the-problem-in-plain-english) •
[My Journey (P0–P11)](#-what-i-actually-went-through-p0p11) •
[Key Results](#-headline-results-sealed-test-set) •
[Visuals](#-results--visualizations) •
[Negative Results](#-things-that-failed-and-what-i-learned) •
[Repo Map](#-repository-structure) •
[Run It](#-how-to-run-it-yourself) •
[Provenance](#-ethics-provenance--limitations)

</div>

---

## 💡 The Problem in Plain English

If you ask a Punjabi-speaking university student a simple question — say, *"How do I apply for a single hostel room?"* — they won't always type it in one clean script. In real life, you get **three different versions of the exact same intent**:

| Linguistic Representation | Example Query (`Hostel`) | What makes it hard for ML/NLP? |
| :--- | :--- | :--- |
| **Gurmukhi Punjabi** | `ਮੈਂ ਸਿੰਗਲ ਕਮਰੇ ਲਈ ਅਰਜ਼ੀ ਕਿਵੇਂ ਦੇ ਸਕਦਾ ਹਾਂ?` | Native Indic abugida script; zero Unicode overlap with Latin |
| **Romanized Punjabi** | `Main single kamre layi arzi kiwen de sakda haan?` | Informal Latin spelling (`kiwen`/`kive`/`kiven`, no standard dictionary) |
| **Punjabi–English Code-Mixed** | `Main single room layi request kiwen kar sakda haan?` | Punjabi grammar + English vocabulary mixed mid-sentence |

**Why this matters:** Most student-project chatbots just report *"90% accuracy!"* on a random train/test split and call it a day. That hides three huge problems:
1. **Data leakage** — parallel translations of the same question ending up in both train and test.
2. **Cross-script collapse** — a model trained on Gurmukhi completely dying when a student types Romanized Punjabi.
3. **Semantic inconsistency** — predicting `Hostel` for Gurmukhi, `Fees` for Romanized, and `Admission` for Code-Mixed on the *exact same question*.

### Project Scope
- **Domain:** University Student Assistance
- **5 Intent Classes:** `Admission`, `Fees`, `Examination`, `Hostel`, `Placement`
- **3 Representations per Query:** `gurmukhi`, `romanized`, `code_mixed`
- **4 Research Questions:**
  - **RQ1 (Cross-Script Transfer):** What happens when you train on one script and test on another?
  - **RQ2 (Char vs. Word Features):** Do character n-grams beat word unigrams on noisy Punjabi spelling?
  - **RQ3 (Scenario Diversity):** With the *exact same* budget of 105 utterances, is it better to have **105 diverse questions** or **35 questions × 3 parallel rewrites**?
  - **RQ4 (Semantic Consistency):** How often does a model give the *same* (and *correct*) intent across all 3 forms of a query?

---

## 🏗️ End-to-End Pipeline

```mermaid
flowchart LR
    P0["P0: Research Protocol<br/>& Guardrails"] --> P1["P1: Data Collection<br/>150g / 450u + 7-Crit QA"]
    P1 --> P2["P2: Zero-Leakage Split<br/>70/15/15 (Group+Family)"]
    P2 --> P3["P3: Features<br/>96 Configs -> char_tfidf + Chi2"]
    P3 --> P4["P4: 6 Traditional ML<br/>Baselines (CV-tuned)"]
    P3 --> P5["P5: Pure NumPy<br/>ScratchDNN + Grad Checks"]
    P5 --> P6["P6: 6 Optimizers<br/>from Scratch"]
    P6 --> P7["P7: 4-Stage CV-Only<br/>HP Tuning"]
    P7 --> P8["P8: L1 / L2 / Dropout<br/>& Early Stopping"]
    P4 --> P9["P9: RQ1-RQ4 Novelty<br/>& Frozen Protocol"]
    P8 --> P9
    P9 --> P10["P10: One-Shot<br/>Sealed-Test Eval"]
    P10 --> P11["P11: Corrected Plots,<br/>Report, Notebooks & ZIP"]
```

---

## 📖 What I Actually Went Through (P0–P11)

As a CS student doing this **individually**, building the model was honestly only half the battle — keeping the data clean, honest, and leakage-free took way more discipline than I expected. Here is the real story, phase by phase:

### `P0` — Planning, Guardrails & Recovering My Own Repo
- Defined the 5-intent taxonomy, annotation rules, linguistic criteria, protected acronym whitelist (`B.Tech`, `M.Tech`, `CGPA`, `SGPA`, `GPA`, `NOC`, `DMC`, `Wi-Fi`, `TPO`, `MST`, `EST`, and later `PPO`), and strict phase-based guardrails.
- Set up a SHA-256 artifact manifest (`manifests/artifact_manifest.json`) so frozen files from earlier phases could never be silently overwritten.
- Reconciled legacy Phase 1 docs (`docs/phase1/`) into the updated `P0–P11` roadmap after carefully recovering 9 accidentally deleted tracked files from commit `379415e`.

### `P1-A` to `P1-D` — The Data Collection Rollercoaster
- **Attempted Hybrid Workflow (`P1-A` / `P1-B`):** Because writing 450 parallel utterances solo is tough, I built a model-independent rewrite pipeline and ran bounded local trials using **Qwen3-4B-Instruct** and **Qwen2.5-7B-Instruct** (`Q4_K_M`, Apache 2.0) via Ollama.
- **Reality Check:** **Both local models scored `0/6` usable Punjabi rewrites.** They translated into English, drifted into Hindi/Devanagari, hallucinated facts, or literally copied the input back. I kept every failed trial file as evidence and wrote automated QA checks (`representation_qa_v2/v3/v4.py`) to catch script contamination, Hindi drift, and danda (`।`) edge cases.
- **Honest Provenance Audit (`P1-C`):** Reconstructed field-level provenance for every pilot utterance. Out of the 150 pilot utterances, **87** had been drafted/edited with personal OpenAI ChatGPT Plus (and human-reviewed across all 7 criteria). Instead of pretending they were 100% human-written, I logged them explicitly as AI-assisted/edited and locked them **strictly inside `train.csv`**.
- **Blind Re-Annotation:** Re-annotated 30 pilot items blind (`opaque IDs`, separate sealed key) and logged that 1 item (`BLV5_30`) missed the 24-hour cooling-off target rather than hiding it.
- **100-Group Human Expansion (`P1-D`):** Wrote **100 brand-new base-query groups (300 utterances)** completely by hand without AI writing or rewriting, re-reviewed revisions `G062` and `G126`, kept edge case `G138` documented, added `PPO` for `G146`, and merged everything into the final **150 groups / 450 utterances** (`363` human + `87` AI-assisted).

### `P2` — Zero-Leakage Grouped Splitting & EDA
- Split by **both `group_id` and `scenario_family_id`** (stratified by `intent`) so related questions could *never* straddle splits:
  - `train.csv`: **105 groups / 315 utterances** (`228` human + `87` AI-assisted)
  - `val.csv`: **23 groups / 69 utterances** (**100% human-authored**)
  - `test_SEALED.csv`: **22 groups / 66 utterances** (**100% human-authored**, SHA-256 `706554b3…`, **locked until `P10`**)
- Confirmed `0` missing values, balanced intent × representation counts, and fit all vectorizers exclusively on `train.csv`.

### `P3` — 96 Feature Engineering Experiments
- Tested `word_bow`, `word_tfidf`, `char_bow`, and `char_tfidf` (`char_wb` 3–5 grams, sublinear TF) against `Chi²`, `Mutual Information`, and `TruncatedSVD` across **96 valid configurations** (explicitly skipping **12 `Naive Bayes + SVD`** runs because SVD produces negative values!).
- **Winner:** `char_tfidf (3–5g, sublinear_tf=True) + Chi²(k=2000)` — frozen as the shared input pipeline for every downstream model.

### `P4` — Six Traditional Machine Learning Baselines
- Tuned **KNN, Decision Tree, Random Forest, Naive Bayes, Logistic Regression, and Linear SVM** using group-aware 5-fold CV (fitting vectorizers & selectors *inside each fold*).
- On CV, `Linear SVM` led (`0.8536`); on the 100%-human validation set, `Naive Bayes` led (`0.7657`).

### `P5` — Building a Deep Neural Network From Scratch (Pure NumPy Only!)
- Wrote [`src/models/scratch_dnn.py`](src/models/scratch_dnn.py) using **zero** PyTorch, TensorFlow, Keras, autograd, or `sklearn` neural networks:
  - Configurable dense layers, `Random`/`Xavier`/`He` initialization
  - `Sigmoid`, `Tanh`, `ReLU`, `Leaky ReLU` + analytical derivatives
  - Numerically stable max-shifted `Softmax` & `Categorical Cross-Entropy`
  - Manual chain-rule backpropagation
- **Verified with Math:** Passed central finite-difference gradient checks (**`12/12 + 2/2`**), overfit a tiny 15-sample dataset to **`loss = 0.000384`, `acc = 1.0000`**, and confirmed exact bit-for-bit seed reproducibility (`max_abs_diff = 0.0`).
- **First Big Bug/Discovery:** Vanilla Mini-Batch GD with `lr=0.5` hit `0.8298` on CV, then **blew up past epoch 105** (crashing validation F1 to `0.1266` at epoch 150!).

### `P6` — Six Optimization Algorithms From Scratch
- Implemented **`Batch GD`, `SGD`, `Mini-Batch GD`, `Momentum`, `RMSProp`, and `Adam`** in [`src/optimization/optimizers.py`](src/optimization/optimizers.py) with independent per-tensor state and exact analytical unit tests.
- Diagnosed the P5 epoch-105 explosion: a `15.9×` gradient spike at `lr=0.5` (`13.6` mean spikes/run). Lowering `lr` to `0.1` eliminated every single spike (`0.0`). `Adam (lr=0.001)` achieved the highest final epoch-150 val F1 (`0.7379 ± 0.0000`).

### `P7` — 4-Stage CV-Only Hyperparameter Tuning
- Locked `val.csv` out of Stages 1–4 and tuned purely on group-CV:
  - Stage 1 (`Activation × Init`): **`Tanh + He`** won (`0.8340`); **every `Random` init and `Sigmoid` config collapsed to `~0.064`!**
  - Stage 2 (Learning rate): `MBGD lr=0.1` led CV; `Adam lr=1e-4` generalized smoother.
  - Stage 3–4 (Architecture & Batch size): Kept `[64, 32]` (`130,309` params) and compact `[32, 16]` (`64,645` params) at `bs=32, 150 epochs`.
  - Shortlisted `p7_alt_optimizer` (`Adam 1e-4`, `tanh+he`) reached **`0.7699 ± 0.0103`** val Macro-F1.

### `P8` — Regularization & Generalization From Scratch
- Implemented **weights-only L1, L2, inverted Dropout (disabled at eval), and Early Stopping** in [`src/optimization/regularization.py`](src/optimization/regularization.py) — gradient checks passed **`4/4` (`≤ 2.49e-10`)**.
- Used an *internal group-disjoint monitoring split* inside each CV fold so `val.csv` never leaked into stopping epochs.
- **`L2 = 1e-2`** boosted `Adam` CV by **`+3.35 pts`** (`0.7950 → 0.8285`) and halved weight norm `||W||_F` (`21.92 → 10.97`). Compact MBGD + ES chose an **86-epoch** refit budget (`0.679 s` median!).

### `P9` — Novelty Experiments & Pre-Test Lock
- Extended 3×3 cross-representation transfer, equal-budget mixed training, semantic triplet consistency, unified E2E vs. model-only timing/size, and paired group-bootstrap CIs (`B=2,000`) to both ML and scratch DNNs.
- Froze all 6 principal candidates + 7 comparison models in [`configs/p10_frozen_evaluation_protocol.json`](configs/p10_frozen_evaluation_protocol.json) **before** touching the test set.

### `P10` — The One-Shot Sealed-Test Moment of Truth
- Unsealed `data/splits/test_SEALED.csv` **exactly once** (`2026-12-27T19:34:07.481895+05:30`) with zero tuning or train+val refitting.
- Replicated both **RQ1** (cross-script collapse) and **RQ3** (equal-budget scenario diversity) cleanly on unseen human test data!

### `P11` — Catching My Own Plotting Bugs & Packaging
- Audited every P10 figure and caught **3 reporting bugs** — then regenerated versioned `v2` figures *without retraining or reopening the test set*:
  1. `p10_test_confusion_matrices_v2.png` — fixed titles to show exact **seed-42** metrics matching matrix counts (instead of 5-seed means).
  2. `p10_test_roc_curves_v2.png` — reconciled exact `roc_auc_score` (`seed=42` & 5-seed mean) vs. 200-pt linear interpolation.
  3. `p10_test_bootstrap_and_efficiency_v2.png` — widened x-axis `[0.28, 0.88]` so lower 95% CIs (`0.333`) stopped getting clipped.
- Built the full academic report, 4 executed notebooks, compliance matrix, reproducibility guide, `tests/test_p11_submission_integrity.py` (**`75/75` pytest passing**), and verified submission ZIP (`7.32 MB`).

---

## 🏆 Headline Results (Sealed Test Set, `n = 66` utterances / `22` 100%-human triplets)

| Rank | Model ID | Family | Principal? | Val F1 (`n=69`) | Test Acc (`n=66`) | Test Macro-F1 (± SD) | OvR ROC-AUC | E2E Train (ms) | Full Size (KB) |
| :---: | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **`ml_random_forest`** | Traditional ML | — | 0.6898 | **0.6818** | **0.6710** | 0.8560 | 405.1 | 7,298.3 |
| 2 | `ml_decision_tree` | Traditional ML | — | 0.6686 | 0.6667 | 0.6544 | 0.7845 | 68.3 | 434.5 |
| 3 | **`ml_logistic_regression`** | Traditional ML | ✓ | 0.7168 | 0.6515 | **0.6179** | 0.8971 | 311.3 | 482.9 |
| 4 | **`dnn_compact_mbgd_es`** | Pure NumPy DNN | ✓ | 0.7353 | 0.6485 | **0.6173 ± 0.0181** | 0.8963 | 781.2 | 909.4 |
| 5 | `dnn_p6_momentum` | Pure NumPy DNN | — | 0.7322 | 0.6485 | 0.6135 ± 0.0283 | 0.8937 | 3,800.5 | 1,422.4 |
| 6 | `dnn_adam_l2` | Pure NumPy DNN | ✓ | 0.7451 | 0.6424 | 0.6121 ± 0.0217 | 0.8883 | 7,899.2 | 1,422.4 |
| 7 | `ml_linear_svm` | Traditional ML | ✓ | 0.7296 | 0.6364 | 0.6062 | 0.8837 | **42.2** | **482.8** |
| 8 | `dnn_p6_adam` | Pure NumPy DNN | — | 0.7379 | 0.6364 | 0.5997 ± 0.0109 | **0.8983** | 7,355.6 | 1,422.4 |
| 9 | `ml_knn` | Traditional ML | — | 0.7411 | 0.6212 | 0.5984 | 0.8391 | 52.9 | 5,329.0 |
| 10 | `dnn_p6_mbgd_stable` | Pure NumPy DNN | — | 0.7270 | 0.6364 | 0.5981 ± 0.0201 | 0.8964 | 3,271.3 | 1,422.4 |
| 11 | `dnn_adam_unreg` | Pure NumPy DNN | ✓ | **0.7699** | 0.6242 | 0.5906 ± 0.0115 | 0.8850 | 6,519.0 | 1,422.4 |
| 12 | `dnn_p6_rmsprop` | Pure NumPy DNN | — | 0.7239 | 0.6273 | 0.5829 ± 0.0151 | 0.8436 | 5,322.1 | 1,422.4 |
| 13 | `ml_naive_bayes` | Traditional ML | ✓ | 0.7657 | 0.5909 | 0.5672 | 0.8551 | 43.0 | 560.9 |

> **Honest Takeaway:** `ml_random_forest` was the highest overall observed test performer (`0.6710`), `ml_logistic_regression` led the principal candidates (`0.6179`, triplet consistency **`0.8182`**), and our compact pure-NumPy DNN `dnn_compact_mbgd_es` (`[32, 16]`, 64,645 params) nearly tied it (`0.6173 ± 0.0181`, AUC `0.8963`, triplet consistency **`0.7909`**). **All 5 paired 22-group bootstrap 95% CIs cross zero**, so no model is claimed statistically superior at `n = 22` groups.

### What Replicated Strongly on the Unseen Test Set
- **RQ1 (Cross-Script Collapse):** Training on Gurmukhi and testing on Latin (or vice versa) collapses to **`~0.06–0.09` Macro-F1** with **`97.72%` all-zero target feature vectors**.
- **RQ2 (Char vs. Word):** `char_tfidf` beat `word_tfidf` in-representation by **`+0.09` to `+0.15` Macro-F1** across every model family.
- **RQ3 (Equal-Budget Scenario Diversity):** At the *exact same* 105-utterance budget, **every single model (6/6)** followed the exact monotonic order:
  `Single-Rep (105u: ~0.34–0.37)` **<** `Parallel (105u/35g: ~0.49–0.52)` **<** `Diverse (105u/105g: ~0.55–0.57)` **<** `Full (315u: ~0.57–0.62)`.
- **RQ4 (Semantic Consistency):** Even when models agree across all 3 scripts, **`19%–23%`** of triplets are **consistently wrong** (mostly `Examination → Hostel` and `Fees → Hostel` overlap: `38/396` and `37/396` seed-42 errors!).

---

## 📊 Results & Visualizations

### Traditional ML vs. Pure NumPy DNNs (Validation vs. Sealed Test)
![ML vs DNN test comparison](results/figures/p10_ml_vs_dnn_test_comparison.png)

### Corrected Confusion Matrices (`v2`, Exact Seed-42 Counts & Metrics)
![P10 confusion matrices v2](results/figures/p10_test_confusion_matrices_v2.png)

### RQ1 Cross-Script Collapse & RQ3 Equal-Budget Diversity (Sealed Test)
![P10 transfer and equal budget](results/figures/p10_test_transfer_and_equal_budget.png)

### Sampling Uncertainty (Unclipped 22-Group Bootstrap CIs) & Efficiency Trade-Off
![P10 bootstrap and efficiency v2](results/figures/p10_test_bootstrap_and_efficiency_v2.png)

### Pure NumPy Optimizer Convergence (`v2`, Full RMSProp Loss Curve)
![P6 optimizer convergence v2](results/figures/p6_optimizer_convergence_v2.png)

### Activation × Initialization Search (Why Random & Sigmoid Collapsed!)
![P7 activation init heatmap](results/figures/p7_activation_init_heatmap.png)

---

## 🔬 Things That Failed (and What I Learned)

I kept every negative result in the repo instead of hiding it:
1. **Local LLM Punjabi Rewriting (`Qwen3-4B`, `Qwen2.5-7B`):** `0/6` usable rewrites — heavy Hindi/Devanagari drift and English translation. *Lesson:* Always run a small human-graded trial before trusting a quantized 4B–7B model on a low-resource Indic script.
2. **P5 High Learning-Rate Overshoot (`lr=0.5`):** `13.6` mean loss spikes per run and late-epoch collapse (`0.7734 → 0.1266`). *Lesson:* Always plot full learning curves, not just peak-epoch accuracy.
3. **`Random` Init & `Sigmoid` Collapse (`P7`):** Every single `Random`/`Sigmoid` run collapsed to `~0.064` Macro-F1. *Lesson:* Proper variance scaling (`He`/`Xavier`) matters way more than tweaking hidden layer sizes.
4. **Internal Early-Stopping Split Cost (`P8`):** Carving a group-disjoint monitor inside tiny CV folds lowered CV F1 by `~7–9` pts. *Lesson:* Early stopping is not free on small datasets!
5. **Wide Bootstrap CIs (`P10`):** With 22 test groups, dataset-sampling uncertainty (`CI width ~0.28–0.41`) completely dwarfs random-seed SD (`0.00–0.028`). *Lesson:* Don't claim "Model A beats Model B!" from a 0.001 F1 gap.

---

## 🗂️ Repository Structure

```text
UCS551_Punjabi_Conversational_AI/
├── configs/
│   └── p10_frozen_evaluation_protocol.json   # Locked pre-test evaluation protocol
├── data/
│   ├── raw/                                  # 5 raw pilot & 100-group expansion CSVs
│   ├── processed/                            # Final 150g/450u dataset + QA/review logs
│   ├── splits/                               # Frozen train.csv, val.csv, test_SEALED.csv
│   └── features/                             # Train-only fitted BoW/TF-IDF matrices & pkls
├── src/
│   ├── data_collection/                      # Schema, QA v2-v4, blind re-annotation, merge
│   ├── preprocessing/                        # Grouped split, normalization, P3 96-config sweep
│   ├── models/                               # 6 traditional ML + pure NumPy ScratchDNN
│   ├── optimization/                         # 6 optimizers, trainer, L1/L2/Dropout/ES, P7/P8
│   └── evaluation/                           # P9 novelty, P10 sealed test, P11 plots/notebooks/ZIP
├── notebooks/
│   ├── 01_preprocessing_eda.ipynb            # Tasks 1–3 (executed & verified)
│   ├── 02_ml_baselines.ipynb                 # Task 4 + P4 novelty (executed & verified)
│   ├── 03_dnn_experiments.ipynb              # Tasks 5–8 pure NumPy (executed & verified)
│   └── 04_final_evaluation_and_novelty.ipynb # Task 9 read-only reporting (never opens test_SEALED)
├── report/
│   ├── UCS551_Punjabi_Intent_Research_Report.md
│   └── UCS551_Punjabi_Intent_Research_Report.html
├── results/
│   ├── tables/                               # All P2–P11 CSV/JSON tables & reconciliation audit
│   ├── figures/                              # 40 plots (incl. corrected v2 plots)
│   ├── p1c/, p1d/, trials/                   # Provenance audits & preserved local LLM trials
├── docs/
│   ├── p11_assignment_compliance_matrix.md   # Full Tasks 1–9 + Sec 5 & 6 compliance audit
│   ├── REPRODUCIBILITY_GUIDE.md              # Step-by-step reproduction instructions
│   ├── decision_log.md                       # Complete P0–P11 decision history
│   ├── project_status.md                     # Current phase & milestone summary
│   ├── requirement_traceability.md           # Assignment traceability matrix
│   ├── literature_verification_addendum.md   # Verified citations audit
│   └── phase_reports/                        # P03–P11 detailed phase completion reports
├── manifests/artifact_manifest.json          # SHA-256 integrity manifest (v2.6.0, 244/244 ok)
├── submission/
│   └── UCS551_Punjabi_Conversational_AI_Submission.zip  # Verified 7.32 MB final deliverable
├── tests/                                    # 75 automated pytest checks
└── requirements_p11_frozen.txt               # Exact pinned Python 3.12.6 dependencies
```

---

## ⚡ How to Run It Yourself

### 1. Setup Environment
```powershell
git clone https://github.com/tanay-cse/UCS551_Punjabi_Conversational_AI.git
cd UCS551_Punjabi_Conversational_AI
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements_p11_frozen.txt
```

### 2. Run the Full Verification Suite (`75/75` Tests)
```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -v
```
This checks pure-NumPy isolation, numerical gradients, zero train/val/test leakage, notebook validity, submission ZIP integrity, and frozen SHA-256 hashes — **without** re-running sealed-test inference.

### 3. Regenerate P11 Outputs (Read-Only from Saved Results)
```powershell
# Regenerate corrected v2 P10 figures & reconciliation audit (no retraining!)
.\.venv\Scripts\python.exe src/evaluation/p11_regenerate_p10_plots_v2.py

# Rebuild & execute all 4 task-wise notebooks cleanly
.\.venv\Scripts\python.exe src/evaluation/p11_build_and_verify_notebooks.py

# Re-render standalone HTML report from Markdown
.\.venv\Scripts\python.exe src/evaluation/p11_render_report_html.py
```

> **Note:** Official P10 sealed-test predictions are already persisted in `results/tables/p10_test_predictions_raw.json`. You do **not** need to re-run `src/evaluation/p10_run_sealed_test_eval.py`. Full `P2–P9` reproduction commands are listed in [`docs/REPRODUCIBILITY_GUIDE.md`](docs/REPRODUCIBILITY_GUIDE.md).

---

## ⚖️ Ethics, Provenance & Limitations

- **Transparent Authorship:** Out of **450 total utterances**, **363 (80.7%)** are independently human-authored and **87 (19.3%)** are human-reviewed AI-assisted/edited pilot utterances generated via personal OpenAI ChatGPT Plus. Both `val.csv` (`69u`) and `test_SEALED.csv` (`66u`) are **100% independently human-authored**.
- **Single-Author Corpus:** Intra-annotator consistency (not inter-annotator agreement) was measured on a 30-item blind pilot subset, with the 1 cooling-off exception (`BLV5_30`) explicitly documented.
- **No Overclaiming:** Dataset size (`150` groups / `22` test groups) yields wide bootstrap CIs; findings focus on structural robustness patterns (`RQ1–RQ4`) rather than claiming a single statistically dominant architecture.
- **Verified References Only:** Full report cites only verified primary sources (*PunjabiSafetyBench*, MASSIVE, MuRIL, XLM-RoBERTa, Cohen 1960, Glorot & Bengio 2010, He et al. 2015, Srivastava et al. 2014, Kingma & Ba 2015, Pedregosa et al. 2011, Harris et al. 2020) — see [`docs/literature_verification_addendum.md`](docs/literature_verification_addendum.md).

---

<div align="center">

**Read the full report:** [Markdown](report/UCS551_Punjabi_Intent_Research_Report.md) • [Standalone HTML](report/UCS551_Punjabi_Intent_Research_Report.html) • [Compliance Matrix](docs/p11_assignment_compliance_matrix.md) • [Final Submission ZIP](submission/UCS551_Punjabi_Conversational_AI_Submission.zip)

*Built for **UCS551 — Conversational AI** by [tanay-cse](https://github.com/tanay-cse).*

</div>
