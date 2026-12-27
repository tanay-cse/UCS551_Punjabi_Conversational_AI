# Beyond Accuracy: Linguistic Robustness and Generalization of Lightweight Intent Classifiers for Low-Resource Punjabi Conversational AI

**Course:** UCS551 — Conversational AI (Accelerated Data Science Mini Project)  
**Researcher:** Individual Student Researcher (Fluent Gurmukhi Proficiency)  
**Domain:** University Student Assistance (`Admission`, `Fees`, `Examination`, `Hostel`, `Placement`)  
**Linguistic Representations:** Gurmukhi Punjabi (`ਪੰਜਾਬੀ`), Romanized Punjabi, Punjabi–English Code-Mixed  
**Submission Deadline:** December 31, 2026 *(extended from December 25, 2026; see `docs/p0_deadline_schedule_amendment_v1.md`)*  
**Report Version:** `1.0.0` (Phase `P11`, read-only synthesis of frozen `P0`–`P10` experimental artifacts)  
**Official Sealed-Test Unsealing Timestamp:** `2026-12-27T19:34:07.481895+05:30`

---

## 1. Abstract & Keywords

Low-resource conversational AI systems deployed for regional-language university student support rarely encounter utterances written in a single standardized script. Punjabi speakers routinely alternate between native **Gurmukhi** script, informal **Romanized Punjabi**, and **Punjabi–English code-mixed** phrasing to express identical communicative intents. This study investigates the linguistic robustness, cross-representation transferability, data-diversity efficiency, semantic triplet consistency, and computational footprint of lightweight intent classifiers across a custom, group-aligned, 5-intent Punjabi student-assistance corpus (**150 base-query groups; 450 utterances**; 363 independently human-authored + 87 ChatGPT Plus AI-assisted/edited utterances strictly isolated to training).

All mandatory UCS551 tasks were implemented reproducibly with strict leakage control: `train.csv` (**105 groups / 315 utterances**), `val.csv` (**23 groups / 69 utterances, 100% human**), and `test_SEALED.csv` (**22 groups / 66 utterances, 100% human**, SHA-256 `706554b3…`, unsealed once for final evaluation). Following a 96-configuration feature-engineering study (`char_tfidf` 3–5 grams + `Chi²(k=2000)` selected via group-aware CV), we compare six traditional machine learning baselines against a **pure NumPy Deep Neural Network (`ScratchDNN`)** implemented entirely from scratch (zero PyTorch, TensorFlow, Keras, or scikit-learn neural networks), verified by central finite-difference gradient checks, six custom optimizers (`Batch GD`, `SGD`, `Mini-Batch GD`, `Momentum`, `RMSProp`, `Adam`), four-stage CV-only hyperparameter tuning, and pure NumPy regularization (`L1`, `L2`, inverted `Dropout`, and internal-monitor `Early Stopping`).

On the one-shot sealed test set (`n = 66` utterances; `22` triplets), **`ml_random_forest`** achieved the highest observed overall Macro-F1 (**0.6710**, Acc **0.6818**, OvR ROC-AUC **0.8560**), **`ml_logistic_regression`** achieved the highest observed Macro-F1 among the six pre-selected principal candidates (**0.6179**, Acc **0.6515**, AUC **0.8971**, triplet consistency **0.8182**, All-3-Correct **0.5909**), and **`dnn_compact_mbgd_es`** (`[2000→32→16→5]`, 64,645 parameters, 86-epoch CV-derived refit) achieved the highest observed Macro-F1 among scratch NumPy DNNs (**0.6173 ± 0.0181**, Acc **0.6485 ± 0.0177**, AUC **0.8963**, triplet consistency **0.7909**, All-3-Correct **0.5818**). Paired 22-group bootstrap 95% confidence intervals across all five principal comparisons cross zero, indicating that no statistically significant superiority can be claimed at this test-set size. However, two structural robustness findings replicated cleanly from validation to sealed test across every model family: (1) severe **cross-script transfer collapse** (`~0.06–0.07` Macro-F1 with **97.72%** all-zero feature vectors between Gurmukhi and Latin scripts), and (2) exact monotonic **equal-budget scenario-diversity gains** (`Single-Rep < Parallel 35g < Diverse 105g < Full 315u`).

**Keywords:** Low-Resource NLP, Punjabi Intent Classification, Code-Mixing, Cross-Script Robustness, Scratch NumPy DNN, Optimization Algorithms, Group-Aware Evaluation, Semantic Consistency.

---

## 2. Introduction

University student-assistance chatbots handle high-frequency administrative inquiries spanning admissions, fee deadlines, examination rules, hostel accommodation, and placement eligibility. While English-language FAQ classifiers have matured, regional-language Indian university communities communicate fluidly across multiple orthographic and linguistic registers. In Punjabi higher-education settings, a single student need—such as requesting a hostel room transfer or checking exam registration deadlines—commonly appears in three distinct forms:

1. **Gurmukhi Punjabi (`gurmukhi`):** Native abugida script (e.g., *“ਮੈਂ ਸਿੰਗਲ ਕਮਰੇ ਲਈ ਅਰਜ਼ੀ ਕਿਵੇਂ ਦੇ ਸਕਦਾ ਹਾਂ?”*).
2. **Romanized Punjabi (`romanized`):** Informal Latin-script transliteration without standardized spelling (e.g., *“Main single kamre layi arzi kiwen de sakda haan?”*).
3. **Punjabi–English Code-Mixed (`code_mixed`):** Punjabi morphosyntax combined with natural English academic vocabulary (e.g., *“Main single room layi request kiwen kar sakda haan?”*).

Standard evaluation practices that report only pooled accuracy on randomly split utterances hide three critical failure modes: (i) **data leakage** when parallel rewrites or closely related scenarios appear across train and test splits, (ii) **cross-script vocabulary collapse** when sparse lexical models trained on one script encounter another, and (iii) **semantic inconsistency** when a classifier predicts different intents for parallel translations of the exact same underlying query.

This project addresses these challenges within the strict algorithmic, mathematical, and reproducibility constraints of **UCS551**, combining lightweight classical ML baselines with a fully transparent, from-scratch NumPy DNN pipeline.

---

## 3. Literature Review & Research Gap

The literature foundation for this project follows the verified scope established in `docs/literature_verification_addendum.md`. *(Per guardrail G7, unverified numeric claims—such as broad ranges on social-media corpus sizes or generic chatbot accuracies—are intentionally excluded.)*

- **Cross-Script Safety & Intent Degradation in Punjabi:** *PunjabiSafetyBench* (*“Same Intent, Different Script: Cross-Script Safety Degradation in LLMs Across Punjabi Sociolinguistic Variants”*, EMNLP / ACL Anthology) evaluates 2,156 instances (300 base intents) across six Punjabi sociolinguistic variants including Gurmukhi, Shahmukhi, Romanized, and code-mixed text, demonstrating systematic cross-script degradation ($\Delta_{\text{CS}}$) even in modern large language models.
- **Multilingual & Indic Intent Benchmarks:**
  - **MASSIVE** (FitzGerald et al., 2023) provides a 51-language natural language understanding benchmark for intent classification and slot filling, highlighting substantial cross-lingual performance gaps for lower-resource languages.
  - **MuRIL** (Khanuja et al., 2021) introduces multilingual representations pre-trained specifically for Indian languages (including Punjabi) with transliterated text pairs to bridge native-script and Romanized representations.
  - **XLM-RoBERTa** (Conneau et al., 2020) demonstrates strong multilingual transfer across 100 languages but requires substantial compute and memory compared with lightweight CPU-deployable classifiers.
- **Foundational Optimization, Initialization & Evaluation Literature:** Xavier/Glorot initialization (Glorot & Bengio, 2010), He initialization (He et al., 2015), Dropout regularization (Srivastava et al., 2014), Adam adaptive moment estimation (Kingma & Ba, 2015), Cohen's kappa for annotator agreement (Cohen, 1960), NumPy array computation (Harris et al., 2020), and `scikit-learn` classical ML tooling (Pedregosa et al., 2011).

**Research Gap:** Existing Punjabi code-mixed corpora focus primarily on social-media language identification or sentiment rather than **parallel university intent triplets**, while large multilingual transformers are expensive for local, lightweight deployment. Very few educational or reproducible benchmarks simultaneously compare: (a) traditional ML against a pure NumPy DNN across all three Punjabi representations under strict group- and scenario-family-isolated splits, (b) controlled optimization/regularization ablations, (c) cross-representation zero-shot transfer, (d) equal-budget scenario diversity vs. parallel duplication, and (e) semantic prediction consistency across parallel triplets.

---

## 4. Research Objectives, Questions & Hypotheses

The study evaluates four primary research questions (**RQ1–RQ4**) alongside mandatory UCS551 implementation objectives:

- **RQ1 (Cross-Representation Transfer):** How severely do sparse lexical classifiers (both traditional ML and scratch NumPy DNNs) degrade when trained on one Punjabi representation and tested on another—particularly across scripts (Gurmukhi ↔ Latin)?
  - *Hypothesis H1:* Same-script transfer (Romanized ↔ Code-Mixed) will retain partial accuracy due to shared Latin tokens and English loanwords, whereas cross-script transfer (Gurmukhi ↔ Latin) will collapse near random chance due to disjoint vocabularies.
- **RQ2 (Character vs. Word Features):** Do character n-grams (`char_tfidf`, 3–5 grams) outperform word unigrams (`word_tfidf`) for handling informal Punjabi spelling variation and code-mixed morphology?
  - *Hypothesis H2:* Character n-grams will better tolerate Romanized spelling noise and inflectional suffixes than word-level features, though neither can bridge Gurmukhi ↔ Latin without transliteration.
- **RQ3 (Equal-Budget Scenario Diversity):** Holding total training-utterance budget constant at **105 utterances**, does sampling **1 utterance each from 105 diverse scenario groups** outperform **3 parallel utterances from 35 groups** (or 105 utterances from a single representation)?
  - *Hypothesis H3:* `Single-Rep (105u) < Parallel (105u/35g) < Diverse (105u/105g) < Full (315u/105g)` will hold monotonically across model families.
- **RQ4 (Semantic Prediction Consistency):** When evaluated on aligned human-authored test triplets (`group_id`), how often do classifiers produce *all-three-correct* predictions versus *consistent-incorrect* or *disagreeing* predictions across scripts?

---

## 5. Dataset Development, Linguistic Representations, Annotation & Provenance

### 5.1 Intent Taxonomy & Domain Scope
Five balanced university student-assistance intents were defined (`docs/phase1/02_intent_taxonomy_and_annotation_guidelines.md`), with **30 base-query groups (90 utterances) per intent** in the final 150-group dataset:
1. **`Admission`:** eligibility, domicile quotas, application portals, documents, counseling.
2. **`Fees`:** semester deadlines, late fines, scholarships, refunds, payment confirmation.
3. **`Examination`:** MST/EST dates, admit cards, re-evaluation, backlogs, CGPA/SGPA/DMC.
4. **`Hostel`:** room allocation, single-room requests, transfers, mess bills, Wi-Fi/maintenance.
5. **`Placement`:** TPO registration, PPO rules, CGPA cutoffs, internship NOC, interview schedules.

A protected acronym whitelist (`B.Tech`, `M.Tech`, `CGPA`, `SGPA`, `GPA`, `NOC`, `DMC`, `Wi-Fi`, `TPO`, `MST`, `EST`, and **`PPO`** added during expansion review of `G146`) ensured academic abbreviations were preserved consistently without falsely triggering script-contamination flags.

### 5.2 Schema & Controlled Provenance Evolution
The final dataset follows **provenance schema v2.0 (27 columns)**, preserving `sample_id`, `group_id`, `scenario_family_id`, `text`, `intent`, `linguistic_representation`, `author_id`, `source_type`, `source_reference`, `is_self_authored`, `annotation_status`, `review_status`, plus metadata (`scenario_topic`, `speech_act`, marked as AI-assisted metadata).

Methodological amendments were transparently versioned and frozen:
- **Initial Hybrid Amendment (`v1.0`):** Authorized exploring local LLMs (`Qwen3-4B-Instruct`, `Qwen2.5-7B-Instruct`) for rewriting human base queries. Both local LLMs failed bounded Punjabi quality trials (**0/6 usable candidates**, exhibiting English translation, Hindi/Devanagari drift, hallucinations, and copying) and were formally rejected (`docs/p0_human_authored_fallback_amendment_v1.md`).
- **Provenance Reconciliation (`docs/p0_provenance_reconciliation_amendment_v1.md`):** After field-level provenance reconstruction of the completed pilot worksheet (`pilot_human_completed_v3.csv`), **87 pilot utterances** originating from personal **OpenAI ChatGPT Plus** in-session drafting/editing (subsequently human-reviewed against all 7 criteria) were accurately tagged as AI-assisted/edited rather than human-authored, conditional on verified coursework and non-commercial academic research permissions. All **100 expansion groups (300 utterances)** were independently human-authored (AI suggested *topics only* for some scenarios).

| Provenance Category | Pilot (`50g / 150u`) | Expansion (`100g / 300u`) | Final Dataset (`150g / 450u`) | Permitted Splits |
| :--- | ---: | ---: | ---: | :--- |
| Independently human-authored | 63 | 300 | **363 (80.7%)** | `train`, `val`, `test_SEALED` |
| AI-assisted / AI-edited (human-reviewed) | 87 | 0 | **87 (19.3%)** | **`train` ONLY** |
| **Total Utterances** | **150** | **300** | **450 (100.0%)** | `train` 315 / `val` 69 / `test` 66 |

> **Table 1.** Final corpus authorship and split-isolation policy (`data/processed/punjabi_intent_final_150g_v1.csv`). Zero AI-assisted utterances appear in `val.csv` or `test_SEALED.csv`.

Every utterance underwent a **7-criterion human review**: meaning preservation, intent consistency, linguistic representation correctness, naturalness, grammatical acceptability, absence of new facts, and absence of PII.

---

## 6. Pilot Validation, Intra-Annotator Consistency & Grouped Data Splitting

### 6.1 Pilot QA, Blind Re-Annotation & Documented Exceptions
The 50-group / 150-utterance pilot (`pilot_review_candidate_v5.csv`) completed a 30-row blind re-annotation (`pilot_blind_reannotation_completed_v5.csv`) with opaque IDs and a separate sealed key (`pilot_blind_key_v5_DO_NOT_OPEN.json`). Key outcomes and transparently recorded exceptions:
- **Documented Cooling-Off Exception:** One item (`BLV5_30`) did not satisfy the 24-hour cooling-off target between original review and blind re-annotation; recorded transparently rather than discarded or silently altered.
- **Linguistic Edge-Case Limitations Retained:** `G029:romanized` (pilot) and `G138` (expansion loanword edge case) were kept unchanged and documented as corpus limitations. `G146` was retained with `PPO` formally added to the protected acronym list.
- **150-Group Contingency:** Following the revised December 31, 2026 schedule, the project adopted the approved 150-group / 450-utterance contingency (50 pilot + 100 expansion groups) rather than 200–300 groups, prioritizing clean human validation/test splits and full experimental rigor over corpus volume.
- **Expansion Re-Review:** `G062` (domicile quota) and `G126` (single room request) were revised manually without AI, re-reviewed against all 7 criteria (`ACCEPTED`, Reviewer `001`), and merged into `punjabi_intent_final_150g_v1.csv`.

### 6.2 Zero-Leakage Grouped Split & Sealed-Test Protocol
Data partitioning (`src/preprocessing/p2_merge_and_split.py`) enforced strict isolation by **both `group_id` and `scenario_family_id`**, stratified by `intent`, using a **70 / 15 / 15** split ratio:
- **`data/splits/train.csv`:** 105 groups / **315 utterances** (72.38% human, 27.62% AI-assisted/edited).
- **`data/splits/val.csv`:** 23 groups / **69 utterances** (**100% independently human-authored**).
- **`data/splits/test_SEALED.csv`:** 22 groups / **66 utterances** (**100% independently human-authored**, SHA-256: `706554b305143d5809663343789a475dc5afbaa6d811d4c3e92ddaaee97779af`).

Zero group-ID or scenario-family overlaps exist across splits (verified by `tests/test_p2_splits_and_features.py`). `test_SEALED.csv` remained strictly sealed through `P2`–`P9` and was unsealed **exactly once** in `P10` under frozen protocol `configs/p10_frozen_evaluation_protocol.json` (`test_used_for_tuning = false`, `train_plus_val_refit = false`).

---

## 7. Exploratory Data Analysis & Train-Only Preprocessing

Exploratory analysis (`results/tables/p2_eda_summary.json`, computed on `train.csv` and `val.csv` without accessing `test_SEALED.csv`) confirmed **0 missing text values** and balanced intent × representation counts.

| Representation | Mean Char Length | Min–Max Char Length | Mean Word Length | Min–Max Word Length | Val Word OOV Rate (`word_bow`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Gurmukhi** | 68.40 | 40–124 | 13.26 | 6–26 | 17.73% |
| **Romanized** | 76.77 | 43–140 | 13.13 | 6–26 | 18.98% |
| **Code-Mixed** | 73.07 | 43–124 | 12.35 | 7–23 | 15.36% |

> **Table 2.** Training-set utterance length statistics and validation word-level OOV rates (`results/tables/p2_eda_summary.json`).

Speech-act distribution in `train.csv`: `wh_question` (99), `yes_no` (75), `procedural` (75), `problem_report` (66). All vectorizers, vocabularies, and feature selectors were **fit exclusively on training data** (or inside each CV training fold during cross-validation). Normalization (`src/preprocessing/p2_features.py`) performs Unicode NFC normalization, zero-width character stripping, whitespace collapsing, and lowercase normalization for Latin tokens while preserving Gurmukhi characters and protected academic acronyms.

![Class and representation distribution](file:///c:/UCS551_Punjabi_Conversational_AI/results/figures/p2_class_representation_distribution.png)
*Figure 1. Balanced intent × linguistic representation distribution across the frozen dataset splits.*

![Provenance composition](file:///c:/UCS551_Punjabi_Conversational_AI/results/figures/p2_provenance_composition.png)
*Figure 2. Authorship provenance composition showing AI-assisted/edited utterances strictly isolated inside `train.csv`.*

---

## 8. Feature Extraction, Feature Selection & Dimensionality Reduction

In Phase `P3` (`src/preprocessing/p3_feature_experiments.py`), **96 valid configurations** were evaluated using group-aware 5-fold CV on `train.csv` (with **12 Naive Bayes + TruncatedSVD combinations explicitly skipped** because SVD produces negative values incompatible with `MultinomialNB`). Feature spaces spanned:
- `word_bow` / `word_tfidf`: unigrams/bigrams (**3,865** full-train terms, density `0.0064`).
- `char_bow` / `char_tfidf`: `char_wb` (3–5) grams with sublinear TF (**11,248** full-train terms, density `0.01234`).
- **Selection / Reduction Regimes:** Full vocabulary, `SelectKBest(chi2)` (`k ∈ {500, 1500, 2000, 3000}`), `SelectKBest(mutual_info_classif)` (via `SafeSelectKBest` dense-on-fit wrapper), and `TruncatedSVD` (`n ∈ {50, 100, 200}`).

**Selected Primary Pipeline:** `char_tfidf (char_wb 3–5g, sublinear_tf=True) + Chi²(k=2000)` achieved the highest group-CV performance (`0.8417` top feature-selection configuration) and was frozen as the shared comparable input pipeline for `P4`–`P10`. Noticeably, `word_tfidf` + `char_tfidf` cross-representation previews already exposed **95.65%–100% all-zero feature vector rates** when trained on Gurmukhi and transformed on Latin scripts (or vice versa).

![P3 feature selection and dimensionality reduction heatmap](file:///c:/UCS551_Punjabi_Conversational_AI/results/figures/p3_feature_selection_dimred_comparison_v2.png)
*Figure 3. Corrected P3 heatmap (`v2`) comparing CV Macro-F1 across vectorizers, feature selection (Chi², MI), and TruncatedSVD regimes.*

---

## 9. Traditional Machine Learning Baselines

All six approved traditional ML classifiers (`src/models/p4_traditional_ml.py`) were tuned via bounded, fold-local group-aware 5-fold CV on `train.csv` using `char_tfidf + Chi²(k=2000)` (`val.csv` used strictly for post-tuning evaluation):

| Model | Selected Hyperparameters | Score Method | 5-Fold CV Macro-F1 (Mean ± SD) | Val Accuracy (`n=69`) | Val Macro-F1 (`n=69`) | Val OvR ROC-AUC | Val Infer (ms) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **KNN** | `k=11, cosine, distance` | `predict_proba` | 0.8100 ± 0.0820 | 0.7391 | 0.7411 | 0.8844 | 6.98 |
| **Decision Tree** | `gini, max_depth=None` | `predict_proba` | 0.6974 ± 0.0303 | 0.6812 | 0.6686 | 0.8041 | 5.80 |
| **Random Forest** | `n_estimators=200, gini` | `predict_proba` | 0.7930 ± 0.0363 | 0.6957 | 0.6898 | 0.8882 | 22.33 |
| **Naive Bayes** | `alpha=0.1` (nonnegative) | `predict_proba` | 0.7889 ± 0.0870 | **0.7681** | **0.7657** | **0.9339** | 5.68 |
| **Logistic Regression** | `C=10.0` | `predict_proba` | 0.8392 ± 0.0364 | 0.7246 | 0.7168 | 0.9314 | 6.38 |
| **Linear SVM** | `C=2.0` | `decision_function` | **0.8536 ± 0.0243** | 0.7391 | 0.7296 | 0.9157 | 6.06 |

> **Table 3.** P4 traditional ML baseline results (`results/tables/p4_ml_best_per_model.csv`). Notice the CV-to-validation ordering shift: `Linear SVM` led CV (`0.8536`), while `Naive Bayes` led the 100%-human validation set (`0.7657`).

![P4 ML model comparison](file:///c:/UCS551_Punjabi_Conversational_AI/results/figures/p4_ml_model_comparison.png)
*Figure 4. Traditional ML baseline CV vs. validation performance comparison across the six approved classifiers.*

---

## 10. Mathematical Formulation & Scratch NumPy DNN Implementation

The mandatory UCS551 Deep Neural Network (`src/models/scratch_dnn.py`, class `ScratchDNN`) is implemented **100% from scratch in NumPy** (`zero PyTorch / TensorFlow / Keras / autograd / sklearn MLP`).

### 10.1 Forward Propagation
For an $L$-layer fully connected network with input matrix $\mathbf{X} \in \mathbb{R}^{B \times d_0}$ (mini-batch size $B$), weight matrices $\mathbf{W}^{(l)} \in \mathbb{R}^{d_{l-1} \times d_l}$, and bias vectors $\mathbf{b}^{(l)} \in \mathbb{R}^{1 \times d_l}$:

$$\mathbf{Z}^{(l)} = \mathbf{A}^{(l-1)}\mathbf{W}^{(l)} + \mathbf{b}^{(l)}, \qquad \mathbf{A}^{(l)} = g^{(l)}\!\left(\mathbf{Z}^{(l)}\right), \qquad l = 1, \dots, L-1$$

with $\mathbf{A}^{(0)} = \mathbf{X}$.

### 10.2 Activation Functions & Derivatives
- **Sigmoid:** $\sigma(z) = \frac{1}{1 + e^{-z}}$, $\quad \sigma'(z) = \sigma(z)\bigl(1 - \sigma(z)\bigr)$
- **Tanh:** $\tanh(z) = \frac{e^{z} - e^{-z}}{e^{z} + e^{-z}}$, $\quad \tanh'(z) = 1 - \tanh^2(z)$
- **ReLU:** $\text{ReLU}(z) = \max(0, z)$, $\quad \text{ReLU}'(z) = \mathbb{I}(z > 0)$
- **Leaky ReLU ($\alpha = 0.01$):** $\text{LReLU}(z) = \max(\alpha z, z)$, $\quad \text{LReLU}'(z) = \begin{cases} 1 & z > 0 \\ \alpha & z \le 0 \end{cases}$

### 10.3 Numerically Stable Softmax & Categorical Cross-Entropy Loss
At output layer $L$ (with $C = 5$ classes), shifting logits by the row-wise maximum prevents overflow:

$$\hat{y}_{ic} = \frac{\exp\!\left(z_{ic}^{(L)} - \max_j z_{ij}^{(L)}\right)}{\sum_{k=1}^{C} \exp\!\left(z_{ik}^{(L)} - \max_j z_{ij}^{(L)}\right)}, \qquad \mathcal{L}_{\text{CE}} = -\frac{1}{B} \sum_{i=1}^{B} \sum_{c=1}^{C} y_{ic} \log\!\left(\operatorname{clip}(\hat{y}_{ic}, \epsilon, 1)\right)$$

with $\epsilon = 10^{-12}$.

### 10.4 Analytical Backpropagation Derivations
Combining Softmax and Categorical Cross-Entropy yields the clean output gradient:

$$\mathbf{dZ}^{(L)} = \frac{1}{B}\left(\hat{\mathbf{Y}} - \mathbf{Y}\right)$$

For every layer $l = L, L-1, \dots, 1$:

$$\nabla_{\mathbf{W}^{(l)}} \mathcal{L} = \left(\mathbf{A}^{(l-1)}\right)^{\!\top} \mathbf{dZ}^{(l)}, \qquad \nabla_{\mathbf{b}^{(l)}} \mathcal{L} = \sum_{i=1}^{B} \mathbf{dZ}_{i}^{(l)}$$

and for hidden layers $l > 1$:

$$\mathbf{dA}^{(l-1)} = \mathbf{dZ}^{(l)} \left(\mathbf{W}^{(l)}\right)^{\!\top}, \qquad \mathbf{dZ}^{(l-1)} = \mathbf{dA}^{(l-1)} \odot g^{(l-1)\prime}\!\left(\mathbf{Z}^{(l-1)}\right)$$

### 10.5 Numerical Verification & P5 Baseline Diagnostics
- **Central Finite-Difference Gradient Check** (`src/models/p5_verify_and_baseline.py`, `results/tables/p5_gradient_check.json`): **12/12 + 2/2 passed** (`eps = 1e-6`, target relative error `< 1e-5`), with IEEE-754 float64 cancellation on tiny `std=0.01` random-init biases verified cleanly (`abs_err <= 5.36e-11`).
- **Tiny-Dataset Overfitting Sanity Check** (`results/tables/p5_tiny_overfit_sanity.json`): 15 samples (3 per intent), `[1614→32→16→5]` (52,293 params), 250 epochs reached **loss = 0.000384, training accuracy = 1.0000** in `0.57 s`.
- **Reproducibility Check:** Identical seeds produced exact zero weight/bias differences (`max_abs_weight_diff = 0.0`, `max_abs_bias_diff = 0.0`).
- **P5 Baseline (`[2000→64→32→5]`, 130,309 params, ReLU, He init, MBGD `lr=0.5`, `bs=32`, 150 ep):** Achieved **5-fold CV Macro-F1 = 0.8298 ± 0.0455**, but suffered a sharp late-training overshoot past epoch 105 (exploratory peak val F1 `0.7734` at epoch 71 vs. final epoch-150 val F1 `0.1266`). This instability motivated the controlled optimizer study in `P6`.

---

## 11. Optimization Algorithms from Scratch (`P6`)

Six pure NumPy optimization algorithms were implemented in `src/optimization/optimizers.py` with independent per-tensor state and reset hooks:

1. **Batch GD** (`batch_size = N`): $\theta \leftarrow \theta - \eta \nabla_\theta \mathcal{L}$ (1 update/epoch).
2. **SGD** (`batch_size = 1`): sample-wise update (315 updates/epoch).
3. **Mini-Batch GD** (`batch_size = 32`): 10 updates/epoch.
4. **Momentum** ($\beta = 0.9$): $\mathbf{v}_t = \beta \mathbf{v}_{t-1} + \nabla_\theta \mathcal{L}, \quad \theta_t = \theta_{t-1} - \eta \mathbf{v}_t$.
5. **RMSProp** ($\rho = 0.9, \epsilon = 10^{-8}$): $\mathbf{s}_t = \rho \mathbf{s}_{t-1} + (1-\rho)(\nabla_\theta \mathcal{L})^2, \quad \theta_t = \theta_{t-1} - \frac{\eta}{\sqrt{\mathbf{s}_t} + \epsilon} \nabla_\theta \mathcal{L}$.
6. **Adam** ($\beta_1 = 0.9, \beta_2 = 0.999, \epsilon = 10^{-8}$):
   $$\mathbf{m}_t = \beta_1 \mathbf{m}_{t-1} + (1-\beta_1)g_t, \quad \mathbf{v}_t = \beta_2 \mathbf{v}_{t-1} + (1-\beta_2)g_t^2, \quad \hat{\mathbf{m}}_t = \frac{\mathbf{m}_t}{1-\beta_1^t}, \quad \hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1-\beta_2^t}, \quad \theta_t = \theta_{t-1} - \frac{\eta \hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon}$$

| Optimizer | Batch | Total Updates (150 ep) | 5-Fold CV Macro-F1 | Val Macro-F1 (Final ep 150) | Exploratory Peak Val F1 | Loss Spikes | Mean Train Time (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Batch GD (`lr=0.5`)** | 315 | 150 | 0.6138 ± 0.0828 | 0.5314 ± 0.0904 | 0.7510 | 2.6 | 5.64 |
| **SGD (`lr=0.01`)** | 1 | 47,250 | 0.8108 ± 0.0535 | 0.7289 ± 0.0132 | 0.7640 | 0.0 | 61.10 |
| **MBGD P5 Ref (`lr=0.5`)** | 32 | 1,500 | **0.8298 ± 0.0455** | 0.5333 ± 0.2518 | 0.7758 | **13.6** | 22.02 |
| **MBGD Stable (`lr=0.1`)** | 32 | 1,500 | 0.8271 ± 0.0358 | 0.7270 ± 0.0129 | 0.7606 | 0.0 | 12.32 |
| **Momentum (`lr=0.05, β=0.9`)** | 32 | 1,500 | 0.8023 ± 0.0596 | 0.7322 ± 0.0102 | 0.7566 | 0.0 | 42.59 |
| **RMSProp (`lr=0.001, ρ=0.9`)** | 32 | 1,500 | 0.7728 ± 0.0660 | 0.7239 ± 0.0000 | **0.7833** | 0.0 | 45.92 |
| **Adam (`lr=0.001`)** | 32 | 1,500 | 0.7981 ± 0.0431 | **0.7379 ± 0.0000** | 0.7813 | 0.0 | 49.87 |

> **Table 4.** P6 controlled optimizer comparison (5 matched seeds `42–46`, `2000→64→32→5`, ReLU, He init, fixed 150 epochs, zero regularization; `results/tables/p6_optimizer_summary.csv`). Reducing MBGD `lr` from `0.5` to `0.1` completely eliminated the P5 overshoot (`13.6 → 0.0` loss spikes; val SD `0.2518 → 0.0129`).

![P6 optimizer convergence v2](file:///c:/UCS551_Punjabi_Conversational_AI/results/figures/p6_optimizer_convergence_v2.png)
*Figure 5. Corrected P6 convergence curves (`v2`) showing full validation-loss trajectories including RMSProp.*

![P6 optimizer efficiency v2](file:///c:/UCS551_Punjabi_Conversational_AI/results/figures/p6_optimizer_efficiency_v2.png)
*Figure 6. Corrected P6 training-efficiency plot (`v2`) using individual seed measurements and median/IQR summaries.*

---

## 12. Weight Initialization & Hyperparameter Tuning (`P7`)

### 12.1 Weight Initialization Equations
- **Random (small Gaussian):** $W_{ij} \sim \mathcal{N}(0, 0.01^2)$
- **Xavier / Glorot Uniform/Normal:** $\operatorname{Var}(W) = \frac{1}{d_{\text{in}}}$ (or $\frac{2}{d_{\text{in}} + d_{\text{out}}}$)
- **He Normal (Kaiming):** $\operatorname{Var}(W) = \frac{2}{d_{\text{in}}}$

### 12.2 Four-Stage Leakage-Free CV Search
Using **group-CV Macro-F1 on `train.csv` ONLY** (`val.csv` untouched during Stages 1–4), `P7` (`src/optimization/p7_hyperparameter_tuning.py`) evaluated:
- **Stage 1 (Activation × Init):** `Sigmoid`, `Tanh`, `ReLU`, `Leaky ReLU` × `Random`, `Xavier`, `He`. **Key Negative Result:** *Every `Random` initialization and `Sigmoid` configuration collapsed to ~`0.064` Macro-F1* due to vanishing gradients/symmetry; **`Tanh + He`** won CV (**0.8340**).
- **Stage 2 (Optimizer-Specific LR):** `MBGD lr=0.1` led CV (`0.8340`), while `Adam lr=1e-4` provided much smoother generalization on lower learning rates.
- **Stage 3 (Architecture):** Compared compact `[32, 16]` (64,645 params), baseline `[64, 32]` (130,309 params), and larger `[128, 64]` (264,773 params).
- **Stage 4 (Batch Size / Epochs):** `batch_size = 32` at `150` epochs remained the best balance.

| Finalist ID | Architecture | Act / Init | Optimizer | Params | CV Macro-F1 | Val Acc (`n=69`) | Val Macro-F1 (`n=69`) | Val ROC-AUC |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `p7_best_cv` | `[64, 32]` | `tanh / he` | `MBGD (lr=0.1)` | 130,309 | **0.8340 ± 0.0495** | 0.7304 | 0.7264 ± 0.0054 | 0.9388 |
| `p7_compact_tradeoff` | `[32, 16]` | `tanh / he` | `MBGD (lr=0.1)` | **64,645** | 0.8292 ± 0.0544 | 0.7333 | 0.7303 ± 0.0071 | 0.9369 |
| `p7_alt_optimizer` | `[64, 32]` | `tanh / he` | `Adam (lr=1e-4)` | 130,309 | 0.7950 ± 0.0510 | **0.7768** | **0.7699 ± 0.0103** | 0.9372 |
| `p6_ref_adam` | `[64, 32]` | `relu / he` | `Adam (lr=1e-3)` | 130,309 | 0.7981 ± 0.0431 | 0.7391 | 0.7379 ± 0.0000 | **0.9395** |

> **Table 5.** P7 shortlisted finalists evaluated across 5 matched seeds `42–46` (`results/tables/p7_finalists_summary.csv`).

![P7 activation and init heatmap](file:///c:/UCS551_Punjabi_Conversational_AI/results/figures/p7_activation_init_heatmap.png)
*Figure 7. Stage 1 Activation × Initialization CV Macro-F1 heatmap showing complete collapse of `random` init and `sigmoid`.*

---

## 13. Regularization & Generalization (`P8`)

All four regularization mechanisms were implemented from scratch in pure NumPy (`src/optimization/regularization.py`) and verified by numerical gradient checks (**4/4 passed**, max relative error `<= 2.49e-10`):

- **L1 Weight Penalty (biases unregularized):** $\mathcal{L}_{\text{tot}} = \mathcal{L}_{\text{CE}} + \lambda_1 \sum_l \|\mathbf{W}^{(l)}\|_1, \quad \Delta \nabla_{\mathbf{W}^{(l)}} = \lambda_1 \operatorname{sign}(\mathbf{W}^{(l)})$.
- **L2 Weight Penalty (biases unregularized):** $\mathcal{L}_{\text{tot}} = \mathcal{L}_{\text{CE}} + \frac{\lambda_2}{2} \sum_l \|\mathbf{W}^{(l)}\|_F^2, \quad \Delta \nabla_{\mathbf{W}^{(l)}} = \lambda_2 \mathbf{W}^{(l)}$.
- **Inverted Dropout (training only, disabled at eval):** $\mathbf{m}^{(l)} \sim \operatorname{Bernoulli}(1-p), \quad \tilde{\mathbf{A}}^{(l)} = \frac{\mathbf{A}^{(l)} \odot \mathbf{m}^{(l)}}{1-p}$, backpropagating through the identical cached mask.
- **Leakage-Free Early Stopping:** `patience = 15`, restoring best-checkpoint weights using an *internal group-disjoint monitoring split inside each training fold* (`val.csv` never used for stopping decisions).

**Key P8 Findings (`results/tables/p8_shortlist_val_summary.csv`):**
- On `p7_alt_optimizer` (`Adam 1e-4`), **`L2 = 1e-2`** lifted 5-fold CV Macro-F1 by **+3.35 pts** (`0.7950 → 0.8285`) and halved the Frobenius weight norm (`||W||_F: 21.924 → 10.973`), though final validation Macro-F1 moved slightly lower (`0.7699 → 0.7451`).
- On `p7_compact_tradeoff` (`[32, 16]` MBGD), early stopping selected a CV-derived refit budget of **86 epochs** (`860` updates, `0.679 s` median), improving validation Macro-F1 (`0.7303 → 0.7353`) and lowering validation cross-entropy loss (`0.9407 → 0.8064`).
- On low-resource folds, holding out an internal monitoring split noticeably reduced CV sample count (`CV 0.8292 → 0.7396`), demonstrating the small-N cost of internal early-stopping monitors.
- `L1 = 1e-5` increased weight sparsity (`0.0021 → 0.0152`) without changing dense matrix storage size.

![P8 overfitting learning curves](file:///c:/UCS551_Punjabi_Conversational_AI/results/figures/p8_overfitting_learning_curves.png)
*Figure 8. P8 training vs. validation cross-entropy learning curves illustrating overfitting control under L2 and early stopping.*

---

## 14. Cross-Representation Transfer Generalization (`RQ1` & `RQ2`)

The 3×3 source→target transfer protocol fits vectorizers and selectors **exclusively on the source representation** (`105` training utterances in one script) and evaluates on all three target representations. Both validation (`P4`, `P9`) and sealed-test (`P10`) evaluations confirm **RQ1** and **RQ2**:

| Vectorizer | Model | In-Rep Test F1 | Same-Script Cross F1 (Rom ↔ CM) | Cross-Script F1 (Gur ↔ Latin) | Cross-Script 0-Vec Rate |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `char_tfidf` | `ml_naive_bayes` | 0.5831 | 0.2801 | 0.0741 | **97.72%** |
| `char_tfidf` | `ml_linear_svm` | 0.5831 | 0.3247 | 0.0709 | **97.72%** |
| `char_tfidf` | `ml_logistic_regression` | 0.5844 | 0.3402 | 0.0709 | **97.72%** |
| `char_tfidf` | `dnn_adam_unreg` | 0.5651 | 0.2960 | 0.0703 | **97.72%** |
| `char_tfidf` | `dnn_adam_l2` | 0.5817 | 0.2954 | 0.0684 | **97.72%** |
| `char_tfidf` | `dnn_compact_mbgd_es` | **0.5943** | **0.3893** | 0.0697 | **97.72%** |
| `word_tfidf` | `ml_logistic_regression` | 0.4949 | 0.3713 | 0.0615 | **97.72%** |
| `word_tfidf` | `dnn_compact_mbgd_es` | 0.4736 | 0.3687 | 0.0875 | **97.72%** |

> **Table 6.** Sealed-test 3×3 cross-representation transfer summary (`results/tables/p10_test_transfer_summary.csv`). Across every model family, `char_tfidf` substantially outperforms `word_tfidf` in-representation (`+0.09` to `+0.15` F1), validating **H2**, while Gurmukhi ↔ Latin collapses to `~0.06–0.09` F1 with **97.72%** all-zero target vectors, validating **H1**.

---

## 15. Equal-Budget Mixed-Representation Training & Scenario Diversity (`RQ3`)

Holding training budget constant at **105 utterances**, we compare: (a) `single_rep_105u`, (b) `mixed_105_35groups` (parallel triplets, 35 groups × 3 reps), (c) `mixed_105_1per_group` (diverse, 105 distinct groups × 1 rep), and (d) `mixed_315_all` (full training set).

| Model | `single_rep_105u` | `mixed_105_35groups` (Parallel) | `mixed_105_1per_group` (Diverse) | `mixed_315_all` (Full) |
| :--- | ---: | ---: | ---: | ---: |
| `ml_naive_bayes` | 0.3454 | 0.4918 ± 0.0358 | 0.5536 ± 0.0233 | 0.5672 |
| `ml_linear_svm` | 0.3540 | 0.5216 ± 0.0394 | **0.5735 ± 0.0190** | 0.6062 |
| `ml_logistic_regression` | 0.3556 | **0.5245 ± 0.0441** | **0.5735 ± 0.0309** | **0.6179** |
| `dnn_adam_unreg` | 0.3401 | 0.4931 ± 0.0440 | 0.5572 ± 0.0348 | 0.5906 ± 0.0115 |
| `dnn_adam_l2` | 0.3503 | 0.5147 ± 0.0435 | 0.5503 ± 0.0369 | 0.6121 ± 0.0217 |
| `dnn_compact_mbgd_es` | **0.3656** | 0.4969 ± 0.0520 | 0.5577 ± 0.0335 | 0.6173 ± 0.0181 |

> **Table 7.** Sealed-test Macro-F1 across equal-budget training regimes (`results/tables/p10_test_equal_budget_summary.csv`). Human provenance percentages are closely matched (`71.05%–72.95%`). Exact monotonic ordering **`Single-Rep < Parallel (35g) < Diverse (105g) < Full (315u)`** replicates across **6/6 principal models**, strongly confirming **RQ3 / H3**.

![P10 transfer and equal-budget replication](file:///c:/UCS551_Punjabi_Conversational_AI/results/figures/p10_test_transfer_and_equal_budget.png)
*Figure 9. Sealed-test replication of cross-script collapse (RQ1) and equal-budget scenario-diversity gains (RQ3).*

---

## 16. Semantic Prediction Consistency Across Representations (`RQ4`)

Using the **22 aligned, 100%-human test triplets** (`results/tables/p10_semantic_consistency_test.csv`):

| Model | Overall Consistency | All-3 Correct | Consistent Incorrect | Partial (2-of-3) | All Disagree | Agree Gur–Rom | Agree Gur–CM | Agree Rom–CM |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ml_naive_bayes` | 0.6818 | 0.4545 | 0.2273 | 0.2273 | 0.0909 | 0.7727 | 0.6818 | 0.8182 |
| `ml_linear_svm` | 0.7727 | 0.5455 | 0.2273 | 0.1818 | 0.0455 | 0.8182 | 0.8182 | 0.8636 |
| `ml_logistic_regression` | **0.8182** | **0.5909** | 0.2273 | 0.0909 | 0.0909 | 0.8636 | **0.8182** | 0.8636 |
| `dnn_adam_unreg` | 0.7364 | 0.5455 | **0.1909** | 0.2000 | 0.0637 | 0.8273 | 0.7364 | 0.8454 |
| `dnn_adam_l2` | 0.7909 | 0.5637 | 0.2273 | 0.1636 | 0.0455 | 0.8545 | 0.7909 | **0.8909** |
| `dnn_compact_mbgd_es` | 0.7909 | 0.5818 | 0.2091 | 0.1818 | **0.0273** | **0.8727** | 0.8091 | 0.8727 |

> **Table 8.** Semantic triplet consistency on the 22 sealed-test groups (`n = 22` triplets; 5-seed means for DNNs). Notice that roughly **19%–23%** of triplets are *consistently incorrect* across all three scripts—meaning agreement alone must never be conflated with correctness.

![P10 per-representation and semantic consistency](file:///c:/UCS551_Punjabi_Conversational_AI/results/figures/p10_test_per_rep_and_consistency.png)
*Figure 10. Per-representation sealed-test Macro-F1 and stacked triplet semantic consistency outcomes (`n = 22` groups).*

---

## 17. Official Sealed-Test Evaluation (`P10` — UCS551 Task 9)

All **13 frozen models** were evaluated exactly once against `data/splits/test_SEALED.csv` (`2026-12-27T19:34:07.481895+05:30`; SHA-256 unchanged `706554b3…`).

| Model ID | Family | Principal | Val F1 (`n=69`) | Test Acc (`n=66`) | Test Macro-P | Test Macro-R | Test Macro-F1 (± SD) | Weighted F1 | OvR ROC-AUC | Δ (Test−Val F1) |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`ml_random_forest`** | ML | — | 0.6898 | **0.6818** | **0.7646** | **0.6633** | **0.6710** | **0.6731** | 0.8560 | −0.0188 |
| `ml_decision_tree` | ML | — | 0.6686 | 0.6667 | 0.6843 | 0.6533 | 0.6544 | 0.6596 | 0.7845 | **−0.0142** |
| **`ml_logistic_regression`** | ML | ✓ | 0.7168 | 0.6515 | 0.7357 | 0.6267 | **0.6179** | 0.6248 | 0.8971 | −0.0989 |
| **`dnn_compact_mbgd_es`** | DNN | ✓ | 0.7353 | 0.6485 | 0.7509 | 0.6247 | **0.6173 ± 0.0181** | 0.6263 | 0.8963 | −0.1180 |
| `dnn_p6_momentum` | DNN | — | 0.7322 | 0.6485 | 0.7106 | 0.6233 | 0.6135 ± 0.0283 | 0.6227 | 0.8937 | −0.1187 |
| `dnn_adam_l2` | DNN | ✓ | 0.7451 | 0.6424 | 0.6887 | 0.6193 | 0.6121 ± 0.0217 | 0.6198 | 0.8883 | −0.1330 |
| `ml_linear_svm` | ML | ✓ | 0.7296 | 0.6364 | 0.7210 | 0.6133 | 0.6062 | 0.6152 | 0.8837 | −0.1234 |
| `dnn_p6_adam` | DNN | — | 0.7379 | 0.6364 | 0.6716 | 0.6120 | 0.5997 ± 0.0109 | 0.6085 | **0.8983** | −0.1382 |
| `ml_knn` | ML | — | 0.7411 | 0.6212 | 0.6420 | 0.6000 | 0.5984 | 0.6085 | 0.8391 | −0.1427 |
| `dnn_p6_mbgd_stable` | DNN | — | 0.7270 | 0.6364 | 0.7317 | 0.6113 | 0.5981 ± 0.0201 | 0.6072 | 0.8964 | −0.1289 |
| `dnn_adam_unreg` | DNN | ✓ | **0.7699** | 0.6242 | 0.6482 | 0.6007 | 0.5906 ± 0.0115 | 0.6002 | 0.8850 | −0.1793 |
| `dnn_p6_rmsprop` | DNN | — | 0.7239 | 0.6273 | 0.6907 | 0.6020 | 0.5829 ± 0.0151 | 0.5927 | 0.8436 | −0.1410 |
| `ml_naive_bayes` | ML | ✓ | 0.7657 | 0.5909 | 0.6107 | 0.5700 | 0.5672 | 0.5776 | 0.8551 | −0.1985 |

> **Table 9.** Complete validation vs. official sealed-test performance across all 13 frozen models (`results/tables/p10_final_test_metrics.csv`, `p10_val_vs_test_comparison.csv`). Tree models showed the smallest validation-to-test drop (`−0.014` to `−0.019`), whereas `ml_naive_bayes` (`−0.199`) and `dnn_adam_unreg` (`−0.179`) experienced the largest drops.

**Headline Verified Rankings:**
- **Highest overall observed test performer:** `ml_random_forest` (`0.6710`).
- **Highest observed principal candidate:** `ml_logistic_regression` (`0.6179`).
- **Highest observed scratch NumPy DNN:** `dnn_compact_mbgd_es` (`0.6173 ± 0.0181`).

![P10 ML vs DNN comparison](file:///c:/UCS551_Punjabi_Conversational_AI/results/figures/p10_ml_vs_dnn_test_comparison.png)
*Figure 11. Validation vs. sealed-test Macro-F1 across all 13 frozen models (6 traditional ML baselines + 7 pure NumPy DNNs).*

![P10 confusion matrices v2](file:///c:/UCS551_Punjabi_Conversational_AI/results/figures/p10_test_confusion_matrices_v2.png)
*Figure 12. Corrected `v2` sealed-test confusion matrices (seed-42 counts with matched seed-42 Accuracy/Macro-F1 titles; 5-seed means reported separately for DNNs).*

![P10 ROC curves v2](file:///c:/UCS551_Punjabi_Conversational_AI/results/figures/p10_test_roc_curves_v2.png)
*Figure 13. Corrected `v2` macro-average OvR ROC curves (`seed=42` 200-pt trajectories; legend reconciles exact `roc_auc_score` for both `seed=42` and 5-seed mean).*

---

## 18. Statistical Uncertainty, Error Analysis & Computational Efficiency

### 18.1 Paired 22-Group Bootstrap Confidence Intervals
Resampling **scenario groups** (`B = 2,000`, `n = 22` groups) avoids falsely treating aligned triplets as independent. **All five paired deltas cross zero**, meaning no principal candidate is statistically distinguishable from another on this 22-group test set:

| Comparison (`A − B`, seed 42) | Point Δ Macro-F1 | 95% Group-Bootstrap CI | Crosses Zero? |
| :--- | ---: | ---: | :---: |
| `dnn_adam_unreg − ml_naive_bayes` | +0.0159 | [−0.0747, +0.0784] | **Yes** |
| `dnn_adam_unreg − ml_linear_svm` | −0.0231 | [−0.0685, +0.0232] | **Yes** |
| `dnn_adam_l2 − ml_linear_svm` | −0.0248 | [−0.0669, +0.0064] | **Yes** |
| `dnn_compact_mbgd_es − ml_naive_bayes` | +0.0600 | [−0.0574, +0.1624] | **Yes** |
| `dnn_adam_unreg − dnn_compact_mbgd_es` | −0.0441 | [−0.1078, +0.0128] | **Yes** |

> **Table 10.** Paired 22-group bootstrap comparisons on `test_SEALED.csv` (`results/tables/p10_paired_bootstrap_test.json`). Dataset-sampling uncertainty (CI widths `~0.28–0.41`) dwarfs random-seed initialization SD (`0.000–0.028`).

### 18.2 Reconciled Error Analysis Denominators
Across the 6 principal candidates at `seed = 42` (`6 models × 66 utterances = 396 model-utterance slots`, `147` total wrong predictions; `results/tables/p11_p10_reconciliation_audit.json`):
- **28 / 66 utterances (42.42%)** were misclassified by at least one principal candidate (`10` code-mixed, `9` Gurmukhi, `9` Romanized).
- **25 / 66 utterances (37.88%; 89.29% of misclassified utterances)** were **consensus-hard** (`>= 4/6` principal models wrong), pointing to genuine lexical/topical overlap rather than random model noise.
- **By True Intent:** `Fees` (`10`), `Examination` (`9`), `Admission` (`4`), `Placement` (`3`), `Hostel` (`2`).
- **Top Confusion Pairs (summed across all 396 slots):** `Examination → Hostel` (**38 / 396 = 9.60%**; `25.85%` of the 147 errors) and `Fees → Hostel` (**37 / 396 = 9.34%**; `25.17%` of errors).

### 18.3 Computational Efficiency (Unified Timing & Footprint)
From `results/tables/p10_final_test_metrics.csv`:
- **Fastest E2E Train / Smallest Pipeline:** `ml_linear_svm` (`42.18 ms`, `482.78 KB` full pipeline) & `ml_naive_bayes` (`42.96 ms`, `560.92 KB`).
- **Best Principal Trade-Off:** `ml_logistic_regression` (`311.29 ms`, `482.90 KB`, Test F1 `0.6179`, AUC `0.8971`).
- **Best Compact Scratch DNN:** `dnn_compact_mbgd_es` (`781.24 ms`, `909.41 KB`, `64,645` params, `6.57 ms` E2E infer, Test F1 `0.6173 ± 0.0181`).
- **Heaviest ML / DNN:** `ml_random_forest` (`405.09 ms`, `7,298.33 KB`), `dnn_adam_l2` (`7,899.19 ms`, `1,422.41 KB`, `130,309` params).

![P10 bootstrap and efficiency v2](file:///c:/UCS551_Punjabi_Conversational_AI/results/figures/p10_test_bootstrap_and_efficiency_v2.png)
*Figure 14. Corrected `v2` sealed-test sampling uncertainty (`xlim=[0.28, 0.88]`, zero clipped CIs) and unified training-time vs. serialized-pipeline-size trade-off.*

---

## 19. Negative Results, Limitations, Future Work, Conclusion & References

### 19.1 Documented Negative Results
1. **Local LLM Rewrite Trials (`P1-B`):** Both `Qwen3-4B-Instruct Q4_K_M` and `Qwen2.5-7B-Instruct Q4_K_M` produced **0/6 usable Punjabi linguistic rewrites** (English translation, Hindi/Devanagari drift, hallucinations, copying).
2. **`Random` Initialization & `Sigmoid` Collapse (`P7`):** Every `Random` init and `Sigmoid` activation collapsed to `~0.064` Macro-F1 across optimizers.
3. **P5 High Learning-Rate Overshoot (`P5`/`P6`):** `MBGD lr=0.5` experienced `13.6` mean loss spikes and collapsed post-epoch 105 (`val F1 0.1266`); fixed by `lr=0.1`.
4. **Cross-Script Zero-Overlap Collapse (`P4`/`P9`/`P10`):** Gurmukhi ↔ Latin zero-shot transfer collapsed to `~0.06–0.09` F1 with **97.72%** all-zero target vectors.
5. **Internal Early-Stopping Sample Cost (`P8`):** Carving an internal monitoring split inside low-resource CV folds lowered CV F1 by `~7–9` pts compared with full-fold training.
6. **Non-Significant Paired Bootstrap Deltas (`P10`):** All five principal-model paired 95% CIs cross zero on the 22-group test set.

### 19.2 Methodological Limitations
- **Small Corpus Size:** 150 groups (450 utterances; 22 test groups) creates wide sampling CIs (`~0.28–0.41`).
- **Single-Author / Elicited Data:** All human utterances come from one researcher in a university domain; blind re-annotation reflects *intra-annotator* consistency (with `BLV5_30` cooling-off exception).
- **AI-Assisted Training Provenance:** 87 pilot utterances in `train.csv` were ChatGPT Plus drafted/edited (strictly excluded from `val`/`test`).
- **Lexical Boundary Ambiguity:** `Examination`/`Fees`/`Hostel` overlap drove 51% of all seed-42 errors.

### 19.3 Future Work
1. Multi-annotator corpus expansion (`>= 300` groups) with inter-annotator Fleiss'/Cohen's kappa and naturally harvested student queries.
2. Lightweight **script transliteration** (Gurmukhi ↔ Romanized) or shared **Indic subword embeddings** (e.g., MuRIL) to eliminate the 97.72% cross-script zero-vector barrier.
3. Probability calibration, focal/class-cost tuning, and multi-label intent support for queries spanning `Fees` + `Hostel` or `Examination` + `Hostel`.

### 19.4 Conclusion
This work delivers a rigorous, fully reproducible, leakage-free evaluation of lightweight Punjabi intent classifiers across Gurmukhi, Romanized, and code-mixed registers, fulfilling every mandatory UCS551 requirement—including a gradient-verified, pure NumPy DNN with six custom optimizers and four regularization mechanisms. While **`ml_random_forest`** led overall test Macro-F1 (**0.6710**), **`ml_logistic_regression`** (**0.6179**) and our compact scratch NumPy DNN **`dnn_compact_mbgd_es`** (**0.6173 ± 0.0181**, 64,645 params) achieved virtually identical principal performance with high triplet consistency (`0.8182` and `0.7909`). Beyond headline accuracy, the study empirically establishes that cross-script deployment without transliteration fails catastrophically and that **scenario diversity beats parallel duplication** at fixed annotation budgets.

### 19.5 Verified References
1. Cohen, J. (1960). A coefficient of agreement for nominal scales. *Educational and Psychological Measurement*, 20(1), 37–46.
2. Conneau, A., et al. (2020). Unsupervised cross-lingual representation learning at scale (*XLM-RoBERTa*). *Proceedings of ACL 2020*.
3. FitzGerald, J., et al. (2023). MASSIVE: A 1M-example multilingual natural language understanding dataset with 51 typologically-diverse languages. *Proceedings of ACL 2023*.
4. Glorot, X., & Bengio, Y. (2010). Understanding the difficulty of training deep feedforward neural networks. *Proceedings of AISTATS 2010*.
5. Harris, C. R., et al. (2020). Array programming with NumPy. *Nature*, 585, 357–362.
6. He, K., Zhang, X., Ren, S., & Sun, J. (2015). Delving deep into rectifiers: Surpassing human-level performance on ImageNet classification. *Proceedings of ICCV 2015*.
7. Khanuja, S., et al. (2021). MuRIL: Multilingual Representations for Indian Languages. *arXiv:2103.10730*.
8. Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. *Proceedings of ICLR 2015*.
9. Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
10. *PunjabiSafetyBench*: Same Intent, Different Script: Cross-Script Safety Degradation in LLMs Across Punjabi Sociolinguistic Variants. *EMNLP / ACL Anthology* (cited per `docs/literature_verification_addendum.md`).
11. Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014). Dropout: A simple way to prevent neural networks from overfitting. *JMLR*, 15(56), 1929–1958.
