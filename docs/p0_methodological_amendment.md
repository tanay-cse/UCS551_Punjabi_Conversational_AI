# P0 Methodological Amendment (v1.0)

**Status:** Approved & Frozen (`P0`)  
**Effective Date:** 2026-12-21  
**Supersedes:** Conflicting legacy provisions in `docs/phase1/*` (which are preserved unmodified for historical traceability).  

---

## 1. Amended Dataset Schema (Supersedes `docs/phase1/04_dataset_schema_and_provenance.md` Section 1)
Every row represents one utterance in UTF-8 CSV (`data/raw/` and `data/processed/`):

| Column | Type | Required | Allowed Values / Format | Notes / Legacy Mapping |
| :--- | :--- | :--- | :--- | :--- |
| `sample_id` | string | Yes | `S0001`–`S0900` (unique) | Replaces `utterance_id` |
| `group_id` | string | Yes | `G001`–`G300` | Replaces `base_query_id`; links all 3 representations of one base query |
| `scenario_family_id` | string | Yes | `FAM_<INTENT>_<NN>` | **New:** Links closely related query scenarios to prevent leakage |
| `text` | string | Yes | Non-empty UTF-8 string | Raw utterance text (never overwritten by screening normalization) |
| `intent` | string | Yes | `Admission`, `Fees`, `Examination`, `Hostel`, `Placement` | Target class |
| `linguistic_representation` | string | Yes | `gurmukhi`, `romanized`, `code_mixed` | Replaces `representation` |
| `author_id` | string | Yes | `researcher_01` (or anonymized contributor ID) | Author provenance |
| `source_type` | string | Yes | Controlled enum (see below) | Expanded controlled vocabulary |
| `source_reference` | string | Yes | Public URL / notice ref / `self_authored_scenario` | Traceable provenance |
| `is_self_authored` | bool | Yes | `True` / `False` | Honest disclosure flag |
| `annotation_status` | string | Yes | `draft`, `pilot_authored`, `reannotated`, `verified` | Replaces `quality_status` (part 1) |
| `review_status` | string | Yes | `pending`, `passed_auto_qa`, `flagged_for_review`, `approved` | Replaces `quality_status` (part 2) |
| `scenario_topic` | string | Yes | Non-empty string | Preserved from legacy schema |
| `speech_act` | string | Yes | `wh_question`, `yes_no`, `procedural`, `problem_report` | Preserved from legacy schema |
| `annotation_method` | string | Yes | `guideline_authored`, `blind_reaudit` | Preserved from legacy schema |
| `annotator_id` | string | Yes | `researcher_01` | Preserved from legacy schema |
| `created_at` | string | Yes | ISO-8601 (`YYYY-MM-DD`) | Preserved from legacy schema |

### Controlled `source_type` Categories
1. `human_self_authored_elicited` — Human self-authored elicited data (authorized for primary dataset).
2. `human_contributor_authored` — Human contributor-authored data (if external contributors participate).
3. `publicly_sourced` — Publicly sourced text, where collection is permitted.
4. `ai_generated_or_assisted` — **NOT authorized** for inclusion in the primary human-authored dataset under current scope.
5. `artificial_robustness_perturbation` — Reserved exclusively for `P9` robustness stress-testing, never mixed into primary train/val/test splits.

---

## 2. Traditional ML Model Selection (`PEND-02`)
`P4` and `P10` will evaluate **six** traditional ML baselines:
1. **K-Nearest Neighbors** (Task 4 mandatory)
2. **Decision Tree** (Task 4 mandatory)
3. **Random Forest** (Task 4 mandatory)
4. **Naive Bayes** (Task 4 mandatory)
5. **Logistic Regression** (Task 9 reporting baseline)
6. **Linear Support Vector Machine (`LinearSVC`)** (Task 9 reporting baseline; preferred over nonlinear kernels unless later validation evidence justifies otherwise).

All models use a bounded cross-validation hyperparameter search on `train`. If ROC-AUC is computed for `LinearSVC`, `CalibratedClassifierCV` (or `decision_function` OvR scoring) will be documented and applied consistently.

---

## 3. Linguistic Representation QA (`PEND-03`)
- **Protected Acronym Whitelist:** `B.Tech`, `M.Tech`, `CGPA`, `SGPA`, `GPA`, `NOC`, `DMC`, `Wi-Fi`, `TPO`, `MST`, `EST`, standard course codes (e.g., `UCS551`), and institutional abbreviations. Case and punctuation variations (e.g., `btech`, `b.tech`, `wi fi`) are normalized **only inside the screening copy**, never altering raw `text`.
- **Non-Trigger Rule:** Protected acronyms do **not** automatically classify an utterance as `code_mixed`.
- **Loanwords vs. Function Words:**
  - `romanized`: Uses Punjabi grammar/function words (*da, di, de, vich, layi, kiven, kithon, ki, hai, aa, tusi, sanu, milda, bharna*) and Punjabi content vocabulary (*daakhla, pariksha, kamra, naukri, rupaye, tareekh*). Common academic loanwords where no everyday Punjabi equivalent is used in student speech are flagged for human review rather than silently relabeled.
  - `code_mixed`: Contains $\ge 1$ non-whitelisted English academic/domain content word/phrase (e.g., *admission, deadline, reappear, allotment, placement, cutoff, fee receipt*) **and** $\ge 2$ Punjabi grammatical/lexical tokens.
- **Screening Principle:** Automated QA scripts act strictly as **screening mechanisms** (`flagged_for_review`), never as infallible annotators or silent relabelers.

---

## 4. Intra-Annotator Consistency Protocol (`PEND-04`)
1. Select a reproducible, stratified subset of the pilot ($\ge 20\%$, i.e., 30 utterances across all 5 intents and 3 representations).
2. Hide `intent` and `linguistic_representation` labels.
3. Observe a **$\ge 24$-hour cooling-off period** (if operationally impossible due to the Dec 25 deadline, request explicit approval for a shorter interval and record the exact interval).
4. Independently re-annotate both `intent` and `linguistic_representation`.
5. Compute observed percentage agreement and Cohen's $\kappa$ (quality target: $\kappa \ge 0.85$; not a guaranteed outcome).
6. Report explicitly as **intra-annotator consistency** (never inter-annotator agreement), including sample counts and small-sample $\kappa$ limitations if applicable.

---

## 5. Formal Falsifiable Hypotheses & Experimental Governance
- **H1 (Cross-Representation Degradation):** Lightweight classifiers (traditional ML and scratch NumPy DNN) trained on a single linguistic representation will exhibit a measurable drop in Macro-F1 ($\ge 10$ percentage points) when evaluated on unseen representations in the 3×3 transfer matrix compared to in-representation validation performance.
- **H2 (Character N-Gram Robustness):** Character n-gram TF-IDF features will achieve higher cross-representation Macro-F1 and lower OOV / all-zero feature-vector rates than word-level BoW/TF-IDF on `romanized` and `code_mixed` splits.
- **H3 (Equal-Budget Mixed Training):** Under an identical `group_id` training budget and balanced class distribution, mixed-representation training will outperform single-representation training on cross-representation Macro-F1 without degrading average validation Macro-F1 by more than 2 percentage points.
- **Neutrality Clause:** The protocol does **not** assume the scratch NumPy DNN must outperform traditional ML baselines; all comparisons are empirical.
- **Partitioning & Test-Set Sealing (`G8`):** Stratified group splitting (`70% train / 15% val / 15% test`) is performed strictly on `group_id` and `scenario_family_id` so all representations of a query and near-duplicate scenario families remain in the same split. `data/splits/test.csv` remains **sealed** until `P10`. All tuning, early stopping, and model selection use `val` only.
- **Mechanistic Diagnostics:** Define **Vocabulary OOV Rate** (proportion of evaluation tokens absent from `train`-fit vocabulary) and **All-Zero Feature-Vector Rate** (proportion of evaluation samples whose transformed feature vector has $L_2$ norm $= 0$).
- **Deferred Parameters:** Exact ML/DNN hyperparameter grids, L1/L2 $\lambda$, dropout $p$, and optimizer learning-rate/batch-size schedules will be finalized in `P3`–`P9` after observing actual `train` feature dimensions.
