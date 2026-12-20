# Research Protocol

**Status:** Approved & Frozen (`P0` Baseline `v1.0`) — Governed by [p0_methodological_amendment.md](p0_methodological_amendment.md) and [literature_verification_addendum.md](literature_verification_addendum.md).

## 1. Research Questions & Hypotheses
- **RQ1 (3×3 Cross-Representation Transfer):** Defined in [01_literature_review_and_gap.md](phase1/01_literature_review_and_gap.md).
- **RQ2 (Word vs. Character Features):** Defined in [01_literature_review_and_gap.md](phase1/01_literature_review_and_gap.md).
- **RQ3 (Equal-Budget Single vs. Mixed Training):** Defined in [01_literature_review_and_gap.md](phase1/01_literature_review_and_gap.md).
- **Hypotheses (`H1`, `H2`, `H3`):** Formally established in [p0_methodological_amendment.md](p0_methodological_amendment.md) Section 5 (with neutrality clause: no assumption that DNN must outperform traditional ML).

## 2. Taxonomy, Representation, and Dataset Design (Recovered — Awaiting Approval)
- **Taxonomy:** 5 mutually exclusive intents (`Admission`, `Fees`, `Examination`, `Hostel`, `Placement`) governed by the Primary Actionable Need rule in [02_intent_taxonomy_and_annotation_guidelines.md](phase1/02_intent_taxonomy_and_annotation_guidelines.md).
- **Representations:** `gurmukhi`, `romanized`, `code_mixed` defined in [03_linguistic_representation_criteria.md](phase1/03_linguistic_representation_criteria.md).
  - *Approved Amendment:* Protected-acronym whitelist (`B.Tech`, `M.Tech`, `CGPA`, `SGPA`, `GPA`, `NOC`, `DMC`, `Wi-Fi`, `TPO`, `MST`, `EST`, course codes) and deterministic screening rules established in [p0_methodological_amendment.md](p0_methodological_amendment.md) Section 3.
- **Schema & Provenance:** Amended schema (`sample_id`, `group_id`, `scenario_family_id`, controlled `source_type` excluding AI-generated text, `annotation_status`, `review_status`) established in [p0_methodological_amendment.md](p0_methodological_amendment.md) Section 1.
- **Pilot & QA Gate:** 50 base queries (150 utterances), $\ge 24\text{ h}$ cooling-off target, and **intra-annotator consistency** ($\kappa \ge 0.85$ target) established in [p0_methodological_amendment.md](p0_methodological_amendment.md) Section 4.

## 3. Data Leakage Prevention Protocol (G8)
1. **Group-Aware Partitioning:** Stratified group split (70% train / 15% val / 15% test = 210 / 45 / 45 `base_query_id`s) keeping all 3 representations of any `base_query_id` (and any near-duplicate scenario family) in the same partition.
2. **Train-Only Fitting:** All tokenizers, vocabularies, BoW/TF-IDF vectorizers, feature selectors (`Chi2`, `MI`), and dimensionality reducers (`TruncatedSVD`/`PCA`) are fit strictly on `train`.
3. **Cross-Representation Integrity (`P9`):** When training on representation $A$ (`train` subset) and evaluating on representation $B$, evaluation during development uses `val` only; `base_query_id`s never cross between `train` and `val`/`test`.
4. **Test Set Sealing:** `data/splits/test.csv` remains **sealed** until `P10` is explicitly authorized.

## 4. Resolved & Deferred Experimental Parameters (`P3`–`P11`)
- **ML Model Set (`P4` & `P10`):** Approved 6 models (`KNN`, `Decision Tree`, `Random Forest`, `Naive Bayes`, `Logistic Regression`, `Linear SVM`) per `PEND-02`.
- **Deferred to `P3`–`P9`:** Exact ML/DNN hyperparameter grids, L1/L2 $\lambda$, dropout $p$, and optimizer learning-rate/batch-size schedules will be finalized in their respective phases after observing actual `train` feature dimensions.
- **Literature Claims (`P11`):** Verified/excluded per [literature_verification_addendum.md](literature_verification_addendum.md) (`PEND-05`).
