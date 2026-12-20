# Project Specification

**Status:** Approved & Frozen (`P0` Baseline `v1.0`) — Incorporates [p0_methodological_amendment.md](p0_methodological_amendment.md) and [literature_verification_addendum.md](literature_verification_addendum.md)  
**Course:** UCS551 — Conversational AI: Accelerated Data Science  
**Submission Deadline:** December 25, 2026  

## 1. Project Identity
- **Title:** Beyond Accuracy: Linguistic Robustness and Generalization of Lightweight Intent Classifiers for Low-Resource Punjabi Conversational AI
- **Application Domain:** University Student Assistance
- **Classification Labels (5 Mutually Exclusive Intents):**
  1. `Admission`
  2. `Fees`
  3. `Examination`
  4. `Hostel`
  5. `Placement`
- **Linguistic Representations (3 Target Forms):**
  1. `gurmukhi` — Gurmukhi Punjabi (`U+0A00–U+0A7F`)
  2. `romanized` — Romanized Punjabi (Latin script, Punjabi lexicon)
  3. `code_mixed` — Punjabi–English code-mixed text (Latin script)
  - *Out of Scope:* Shahmukhi (Perso-Arabic script).

## 2. Researcher & Resource Constraints
- **Team:** Individual researcher (fluent Gurmukhi proficiency).
- **External Contributors:** Availability unconfirmed; therefore, self-authored data grounded in public university scenarios must be explicitly flagged (`is_self_authored = True`) per **G7**.
- **Hardware:** Dedicated GPU available; however, the mandatory scratch DNN must be implemented in **NumPy only** (CPU) per **G10**.
- **Scope Priority (G12):** All mandatory UCS551 assignment requirements (`Tasks 1–9`, Section 5 visualizations, Section 6 deliverables) take strict priority. Primary research novelties are: (1) Cross-representation generalization, (2) Feature robustness, (3) Equal-budget mixed-representation training. Confidence calibration is optional and deferred.

## 3. Master Roadmap (`P0`–`P11`)
| Phase | Name | UCS551 Mapping | Status |
| :--- | :--- | :--- | :--- |
| `P0` | Research protocol and repository initialization | Pre-Task 1 / Governance | **Complete & Frozen (`v1.0`)** |
| `P1` | Data collection and annotation | Task 1 | **Pilot Preparation Authorized** |
| `P2` | EDA and preprocessing | Task 2 | Not Started |
| `P3` | Feature engineering | Task 3 | Not Started |
| `P4` | Traditional machine learning | Task 4 | Not Started |
| `P5` | Scratch DNN implementation | Task 5 | Not Started |
| `P6` | Optimization algorithms | Task 6 | Not Started |
| `P7` | Hyperparameter tuning | Task 7 | Not Started |
| `P8` | Regularization | Task 8 | Not Started |
| `P9` | Research novelty experiments | Primary Novelties 1–3 | Not Started |
| `P10` | Final evaluation | Task 9 | Not Started |
| `P11` | Research report and submission | Section 5 & 6 Deliverables | Not Started |

## 4. Authoritative P0 Baseline (`docs/phase1/` + Approved Addenda)
The nine files from commit `379415e` are preserved unmodified for historical traceability and are governed by [p0_methodological_amendment.md](p0_methodological_amendment.md) and [literature_verification_addendum.md](literature_verification_addendum.md):
- [01_literature_review_and_gap.md](phase1/01_literature_review_and_gap.md)
- [02_intent_taxonomy_and_annotation_guidelines.md](phase1/02_intent_taxonomy_and_annotation_guidelines.md)
- [03_linguistic_representation_criteria.md](phase1/03_linguistic_representation_criteria.md)
- [04_dataset_schema_and_provenance.md](phase1/04_dataset_schema_and_provenance.md)
- [05_scenario_and_pilot_collection_plan.md](phase1/05_scenario_and_pilot_collection_plan.md)
- [06_quality_checks_and_go_nogo_criteria.md](phase1/06_quality_checks_and_go_nogo_criteria.md)
- [07_repo_structure_and_time_budget.md](phase1/07_repo_structure_and_time_budget.md)
