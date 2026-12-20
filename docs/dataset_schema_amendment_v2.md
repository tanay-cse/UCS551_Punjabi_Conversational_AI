# Dataset Schema Amendment & Provenance Protocol (v2.0)

**Status:** Approved & Frozen (`P0` Schema Extension `v2.0`)  
**Date:** 2026-12-21  
**Extends:** Approved 17-column schema `v1.0` ([p0_methodological_amendment.md](p0_methodological_amendment.md) §1, preserved unmodified)  

---

## 1. Version 2.0 Schema (27 Columns = 17 Preserved `v1.0` + 10 Non-Redundant Provenance Columns)
Existing `group_id` and `scenario_family_id` already provide group and scenario-family linkage, so a redundant `parent_group_id` column is intentionally omitted.

### A. Preserved `v1.0` Columns (1–17, Unchanged Names)
`sample_id`, `group_id`, `scenario_family_id`, `text`, `intent`, `linguistic_representation`, `author_id`, `source_type`, `source_reference`, `is_self_authored`, `annotation_status`, `review_status`, `scenario_topic`, `speech_act`, `annotation_method`, `annotator_id`, `created_at`.

### B. Added `v2.0` Provenance & Review Columns (18–27)
| # | Column | Type | Required | Allowed Values / Format | Purpose |
| :-: | :--- | :--- | :---: | :--- | :--- |
| 18 | `generation_method` | string | Yes | `human_independent`, `ai_rewrite_unedited`, `ai_rewrite_human_edited`, `public_direct_source`, `perturbation_script` | Exact creation mechanism |
| 19 | `ai_assisted` | bool | Yes | `True` / `False` | Permanent AI provenance flag |
| 20 | `original_base_sample_id` | string | Conditional | `sample_id` of originating human base query (blank for base queries / non-derived rows) | Direct parent utterance link within `group_id` |
| 21 | `generation_model` | string | Conditional | Exact model ID (e.g., `qwen2.5-7b-instruct`); `none` for human rows | Tracks generator model |
| 22 | `generation_run_id` | string | Conditional | Unique run ID (e.g., `GEN_P1_20261221_01`); `none` for human rows | Reproducible batch tracking |
| 23 | `generation_prompt_version` | string | Conditional | Versioned prompt ID (e.g., `prompt_rewrite_v1.0`); `none` for human rows | Exact prompt traceability |
| 24 | `human_review_status` | string | Yes | `not_applicable`, `pending_review`, `approved_as_is`, `approved_with_edits`, `rejected` | Mandatory review gate for AI rewrites |
| 25 | `human_reviewer_id` | string | Conditional | `researcher_01` (or `none` if unreviewed) | Reviewer accountability |
| 26 | `review_timestamp` | string | Conditional | ISO-8601 UTC timestamp (`YYYY-MM-DDTHH:MM:SSZ`) or blank | Audit timestamp of review |
| 27 | `review_notes` | string | No | Free-text audit notes (e.g., edits made, ambiguity notes) | Preserves edit history without erasing AI origin |

---

## 2. Controlled Provenance Categories & Invariants
| Category | `source_type` | `generation_method` | `is_self_authored` | `ai_assisted` | Allowed Partitions |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **A. Independently human-authored elicited** | `human_self_authored_elicited` | `human_independent` | `True` | `False` | `train`, `val`, `test` |
| **B. AI-assisted linguistic rewrite (unedited)** | `ai_generated_or_assisted` | `ai_rewrite_unedited` | `False` | `True` | `train` **only** |
| **C. AI-assisted rewrite edited by human** | `ai_generated_or_assisted` | `ai_rewrite_human_edited` | `False` | `True` | `train` **only** |
| **D. Directly sourced public text (if separately authorized)** | `publicly_sourced` | `public_direct_source` | `False` | `False` | Per separate authorization |
| **E. Artificial robustness perturbations** | `artificial_robustness_perturbation` | `perturbation_script` | `False` | `False` | `P9` stress-test **only** |

*Critical Invariant:* For Categories **B** and **C**, `is_self_authored` MUST be `False` and `ai_assisted` MUST be `True`. Human editing changes `generation_method` to `ai_rewrite_human_edited` and `human_review_status` to `approved_with_edits`, but **never** clears `generation_model`, `generation_run_id`, `generation_prompt_version`, or `ai_assisted`.

---

## 3. Backward Compatibility & Migration (`v1.0` → `v2.0`)
- All existing `v1.0` 17-column templates (`data/raw/pilot_collection_template.csv`) and `src/data_collection/schema.py` remain preserved untouched.
- Any valid `v1.0` human-authored CSV migrates losslessly to `v2.0` by appending columns 18–27 with defaults:
  - `generation_method = "human_independent"`
  - `ai_assisted = "False"`
  - `original_base_sample_id = ""`
  - `generation_model = "none"`, `generation_run_id = "none"`, `generation_prompt_version = "none"`
  - `human_review_status = "not_applicable"`, `human_reviewer_id = "researcher_01"`, `review_timestamp = ""`, `review_notes = ""`
- Versioned `P1` hybrid tools (to be created **only after** this amendment is approved) will target `schema_v2.py` without overwriting `schema.py` or `pilot_collection_worksheet_v1.csv`.
