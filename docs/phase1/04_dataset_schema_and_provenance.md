# Phase 1.4: Dataset Schema and Provenance Protocol

## 1. Canonical Dataset Schema
Stored as UTF-8 CSV (`data/raw/punjabi_intent_raw.csv` and `data/processed/punjabi_intent_processed.csv`). Every row represents **one utterance** tied to a `base_query_id`.

| Column | Type | Required | Allowed Values / Format | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| `utterance_id` | string | Yes | `U0001`–`U0900` (unique) | Unique row identifier |
| `base_query_id` | string | Yes | `BQ001`–`BQ300` | Group-aware split key (keeps all 3 representations together) |
| `intent` | string | Yes | `Admission`, `Fees`, `Examination`, `Hostel`, `Placement` | Target classification label |
| `representation` | string | Yes | `gurmukhi`, `romanized`, `code_mixed` | Linguistic representation |
| `text` | string | Yes | Non-empty UTF-8 string | Raw utterance text |
| `source_type` | string | Yes | `public_faq_scenario`, `elicited_self_authored` | Origin classification |
| `source_reference` | string | Yes | Public URL / notice category / `self_authored_scenario` | Traceable provenance |
| `scenario_topic` | string | Yes | e.g., `counseling_deadline`, `mess_fee_refund` | Sub-topic diversity tracking |
| `speech_act` | string | Yes | `wh_question`, `yes_no`, `procedural`, `problem_report` | Syntactic diversity tracking |
| `author_id` | string | Yes | `researcher_01` (or anonymized contributor ID) | Author provenance |
| `annotation_method` | string | Yes | `guideline_authored`, `blind_reaudit` | Annotation provenance |
| `annotator_id` | string | Yes | `researcher_01` | Annotator provenance |
| `is_self_authored` | bool | Yes | `True` / `False` | Honest disclosure flag |
| `quality_status` | string | Yes | `pilot_pending`, `verified`, `flagged` | QA gate tracking |
| `created_at` | string | Yes | ISO-8601 date (`YYYY-MM-DD`) | Audit timestamp |

## 2. Provenance & Ethical Disclosure Protocol
1. **Honest Self-Authored Disclosure:** Because external contributors are unconfirmed and public Punjabi university intent datasets do not exist in 3-script parallel form, all self-authored utterances grounded in public university scenarios must be explicitly flagged `is_self_authored = True` and `source_type = elicited_self_authored` (or `public_faq_scenario` when directly inspired by a public FAQ item, with `source_reference` recording the public domain/page).
2. **No Fabrication:** Never synthesize fake contributor IDs, fake crowdworker demographics, or fabricated timestamps.
3. **Zero PII:** Strip or avoid any personal names, roll numbers, phone numbers, email addresses, or private student records.
4. **Leakage Prevention:**
   - Partitioning is performed **strictly by `base_query_id`** using stratified group splitting (`StratifiedGroupKFold` / grouped stratified 70/15/15 split).
   - All 3 representations of any `base_query_id` **must** reside in the exact same partition (`train`, `val`, or `test`).
   - Vectorizers, feature selectors, and dimensionality reducers are fit **only on `train`**.
