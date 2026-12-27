# P0 Provenance Reconciliation Amendment (v1.0 — Proposed, Pending Approval)

**Status:** **PROPOSED — AWAITING USER APPROVAL** (`2026-12-24`)  
**Scope:** Reconciles the empirical field-level provenance reconstruction of `data/raw/pilot_human_completed_v3.csv` (`results/p1c/p1c_field_level_provenance_audit.csv`). Earlier frozen `P0` documents (`docs/phase1/*`, `docs/p0_methodological_amendment.md`, `docs/p0_hybrid_dataset_amendment_v1.md`, `docs/p0_human_authored_fallback_amendment_v1.md`, `docs/dataset_schema_amendment_v2.md`) remain **unmodified**.

---

## 1. Exact Verified Provenance Findings (`150` Pilot Utterances)
Cross-matching `data/raw/pilot_human_completed_v3.csv` verbatim against `data/raw/pilot_hybrid_human_base_v1.csv`, all 4 trial CSVs in `results/trials/`, and all 3 external provenance files in `data/provenance/` accounts for **150/150 utterances with zero unexplained rows**:

| Provenance Category | Count | Details | Current Training Eligibility |
| :--- | :---: | :--- | :--- |
| `independently_human_authored` | **67** | Exact byte match to original 70 human-authored utterances (`pilot_hybrid_human_base_v1.csv`) | Eligible (**10 complete 3-rep human groups**: `G009, G010, G019, G020, G029, G030, G039, G040, G049, G050`) |
| `human_authored_with_ai_editing` | **3** | Original human rows (`G005:romanized`, `G007:gurmukhi`, `G008:romanized`) replaced verbatim by `AI_REVISED_USER_SUPPLIED_TEXT` from `pilot_linguistic_revision_v4_AI_DRAFT_NOT_APPROVED.csv` | **QUARANTINED** (`NOT_APPROVED_FOR_TRAINING`) pending approval & ToS check |
| `ai_generated_draft` (`v3` unchanged) | **54** | Exact byte match to `AI_GENERATED_CHATGPT_DRAFT` in `pilot_human_completion_v3_AI_DRAFT_NOT_APPROVED.csv` | **QUARANTINED** (`NOT_APPROVED_FOR_TRAINING`) pending approval & ToS check |
| `ai_generated_draft` (`v4` revised) | **24** | Exact byte match to `AI_REVISED_PREVIOUS_AI_DRAFT` in `pilot_linguistic_revision_v4_AI_DRAFT_NOT_APPROVED.csv` | **QUARANTINED** (`NOT_APPROVED_FOR_TRAINING`) pending approval & ToS check |
| `unresolved_provenance` | **2** | `G001:romanized` (cos `0.605` to `CAND_T01`), `G001:code_mixed` (cos `0.900` to `CAND_T02`); labeled `USER_SUPPLIED_TEXT_PROVENANCE_NOT_INDEPENDENTLY_VERIFIED` in `v3` | **QUARANTINED** (`NOT_APPROVED_FOR_TRAINING`) pending explicit human confirmation |
| **Total** | **150** | **`67 + 3 + 54 + 24 + 2 = 150`** | **Zero currently approved for training** |

---

## 2. Eligibility & Provider Terms Evaluation
The **78 `ai_generated_draft` + 3 `human_authored_with_ai_editing`** utterances carry explicit external labels naming **ChatGPT (OpenAI)**. Under OpenAI's Terms of Use / Usage Policies:
- Users may not use Output to *"develop models that compete with OpenAI."*
- OpenAI's published Usage Policies permit academic research and non-competing classification/analytics models (historically carved out explicitly for classifiers).
- **However**, because the exact ChatGPT account tier (Consumer Free/Plus vs. Business/API) is **not verifiable from repository records**, these **81 AI-assisted/AI-edited utterances** remain **quarantined (`NOT_APPROVED_FOR_TRAINING`)** until the researcher explicitly confirms account eligibility and approves **Option A** or **Option B** below.

---

## 3. Proposed Policy If AI-Assisted Training Utterances Are Approved
1. Retain accurate per-utterance provenance (`is_self_authored = False`, `ai_assisted = True`, `generation_model = "chatgpt_external_unspecified_version"` for the 78+3 ChatGPT rows; never relabel as independently human-authored).
2. Require **actual human linguistic validation** across all 7 criteria for every AI-assisted utterance before training eligibility.
3. Restrict **all AI-assisted groups strictly to `train`**.
4. Keep **100% of `val` and `test` groups independently human-authored**.
5. Prevent `group_id` and `scenario_family_id` overlap across splits; keep all 3 representations of each `group_id` together.
6. Disclose AI stylistic regularity bias and single-author bias in `P11`. Never claim the corpus is 100% independently human-authored.

## 4. Statistical Sufficiency of Human-Only Validation & Test Sets
- **Currently available complete 3-rep independently human-authored groups:** **`10`** (`30` utterances = `2` per intent).
- **Required for the approved 200-group (`600`-utterance) `70/15/15` target:**
  - `val`: **`30` human-only groups** (`90` utterances, `6` per intent)
  - `test`: **`30` human-only groups** (`90` utterances, `6` per intent)
  - **Total human-only evaluation groups needed:** **`60` groups (`180` utterances)**
- **Exact Deficit:** **`50` additional independently human-authored groups (`150` utterances)** must be authored for `val`+`test` (10 existing `G009, G010, G019, G020, G029, G030, G039, G040, G049, G050` can supply 10 of those 60, leaving **50 new groups** — OR all 10 stay in `train` and **60 new groups** = `180` utterances are authored for `val`+`test`).
- **Contingency (150 groups / 450 utterances):** Needs `23` `val` + `23` `test` = `46` human-only groups (deficit **`36` new groups / `108` utterances** if the 10 pilot groups move to `val`/`test`).

## 5. Preserved Research Core (Unchanged)
Research title, University Student Assistance domain, 5 intent classes, `RQ1`–`RQ3`, `H1`–`H3`, mandatory UCS551 Tasks 1–9, group-aware evaluation, sealed test-set policy (`P10` only), and validation-only model selection remain **completely unchanged**.
