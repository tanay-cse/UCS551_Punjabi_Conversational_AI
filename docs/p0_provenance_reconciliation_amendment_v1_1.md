# P0 Provenance Reconciliation Amendment (v1.1 — Conditionally Approved)

**Status:** **CONDITIONALLY APPROVED** (`2026-12-24`) — Subject to human linguistic review completion; **classifier training remains blocked** until review approval & explicit `P2` authorization.  
**Preserves Unmodified:** [p0_provenance_reconciliation_amendment_v1.md](p0_provenance_reconciliation_amendment_v1.md) (`v1.0`) and all earlier frozen `P0` documents.  
**Coursework Permission:** **Confirmed** by researcher.  

---

## 1. Explicit Definitions of Option A and Option B (Added in `v1.1`)
- **Option A — Strict 100% Independently Human-Authored Corpus:** Exclude or independently re-author all `83` AI-generated/AI-edited utterances (`80` AI-generated + `3` human-authored, AI-edited) so the entire pilot and full dataset contain **only** independently human-authored utterances. Eliminates AI stylistic bias and provider-terms risk completely, at the cost of re-authoring `83` pilot utterances (~1.5–2 hours).
- **Option B — Controlled Hybrid Dataset Methodology (*SELECTED*):** Retain eligible, human-validated AI-assisted utterances strictly within the **training** split while enforcing **100% independently human-authored** validation and sealed independent test splits, strict `group_id` and `scenario_family_id` isolation, immutable per-utterance provenance, and explicit bias disclosures — **conditional on verified provider usage terms and confirmed coursework permission**.

---

## 2. Official OpenAI Terms & Usage Policies Verification (Personal ChatGPT Plus)
- **Service / Tier / Purpose:** OpenAI ChatGPT (Personal ChatGPT Plus), in-session linguistic drafting and editing, non-commercial narrow-domain academic research (`UCS551`).
- **Official Documents Checked:**
  1. **OpenAI Terms of Use (Individuals)** — `https://openai.com/policies/terms-of-use` (**Effective: January 1, 2026**): Prohibits using Output *"to develop models that compete with OpenAI"* (Restrictions §2(iii)).
  2. **OpenAI Usage Policies** — `https://openai.com/policies/usage-policies` (**Updated / Effective: November 20, 2026**): Clarifies prohibition on using OpenAI models or outputs to generate, prepare, select, or supply training material/signals for *"models that are intended as alternatives to or substitutes for OpenAI models and services"*; also prohibits automated evaluation/classification of **individuals** (social scoring, profiling, sensitive-attribute inference) and high-stakes decisions without human review.
- **Eligibility Reasoning (Not a Formal Legal Opinion):**
  - *Non-competing scope:* The target models (6 classical ML baselines + 1 scratch NumPy MLP for closed-set 5-class university FAQ intent classification) are **not** general-purpose generative AI models and are **not** alternatives to or substitutes for OpenAI models or services.
  - *No profiling of individuals:* Inputs are anonymous university FAQ queries (`Admission`, `Fees`, `Examination`, `Hostel`, `Placement`), not personal traits or behavioral data.
  - *Coursework permission:* Confirmed by the researcher.
  - **Assessment:** **Conditionally eligible for non-commercial academic training use** (subject to full provenance disclosure and final human linguistic review; if any future institutional review disagrees, affected rows remain cleanly isolatable by `ai_assisted=True` for immediate quarantine).

---

## 3. Finalized Pilot Provenance Distribution (`150/150` Resolved — `0` Unresolved)
With user confirmation that **`G001:romanized` = AI-generated** and **`G001:code_mixed` = AI-generated**:

| Provenance Category | Exact Count | Breakdown | Eligible Split (Once Human-Reviewed) |
| :--- | :---: | :--- | :--- |
| `independently_human_authored` | **67** | Verified exact match to `pilot_hybrid_human_base_v1.csv` (`10` complete 3-rep groups: `G009, G010, G019, G020, G029, G030, G039, G040, G049, G050`) | `train`, `val`, or `test` |
| `human_authored_with_ai_editing` | **3** | Original human rows replaced by `v4` ChatGPT AI revision (`G005:rom`, `G007:gur`, `G008:rom`) | **`train` only** |
| `ai_generated_draft` — ChatGPT (`v3`/`v4`) | **78** | `54` unchanged `v3` `AI_GENERATED_CHATGPT_DRAFT` + `24` `v4` `AI_REVISED_PREVIOUS_AI_DRAFT` | **`train` only** |
| `ai_generated_draft` — `G001` confirmed AI-generated | **2** | `G001:romanized` (cos `0.605` to `CAND_T01`), `G001:code_mixed` (cos `0.900` to `CAND_T02`) | **`train` only** |
| *(Plus AI-proposed revisions accepted in `v4` review derivative)* | *(+3)* | `G002:romanized`, `G013:romanized`, `G021:romanized` accepted in derivative `pilot_review_candidate_v4.csv` (see report for filename discrepancy note) | **`train` only** |
| **Total (in `pilot_human_completed_v3.csv`)** | **150** | **`67` human + `3` human-AI-edited + `80` AI-generated (`78` ChatGPT + `2` `G001`) = `150`** | **`0` approved for training yet** |

---

## 4. Approved Partitioning & Evaluation Arrangement
- **70% Training** (AI-assisted groups restricted strictly to `train`, conditional on review approval)
- **15% Independently Human-Authored Validation** (`100%` human; `0` AI-assisted utterances)
- **15% Independently Human-Authored Independent Test** (`100%` human; **sealed** until `P10`)
- Strict **`group_id`** and **`scenario_family_id`** isolation across splits; all 3 representations of a group stay together.
- **Deficit reminder for 200-group target:** `60` human-only 3-rep groups needed (`30` `val` + `30` `test`); **`10`** currently exist in the pilot → **`50` new independently human-authored groups (`150` utt.)** required during `P1-D` (or `60` if all 10 pilot groups remain in `train`).

---

## 5. Historical Template Discrepancy Reconciliation
- `data/templates/pilot_human_completion_v3.csv` was originally registered at manifest hash `df78ab0ce78d841e16017a1f775b80abfb1560b20a1cabe8de935d4e07e9b247` (blank state). It was edited in place on `2026-12-24 02:38` (current hash `e4b6b959d9e51b3dd724c305797ef1369c02c38cc22d73cef871e88be3562d7d`, identical to `data/raw/pilot_human_completed_v3.csv`).
- Historical checksum `df78ab0c...` is **preserved in the manifest's historical note** and never erased; clean regenerated blank state lives at `data/templates/pilot_human_completion_v3_blank.csv`.
