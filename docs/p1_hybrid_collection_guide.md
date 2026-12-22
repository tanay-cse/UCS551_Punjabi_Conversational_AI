# P1 Hybrid Pilot Collection Guide (Gate P1-A → Gate P1-B)

**Status:** Gate P1-A Complete — Awaiting Human-Authored Base Queries  
**Governed By:** [p0_hybrid_dataset_amendment_v1.md](p0_hybrid_dataset_amendment_v1.md) (`82ba14f`) & [dataset_schema_amendment_v2.md](dataset_schema_amendment_v2.md)  

---

## 1. Exact Manual Authoring Workload (70 Utterances Total)
Open [pilot_hybrid_worksheet_v2.csv](file:///c:/UCS551_Punjabi_Conversational_AI/data/templates/pilot_hybrid_worksheet_v2.csv) (UTF-8-BOM for Excel / LibreOffice Calc / VS Code):

- **40 Hybrid Groups (`collection_mode = hybrid`, 8 per intent):**
  - Fill **ONLY `human_base_text`** in the specified `human_base_representation` (`14` Gurmukhi, `13` Romanized, `13` Code-Mixed across the 40 groups).
  - Leave `gurmukhi_text`, `romanized_text`, and `code_mixed_text` **blank** (the 80 alternative rewrites will be generated in **Gate P1-B** after you approve the generation model).
  - **Manual entries:** `40` utterances.
- **10 Fully Human-Authored Reference Groups (`collection_mode = fully_human`, 2 per intent):**
  - Fill **all 3 columns**: `gurmukhi_text`, `romanized_text`, and `code_mixed_text`.
  - Leave `human_base_text` blank.
  - **Manual entries:** `10 × 3 = 30` utterances.
- **Total Manual Utterances Required from You:** **`70`** (down from 150; estimated **~1.2–1.8 hours**).

---

## 2. Step-by-Step Instructions
1. Open [pilot_hybrid_worksheet_v2.csv](file:///c:/UCS551_Punjabi_Conversational_AI/data/templates/pilot_hybrid_worksheet_v2.csv).
2. Read `scenario_description` and `intent` (and follow `author_action_required`).
3. Enter your natural, non-templated Punjabi queries (zero PII; follow `02_intent_taxonomy` and `03_linguistic_representation_criteria`).
4. Save your completed worksheet as **`data/raw/pilot_hybrid_human_base_v1.csv`** (do not overwrite the template in `data/templates/`).
5. Notify the assistant to proceed to **Gate P1-B** (model verification + small Punjabi quality trial + generating the 80 `PENDING` AI rewrites into a review worksheet for your 100% human review).
