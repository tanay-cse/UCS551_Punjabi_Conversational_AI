# P0 Methodological Amendment — 100% Human-Authored Fallback (v1.0)

**Status:** Approved (`2026-12-23`)  
**Submission Deadline:** December 31, 2026 ([p0_deadline_schedule_amendment_v1.md](p0_deadline_schedule_amendment_v1.md))  
**Scope:** Explicitly supersedes **only** the hybrid AI-rewrite generation provisions of [p0_hybrid_dataset_amendment_v1.md](p0_hybrid_dataset_amendment_v1.md). All earlier `P0` documents (`docs/phase1/*`, `docs/p0_methodological_amendment.md`, `docs/p0_hybrid_dataset_amendment_v1.md`, `docs/dataset_schema_amendment_v2.md`), commits (`379415e`, `ba6b3dd`, `82ba14f`, `05a8152`, `c44977d`), and trial artifacts are preserved unmodified for historical traceability.

---

## 1. Reason for Returning to 100% Human-Authored Data Construction
Following Terms-of-Service verification of consumer cloud/assistant accounts (`BLK-P1B-TOS`), bounded local feasibility trials were executed using two **Apache 2.0** open-weight models via Ollama on the local `NVIDIA GeForce RTX 3050 6GB Laptop GPU` (`G001`–`G003`, 6 candidates per configuration):
- **Configuration A:** `qwen3:4b-instruct-2507-q4_K_M` + `prompt_rewrite_v1.0` → **0/6 usable**
- **Configuration B:** `qwen3:4b-instruct-2507-q4_K_M` + `prompt_rewrite_v2.0` (few-shot `G010`, `G019`, `G039`) → **0/6 usable**
- **Configuration C:** `qwen2.5:7b-instruct-q4_K_M` + `prompt_rewrite_v2.0` (few-shot `G010`, `G019`, `G039`) → **0/6 usable**

*Scope Note:* This comparison is documented strictly as a **bounded feasibility assessment** (3 base queries, 18 total local outputs), **not** a comprehensive Punjabi LLM benchmark. No third model will be downloaded or tested. Both downloaded models and all 8 trial files in `results/trials/` are preserved unmodified; **zero** AI-generated or AI-assisted trial candidates are authorized for inclusion in the classifier dataset.

## 2. Observed Generation Failure Summary
1. **Pure English translation** for `romanized` targets (`CAND_Q3T01`, `CAND_Q3T06` in Config A).
2. **Hindi linguistic drift** persisting even with few-shot prohibitions (`liye`, `aur`, `hain`, `kitne`, `chahiye`, `ke baad` across Configs A, B, C).
3. **Devanagari script contamination** inside Gurmukhi (`ड` in `CAND_Q3T03`).
4. **Hallucinated factual details / incoherent Gurmukhi** (`Punjab` in `CAND_Q3T02`; `ਪ੍ਰਤਿਭਾ ਪੰਥਿਵਾਂ` in `CAND_Q25V2_03`; `ਕ੍ਰਮਣ ਅ pplication ... ਅਠੇਤਰ` in `CAND_Q25V2_05`).
5. **Exact / near-exact source-query copying** (`CAND_Q3T04`, `CAND_Q3V2_04`, `CAND_Q3V2_06`, `CAND_Q25V2_04`).
6. **Poor grammar / mangled transliteration** (`gharo-gharoo`, `apli`, `logunday`, `ਵਾਂਟੇ ਕੱਫਿ`, `ਅਖਿਰ`, `meri eh score`).
7. **Automated QA v1 false positives** (`PASS` on pure English and Devanagari-contaminated outputs — subsequently addressed in `representation_qa_v2.py`).

## 3. Superseded vs. Retained Provisions
- **Superseded Only:** Hybrid `1 human + 2 AI-assisted rewrites` training construction in `docs/p0_hybrid_dataset_amendment_v1.md` §2–§4, and the **optional human-only vs. hybrid-training ablation** (explicitly **removed** from planned research extensions).
- **Retained Unchanged:**
  - Project title, University Student Assistance domain, 5 intent classes (`Admission`, `Fees`, `Examination`, `Hostel`, `Placement`), 3 linguistic representations (`gurmukhi`, `romanized`, `code_mixed`).
  - Research questions (`RQ1`–`RQ3`), falsifiable hypotheses (`H1`–`H3`), neutrality clause, 6 traditional ML baselines, NumPy-only scratch DNN, and all mandatory UCS551 Tasks 1–9.
  - Group-aware (`group_id`) and scenario-family-aware (`scenario_family_id`) `70/15/15` partitioning, sealed independent test set (`P10` only), and 24-hour intra-annotator cooling-off target.
  - Approved **27-column provenance schema `v2.0`** ([dataset_schema_amendment_v2.md](dataset_schema_amendment_v2.md)); all dataset utterances use `source_type = human_self_authored_elicited`, `generation_method = human_independent`, `ai_assisted = False`, `is_self_authored = True`.

## 4. Honest AI-Assistance & Validity Disclosures
1. **Scenario Design & Tooling:** Scenario topic prompts (`scenario_description`), governance templates, validation scripts, and software tooling were **AI-assisted**. Project development must **never** be claimed to have been performed completely without AI assistance.
2. **Dataset Utterances:** All actual utterances in the research dataset are **100% independently human-authored** (zero AI-generated or AI-assisted candidate texts).
3. **Population & Data-Source Limitations:** A single fluent Gurmukhi author does not represent the entire Punjabi-speaking student population. The dataset consists of controlled elicited university-assistance queries rather than authentic production chatbot logs; no real-world deployment reliability claim is made from this dataset alone.

## 5. Dataset Expansion Milestones (Human-Authored)
| Milestone | Groups | Utterances | Status / Condition |
| :--- | :---: | :---: | :--- |
| **Pilot** | 50 | 150 | Active (`70` already authored, `80` remaining in `pilot_human_completion_v3.csv`) |
| **Primary Full-Dataset Target** | 200 | 600 | Target after pilot approval (`140` train / `30` val / `30` test) |
| **Contingency Target** | 150 | 450 | Only if separately approved before model development & final freeze |
| **Extended Target** | 300 | 900 | Only if sufficient time remains after completing the primary target |

*No expansion occurs during this task; partitioning rules remain unchanged.*
