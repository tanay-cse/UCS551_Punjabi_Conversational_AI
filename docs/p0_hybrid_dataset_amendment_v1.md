# P0 Methodological Amendment — Hybrid Dataset Strategy (v1.0)

**Status:** Approved & Frozen (`P0` Restricted Methodological Amendment `v1.0`)  
**Date:** 2026-12-21  
**Baseline Referenced:** Commit `379415e` (recovered Phase 1) and Commit `ba6b3dd` (approved & frozen `P0-v1.0` governance baseline)  
**Rationale:** Individual researcher constraint and submission deadline of **December 25, 2026**.  

---

## 1. Scope & Superseded Provisions
All frozen `P0` documents (`docs/phase1/*`, `docs/p0_methodological_amendment.md`, `docs/research_protocol.md`, `docs/project_specification.md`) are preserved unmodified. This addendum explicitly supersedes **only** the following dataset authorship, size, and partitioning provisions:

| Legacy Provision | Source Document | Superseded By (This Amendment) |
| :--- | :--- | :--- |
| Fully human-authored 3-way parallel dataset (`ai_generated_or_assisted` disallowed in primary dataset) | `docs/p0_methodological_amendment.md` §1; `docs/phase1/04_dataset_schema_and_provenance.md` | **Hybrid training dataset**: independently human-authored base queries + human-reviewed AI-assisted rewrites for the two alternative representations (training split only). |
| 100% Gurmukhi-first authoring order | `docs/phase1/05_scenario_and_pilot_collection_plan.md` §2 | **Balanced originating representation** across `gurmukhi`, `romanized`, and `code_mixed` across all 5 intents. |
| 300 base queries / 900 utterances primary target | `docs/phase1/04`, `05`, `06` | **200 base queries / 600 utterances** primary target (`300` base queries retained only as non-automatic optional extension). |
| 17-column dataset schema (`v1.0`) | `docs/p0_methodological_amendment.md` §1 | Extended by **[dataset_schema_amendment_v2.md](dataset_schema_amendment_v2.md)** (`v2.0`, backward-compatible). |

*Unchanged:* Project title, 5 intent classes (`Admission`, `Fees`, `Examination`, `Hostel`, `Placement`), 3 linguistic representations (`gurmukhi`, `romanized`, `code_mixed`), research questions (`RQ1`–`RQ3`), falsifiable hypotheses (`H1`–`H3`), 6 traditional ML models, NumPy-only scratch DNN, and all mandatory UCS551 requirements.

---

## 2. Hybrid Data Collection & Human Review Protocol
1. **Human-Authored Base Queries:** The human researcher independently authors every original base query. The AI must **never** fabricate original base queries.
2. **AI-Assisted Linguistic Rewrites:** For hybrid groups, an approved AI model generates **only the two alternative linguistic representations** of the human-authored base query. The original human-authored text is never rewritten by AI.
3. **Mandatory Human Review (Every AI Rewrite):** The researcher reviews 100% of AI-assisted rewrites for:
   - Meaning preservation & intent consistency
   - Linguistic representation correctness (respecting the protected acronym whitelist)
   - Naturalness & grammatical acceptability
   - Absence of newly introduced factual details
   - Absence of personally identifiable information (PII)
4. **Immutable Provenance Rule:** Human review or human editing of an AI-generated rewrite **never** converts it into an independently human-authored utterance (`is_self_authored = false`, `ai_assisted = true` remain permanent; full generation history is preserved).

---

## 3. Authorship Balancing Across Representations
To avoid confounding `linguistic_representation` with human vs. AI authorship, original human-authored base queries in hybrid groups are distributed approximately evenly across `gurmukhi`, `romanized`, and `code_mixed` across all 5 intents:
- **Pilot (8 hybrid groups per intent = 40 hybrid groups):** Target `3 / 3 / 2` originating representations per intent (rotated across the 5 intents to achieve `14 / 13 / 13` overall: e.g., `14` Gurmukhi-origin, `13` Romanized-origin, `13` Code-Mixed-origin).
- Any residual imbalance is explicitly documented in dataset analysis.

---

## 4. Revised Pilot & Final Dataset Targets

### A. Revised Pilot Target (50 Base-Query Groups / 150 Utterances)
Per intent (`Admission`, `Fees`, `Examination`, `Hostel`, `Placement`): **8 hybrid groups + 2 fully human-authored reference groups**.

| Pilot Group Type | Groups | Human Utterances | AI-Assisted Utterances | Total Utterances | Role |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Hybrid groups (1 human + 2 AI rewrites) | 40 | 40 | 80 | 120 | Training pilot |
| Fully human-authored groups (3 human) | 10 | 30 | 0 | 30 | Pilot quality reference (NOT final test set) |
| **Total Pilot** | **50** | **70** | **80** | **150** | **Assigned to Training after QA approval** |

### B. Final Dataset & Partition Strategy (200 Base-Query Groups / 600 Utterances)
| Partition | Target Groups | Target Utterances | Human-Authored | AI-Assisted | Rules |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Training** | 140 (70%) | 420 | ~160 (incl. 70 pilot + 90 expansion base) | ~260 (incl. 80 pilot + 180 expansion) | Includes all 50 validated pilot groups |
| **Validation** | 30 (15%) | 90 | **90 (100%)** | **0 (Prohibited)** | Reserved **before** generating remaining AI training rewrites |
| **Independent Test** | 30 (15%) | 90 | **90 (100%)** | **0 (Prohibited)** | Reserved **before** AI generation; **sealed** until `P10` |
| **Total** | **200** | **600** | **~340** | **~260** | `300`-group extension **not** auto-activated |

*Leakage Priority:* `70/15/15` proportions are targets; if `scenario_family_id` grouping prevents exact allocation, the deviation is reported rather than permitting cross-split leakage.

---

## 5. Scientific Validity Safeguards & Explicit Limitations
1. AI-generated linguistic patterns may be more regular than naturally occurring student queries.
2. Classifiers may learn generation-specific stylistic patterns in training.
3. Mandatory human review reduces—but does not eliminate—stylistic regularity risk.
4. Human-versus-AI provenance is explicitly tracked at sample level during dataset analysis.
5. Evaluating `Validation` and `Independent Test` strictly on **100% independently human-authored** utterances prevents evaluation contamination from the generation model.
6. A single human author does not represent the entire Punjabi-speaking student population.
7. This study investigates controlled elicited conversational queries, not authentic production university chatbot logs.
8. The hybrid design preserves the research questions (`RQ1`–`RQ3`) while scoping defensible conclusions strictly to controlled elicited evaluation (no real-world deployment reliability claims; AI rewrites are never claimed to be independent natural conversations).

---

## 6. Modifications to Primary Research Experiments (`P9`)
All three primary novelty experiments are preserved:
1. **Cross-representation generalization (3×3 matrix)**
2. **Feature-level linguistic robustness (Word vs. Char TF-IDF, OOV & all-zero rates)**
3. **Equal-budget linguistic diversity in training:** Keep training utterance counts, underlying `group_id`s, and intent distributions identical; match human vs. AI-assisted provenance ratios as closely as the design permits and report any remaining provenance imbalance so diversity is not confounded with uncontrolled AI sample growth.
4. **Optional Provenance-Composition Analysis:** Comparing model performance under different human/AI training compositions is permitted **only after** all mandatory UCS551 tasks (`P1`–`P11`) and the 3 primary novelties are complete.

---

## 7. AI Model Usage-Term Verification
Before generating any AI-assisted rewrites, the chosen model's terms must permit academic classifier training data creation:
- **Proprietary Cloud APIs (Gemini API, OpenAI, Anthropic):** All prohibit using outputs to *"develop models that compete with [the provider's] Services."* While a 5-class lightweight academic intent classifier (TF-IDF + classical ML / NumPy MLP) does not compete with general-purpose LLMs—and OpenAI's usage policies explicitly permit academic research and non-competing classifiers—proprietary API terms contain broad anti-training clauses that require explicit confirmation of the active provider's current Terms of Service.
- **Permissive Open-Weight Models (Recommended Zero-Restriction Option):** Running an **Apache 2.0** open-weight model locally on the researcher's dedicated GPU (e.g., Qwen2.5) imposes zero downstream training or anti-competing-model restrictions.
- **Action Required:** Deferred to **Gate P1-B** (`PEND-H1`). Gate P1-A generation workflow is model-independent; before Gate P1-B, verify candidate license/ToS, local GPU resources, and run a small Punjabi rewrite quality trial.
