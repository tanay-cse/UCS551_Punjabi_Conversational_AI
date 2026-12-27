# Phase P1 — Pilot Authoring & QA Guide (50 Base Queries / 150 Utterances)

**Status:** P1 Pilot Preparation Complete — Awaiting Human-Authored Pilot Data  
**Authoritative Baseline:** `P0-v1.0` ([p0_methodological_amendment.md](p0_methodological_amendment.md))  

---

## 1. Verified Permitted Public University Sources
Scenario topics are grounded in publicly accessible Indian university portals (no login required, `robots.txt` checked via `src/data_collection/fetch_public_scenarios.py`):
1. **Panjab University, Chandigarh (PU):** `https://puchd.ac.in/`, `https://admissions.puchd.ac.in/`, `https://results.puchd.ac.in/`
2. **Punjabi University, Patiala (PUP):** `https://www.pupadmissions.ac.in/`, `https://puphostel.in/`
3. **Guru Nanak Dev University, Amritsar (GNDU):** `https://www.gndu.ac.in/`, `https://www.gnduadmissions.org/`, `https://eservices3.gndu.ac.in/hostel/`

*Rule:* Extract **generic student information needs** only; strip/omit institution-specific proper nouns and all PII.

---

## 2. Pilot Target & Structure
- **Scale:** `50` base scenarios (`G001`–`G050`) × `3` linguistic representations = **`150` human-authored utterances** (`S0001`–`S0150`).
- **Balance:** Exactly `10` `group_id`s per intent (`Admission`, `Fees`, `Examination`, `Hostel`, `Placement`), each with `10` distinct `scenario_topic`s and varied `speech_act`s (`wh_question`, `yes_no`, `procedural`, `problem_report`).
- **Template File:** [pilot_collection_template.csv](file:///c:/UCS551_Punjabi_Conversational_AI/data/raw/pilot_collection_template.csv) (generated with empty `text` column).

---

## 3. Human Authoring Instructions
1. Open `data/raw/pilot_collection_template.csv` in UTF-8 mode (e.g., LibreOffice Calc / VS Code / Excel with UTF-8 BOM or Python CSV editor).
2. For each `group_id` (`G001`–`G050`), author **natural, non-templated** utterances in `text` following [02_intent_taxonomy_and_annotation_guidelines.md](phase1/02_intent_taxonomy_and_annotation_guidelines.md) and [03_linguistic_representation_criteria.md](phase1/03_linguistic_representation_criteria.md):
   - **`gurmukhi`**: Pure Gurmukhi Unicode (`U+0A00–U+0A7F`), zero Latin characters.
   - **`romanized`**: Latin script with Punjabi lexicon/grammar (protected acronyms `B.Tech`, `M.Tech`, `CGPA`, `SGPA`, `GPA`, `NOC`, `DMC`, `Wi-Fi`, `TPO`, `MST`, `EST` are allowed without making it `code_mixed`).
   - **`code_mixed`**: Latin script with Punjabi matrix grammar ($\ge 2$ Punjabi tokens) + $\ge 1$ non-whitelisted English academic content word/phrase.
3. Update `annotation_status` from `draft` to `pilot_authored` for completed rows and save as `data/raw/pilot_authored_v1.csv` (preserving `pilot_collection_template.csv`).
4. Run automated QA screening:
   ```powershell
   python src/data_collection/validate_pilot.py --input data/raw/pilot_authored_v1.csv --report-json results/tables/p1_pilot_qa_report.json
   ```
5. Review all `representation_flags` and `near_duplicates` manually (automated rules never silently relabel).
6. Generate the stratified 20% (30-utterance) blind re-annotation sheet:
   ```powershell
   python src/data_collection/validate_pilot.py --input data/raw/pilot_authored_v1.csv --prepare-blind data/raw/pilot_blind_reaudit.csv
   ```
7. Wait **$\ge 24$ hours** (cooling-off period; if shorter, request approval and record exact hours), fill `reannotated_intent` and `reannotated_representation`, and score intra-annotator consistency:
   ```powershell
   python src/data_collection/validate_pilot.py --input data/raw/pilot_authored_v1.csv --score-blind data/raw/pilot_blind_reaudit.csv --cooling-off-hours 24
   ```

---

## 4. Estimated Human Authoring Workload
- Authoring 50 base queries × 3 representations (150 utterances) with anti-template variation: **~2.5 to 3.5 hours**.
- Manual QA review & triplet meaning-preservation check: **~0.5 hours**.
- Blind re-annotation (30 utterances, after $\ge 24\text{ h}$ cooling-off): **~0.3 hours**.
- **Total:** **~3.3 to 4.3 hours**.
