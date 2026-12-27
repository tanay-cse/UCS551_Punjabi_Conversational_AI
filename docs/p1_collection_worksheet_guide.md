# P1 Human Collection Worksheet Guide & Expansion Target

**Status:** P1 Collection Workflow Ready — Awaiting Human-Authored Pilot Data  
**Note:** Frozen `P0` artifacts remain unmodified.

---

## 1. Collection Worksheet Location
- **Primary Worksheet (50 rows = 1 row per `group_id`, UTF-8-BOM for Excel/LibreOffice/VS Code):** [pilot_collection_worksheet_v1.csv](file:///c:/UCS551_Punjabi_Conversational_AI/data/raw/pilot_collection_worksheet_v1.csv)
- **Original 17-Column Template (preserved untouched):** [pilot_collection_template.csv](file:///c:/UCS551_Punjabi_Conversational_AI/data/raw/pilot_collection_template.csv)

The `scenario_prompt_ai_assisted` column is explicitly marked `prompt_origin = ai_assisted_scenario_design` to reduce scenario brainstorming time. All three utterance columns (`gurmukhi_text`, `romanized_text`, `code_mixed_text`) are **blank** for human authoring.

---

## 2. How to Enter and Export Data
1. Open [pilot_collection_worksheet_v1.csv](file:///c:/UCS551_Punjabi_Conversational_AI/data/raw/pilot_collection_worksheet_v1.csv) in Excel, LibreOffice Calc, or VS Code.
2. Fill the three empty utterance columns for each of the 50 groups:
   - `gurmukhi_text`: Pure Gurmukhi Unicode (`U+0A00–U+0A7F`).
   - `romanized_text`: Latin script, Punjabi lexicon (protected acronyms allowed).
   - `code_mixed_text`: Latin script, Punjabi matrix grammar ($\ge 2$ Punjabi tokens) + $\ge 1$ English content word.
3. Set `source_basis` accurately:
   - `self_authored_scenario` → `human_self_authored_elicited` (`is_self_authored=True`)
   - `official_source_inspiration` → `human_self_authored_elicited` (`is_self_authored=True`, put portal URL in `source_reference`)
   - `directly_sourced` → `publicly_sourced` (`is_self_authored=False`, put URL in `source_reference`)
4. Save as `data/raw/pilot_worksheet_completed_v1.csv` and convert to the approved 17-column schema:
   ```powershell
   & "C:\Users\lenovo\AppData\Local\Python\pythoncore-3.14-64\python.exe" src/data_collection/worksheet_tools.py convert --input data/raw/pilot_worksheet_completed_v1.csv --output data/raw/pilot_authored_v1.csv
   ```
5. Run hardened QA screening:
   ```powershell
   & "C:\Users\lenovo\AppData\Local\Python\pythoncore-3.14-64\python.exe" src/data_collection/validate_pilot.py --input data/raw/pilot_authored_v1.csv --report-json results/tables/p1_pilot_qa_report.json
   ```
6. Generate the truly blind re-annotation sheet + separate answer key:
   ```powershell
   & "C:\Users\lenovo\AppData\Local\Python\pythoncore-3.14-64\python.exe" src/data_collection/validate_pilot.py --input data/raw/pilot_authored_v1.csv --prepare-blind data/raw/pilot_blind_sheet.csv --blind-key data/raw/pilot_blind_key_DO_NOT_OPEN.json
   ```
7. After $\ge 24\text{ h}$, complete `reannotated_intent` and `reannotated_representation` in `pilot_blind_sheet.csv`, then score:
   ```powershell
   & "C:\Users\lenovo\AppData\Local\Python\pythoncore-3.14-64\python.exe" src/data_collection/validate_pilot.py --score-blind data/raw/pilot_blind_sheet.csv --blind-key data/raw/pilot_blind_key_DO_NOT_OPEN.json --cooling-off-hours 24
   ```

---

## 3. Dataset Expansion Target (Task 4)
- **Pilot Target (Current Gate):** `50` base queries / `150` utterances (10 per intent × 3 representations).
- **Initial Post-Pilot Expansion Target:** `200` base queries / **`600` total utterances** (40 per intent × 3 representations).
- **Optional Extension:** `300` base queries / `900` utterances **only if** authoring speed and remaining time before December 25, 2026 permit.
- No expansion begins until the completed human-authored pilot is validated and approved.
