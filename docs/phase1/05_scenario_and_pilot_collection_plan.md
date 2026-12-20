# Phase 1.5: Scenario Collection & 50-Base-Query Pilot Plan

## 1. Permitted Public University Scenario Collection Protocol
- **Permitted Sources:** Publicly accessible Indian university websites (e.g., admission portals, academic calendars, examination notifications, hostel handbooks, fee circulars, and placement cell FAQs) that do not require authentication and allow public informational access (`robots.txt` compliant).
- **Scenario Abstraction (No Verbatim Copying / No Institutional Leakage):**
  - Extract **generic student information needs** (e.g., *late fee penalty per day*, *reappear form submission deadline*, *hostel room allotment priority*, *minimum CGPA for campus drives*) rather than copying institution-specific boilerplate or university names.
  - This prevents models from memorizing institution-specific proper nouns as shortcut features.
- **Collection Code Deliverable:** A Python script (`src/data_collection/fetch_public_scenarios.py`) will log public FAQ/notice topics with timestamps and URLs (using `requests`/`BeautifulSoup` on permitted public FAQ pages) to document scenario grounding for the UCS551 `Data collection code` deliverable.

## 2. 50-Base-Query Human-Authored Pilot Plan
- **Scale:** 50 independently defined `base_query_id`s (`BQ001`–`BQ050`) × 3 representations = **150 total utterances**.
- **Strict Class Balance:** Exactly **10 base queries per intent** (30 utterances per intent).
- **Sub-Topic Stratification (5 sub-topics × 2 base queries per intent):**

| Intent | 5 Distinct Scenario Sub-Topics (2 Base Queries Each) |
| :--- | :--- |
| `Admission` | (1) Eligibility & entrance score, (2) Application deadline & portal, (3) Document verification, (4) Counseling & seat allotment, (5) Lateral entry / migration / cancellation |
| `Fees` | (1) Semester tuition fee amount & schedule, (2) Online/offline payment mode & receipt, (3) Late-fee fine rules, (4) Scholarship / fee concession, (5) Fee refund rules (admission/hostel/exam) |
| `Examination` | (1) Date sheet & exam schedule, (2) Admit card / roll number slip, (3) Reappear / supplementary form, (4) Grading / CGPA / revaluation, (5) Provisional degree / DMC / transcript |
| `Hostel` | (1) Room allotment & application, (2) Mess timings, menu & rules, (3) Gate timings, leave & out-pass, (4) Wi-Fi, maintenance & warden, (5) Room change & hostel vacating |
| `Placement` | (1) TPO registration & resume, (2) Company eligibility (CGPA/backlogs), (3) Drive schedule & interview rounds, (4) Summer internship / industrial training, (5) Off-campus NOC & offer letter |

- **Anti-Template Rule:** No mechanical slot-swapping (e.g., repeating *"X di last date ki hai?"* 10 times). Across the 10 queries per intent, vary `speech_act` (`wh_question`, `yes_no`, `procedural`, `problem_report`), sentence length, and lexical framing.
- **Authoring Workflow:** Write each base query first in natural `gurmukhi`, then author meaning-equivalent `romanized` and `code_mixed` realizations without copy-pasting boilerplate.
