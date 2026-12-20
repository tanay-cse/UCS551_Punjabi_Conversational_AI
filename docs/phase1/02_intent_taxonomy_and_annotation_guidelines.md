# Phase 1.2: Intent Taxonomy and Annotation Guidelines

## 1. Classification Labels (5 Mutually Exclusive Intents)
Every utterance in the dataset is assigned **exactly one** primary intent label from the five UCS551-aligned university student assistance classes:

| Label | Scope & Core Student Information Needs |
| :--- | :--- |
| `Admission` | Eligibility criteria, entrance exams/counseling, application deadlines, document verification, seat allotment, lateral entry, migration, admission cancellation/withdrawal procedures (non-fee steps). |
| `Fees` | Tuition/semester fee amounts, payment deadlines, online/offline payment modes, late-fee fines, fee receipts, scholarships/fee concessions, fee refund rules (including admission/hostel/exam fee *payment or refund amounts/procedures* when the primary ask is financial). |
| `Examination` | Exam schedules/date sheets, admit cards, reappear/supplementary forms, internal/external grading, CGPA/SGPA calculation, revaluation/rechecking, backlog rules, degree/transcript/provisional certificate issuance. |
| `Hostel` | Hostel room allotment, room-change requests, mess rules/timings/menu, hostel gate timings/leave/out-pass, Wi-Fi/maintenance/warden contact, hostel facilities, hostel vacating/allotment eligibility. |
| `Placement` | Campus recruitment drives, company eligibility criteria (CGPA/backlog cutoffs for placements), placement cell registration, internships/industrial training, resume/interview schedules, NOC for off-campus internships/offers. |

## 2. Boundary & Disambiguation Rules
University queries naturally touch adjacent topics. Annotators must apply the **Primary Actionable Need** rule using the decision table below:

1. **Fee vs. Service Domain (`Admission` / `Examination` / `Hostel`):**
   - If the user asks about *how much to pay, payment portal, deadline to pay, late fine, receipt, or refund amount* (even for hostel, exam, or admission), label as **`Fees`**.
   - *Example (`Fees`):* "Hostel mess di fees kithe jama karni hai?" / "Reappear exam di fee kitni hai?"
   - If the user asks about *allotment, form submission steps, eligibility, or schedule* without asking about payment/money, label as the service domain (`Hostel`, `Examination`, `Admission`).
   - *Example (`Examination`):* "Reappear da form kiven bharna hai?"
2. **Placement Eligibility vs. Examination Rules:**
   - If the query asks whether backlogs/CGPA affect *company interviews or TPO registration*, label as **`Placement`**.
   - If the query asks how to *clear a backlog, improve CGPA, or check marks*, label as **`Examination`**.
3. **Admission vs. Examination (Transcripts / Migration):**
   - Pre-enrollment / joining documents (migration certificate required for *new admission*) -> **`Admission`**.
   - Post-enrollment / passing-out documents (provisional degree, DMC, official transcript) -> **`Examination`**.

## 3. Single-Intent & Non-Ambiguity Rule
- Each base query must express **one clear primary intent**.
- Multi-intent compound queries (e.g., *"Hostel room kiven miluga te tuition fee di last date ki aa?"*) are **prohibited** during authoring and must be split or rewritten into single-intent queries.
- Out-of-scope queries (library timings, bus routes, medical leave) are excluded from this 5-class closed-set taxonomy.
