# Decision Log

**Status:** Approved & Frozen (`P0` Baseline `v1.0`)  

## 1. Authorized Decisions (P0 Recovery & Governance)
| ID | Date | Category | Decision | Justification | Effect on Future Phases |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **DEC-01** | 2026-12-20 | C (User-Authorized) | Restore the 9 accidentally deleted tracked files from commit `379415e` using explicit `git restore --source=379415e --worktree -- <paths>` without modifying the Git index. | Recovers prior P0 research-planning work while preserving commit `379415e` and avoiding blanket restores or index mutations. | Restores `docs/phase1/*`, `README.md`, `.gitignore` for audit and reference. |
| **DEC-02** | 2026-12-20 | B (User-Authorized) | Adopt the `P0`–`P11` master roadmap and map legacy `docs/phase1/` (`379415e`) to `P0` without renaming or moving `docs/phase1/`. | Reconciles roadmap numbering while preserving Git history and original file paths. | All subsequent phases, reports, and manifests use `P0`–`P11`. |
| **DEC-03** | 2026-12-20 | B (User-Authorized) | Audit all 9 recovered documents in read-only mode without editing them; log gaps/contradictions as proposed changes. | Prevents silent edits to unapproved historical artifacts (G4, G7). | Ensures `P1` starts only after gaps are reviewed/resolved. |
| **DEC-04** | 2026-12-20 | B (User-Authorized) | Initialize 8 missing governance documents (`project_specification`, `research_protocol`, `requirement_traceability`, `project_status`, `decision_log`, `P00_recovery_and_audit_report`, `artifact_manifest.json`, `master_guardrails`). | Establishes single source of truth for traceability, checksums, and guardrails. | Governs all `P1`–`P11` execution. |
| **DEC-05** | 2026-12-20 | B (User-Authorized) | Mark recovered `docs/phase1/*` files as `RECOVERED — AUDITED — AWAITING USER APPROVAL` in the manifest (not `Approved` or `Frozen`). | Existence in Git does not constitute formal approval (G1, G13). | Blocks `P1` until user approves or amends `P0`. |
| **DEC-06** | 2026-12-20 | C (User-Authorized) | Do not stage or commit restored or newly created files; report final Git status and proposed commit scope/message. | Preserves user control over Git history (G6). | User authorizes commit before `P1` begins. |

## 2. Resolved P0 Decisions (`PEND-01` – `PEND-05`, Approved 2026-12-21)
| ID | Status | Resolution | Effect on Future Phases |
| :--- | :--- | :--- | :--- |
| **PEND-01** | **Approved** | `P0` baseline approved via [p0_methodological_amendment.md](p0_methodological_amendment.md) (`docs/phase1/*` preserved unmodified). Amended schema adds `sample_id`, `group_id`, `scenario_family_id`, controlled `source_type` (AI-generated text **not authorized**), `annotation_status`, `review_status`. | Governs `P1` pilot collection and `P2` grouped splitting. |
| **PEND-02** | **Approved** | Evaluate all 6 ML models in `P4` & `P10`: KNN, Decision Tree, Random Forest, Naive Bayes, Logistic Regression, and Linear SVM (`LinearSVC` preferred). | Satisfies both UCS551 Task 4 and Task 9 reporting table. |
| **PEND-03** | **Approved** | Protected acronym whitelist (`B.Tech`, `M.Tech`, `CGPA`, `SGPA`, `GPA`, `NOC`, `DMC`, `Wi-Fi`, `TPO`, `MST`, `EST`, course codes) does not trigger `code_mixed`. Automated QA screens only; flags ambiguous cases for human review. | Implemented in `P1` QA validation script. |
| **PEND-04** | **Approved** | Intra-annotator consistency on reproducible stratified pilot subset, $\ge 24\text{ h}$ cooling-off target, observed % agreement + Cohen's $\kappa$ ($\ge 0.85$ quality target), explicitly labeled as intra-annotator consistency. | Executed at end of `P1` pilot authoring. |
| **PEND-05** | **Approved** | Literature claims verified in [literature_verification_addendum.md](literature_verification_addendum.md); unsupported/unverifiable numeric claims excluded from protocol and `P11` report. | Enforces **G7** citation integrity. |

## 3. P0 Restricted Methodological Amendment — Hybrid Dataset Strategy (2026-12-21)
| ID | Status | Decision / Question | Justification / Effect |
| :--- | :--- | :--- | :--- |
| **DEC-H1** | **Approved & Frozen** | Adopt hybrid human-authored + AI-assisted linguistic rewrite strategy ([p0_hybrid_dataset_amendment_v1.md](p0_hybrid_dataset_amendment_v1.md)) and `v2.0` 27-column provenance schema ([dataset_schema_amendment_v2.md](dataset_schema_amendment_v2.md)). Pilot: 50 groups (40 hybrid + 10 fully human = 70 human + 80 AI-assisted). Final: 200 groups / 600 utterances (Train 140 hybrid; Val 30 100% human; Test 30 100% human sealed). | Meets Dec 25, 2026 deadline for an individual researcher while protecting Val/Test from AI contamination and preserving all frozen `P0` artifacts (`ba6b3dd`). |
| **PEND-H1** | **Deferred to Gate P1-B** | Defer final AI rewrite `generation_model` selection until Gate P1-B. Design Gate P1-A workflow to be model-independent; before P1-B verify license/ToS, local GPU resources, and run a small Punjabi rewrite trial (`Qwen2.5-7B-Instruct` as a local candidate). | Unblocks Gate P1-A infrastructure while preventing premature model downloads or paid API calls. |
| **PEND-H2** | **Approved & Frozen** | Formally approved `p0_hybrid_dataset_amendment_v1.md`, `dataset_schema_amendment_v2.md`, schema `v2.0`, revised pilot composition, 100% human Val/Test, and validity safeguards; authorized 6-file P0 commit and Gate P1-A hybrid infrastructure preparation. | Freezes P0 amendment and unlocks Gate P1-A. |

## 4. Gate P1-A Approval & Proposed P1-B Review Extension (2026-12-22)
| ID | Status | Decision / Question | Justification / Effect |
| :--- | :--- | :--- | :--- |
| **DEC-P1A** | **Approved** | Approved all 10 verified Gate P1-A hybrid infrastructure artifacts (including `prompts/linguistic_rewrite_v1.md` / `prompt_rewrite_v1.0`), registered them in `manifests/artifact_manifest.json`, and authorized one narrowly scoped Git commit. | Locks P1-A infrastructure cleanly before human base-query authoring; `PEND-H1` remains deferred to Gate P1-B. |
| **PEND-P1B-01** | **Resolved (2026-12-22, Uncommitted)** | Preserved `data/templates/hybrid_review_worksheet_v1.csv` and all approved P1-A scripts untouched. Created versioned 25-column `data/templates/hybrid_review_worksheet_v2.csv`, `src/data_collection/hybrid_review_v2.py` (enforcing all 7 approved criteria: `meaning_preservation_ok`, `intent_preservation_ok`, `representation_ok`, `naturalness_ok`, `grammatical_acceptability_ok`, `no_new_facts_ok`, `no_pii_ok`), and `tests/test_hybrid_review_v2.py` (`13/13` tests passing). | Guarantees 7/7 explicit human review verification before P1-B/P1-C assembly without modifying any frozen P0 or P1-A artifact. |
