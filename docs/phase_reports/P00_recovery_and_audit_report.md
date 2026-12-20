# P00 Recovery and Audit Report

**Phase:** `P0` — Restricted Recovery, Audit, and Governance Initialization  
**Date:** 2026-12-20  
**Final Status:** `RECOVERY AND P0 AUDIT COMPLETE — AWAITING USER APPROVAL`  

---

## A. Executive Summary
All nine tracked files from legacy commit `379415e` that had been accidentally deleted in the working tree were verified and restored without modifying the Git index or repository history. Each recovered document was audited in read-only mode against the 14 research and UCS551 criteria. Eight missing governance documents—including the project specification, research protocol, requirement traceability matrix, project status, decision log, master guardrails, this report, and the SHA-256 artifact manifest—were initialized. No `P1` data collection, preprocessing, model implementation, or experiments were started.

## B. Initial Repository Condition
- Branch: `main`, HEAD: `379415e` (*"Phase 1: Literature gap, taxonomy, schema, pilot plan, QA criteria, and repo setup"*).
- `git status --porcelain`: Exclusively unstaged deletions (` D`) for the exact 9 files tracked in `379415e`.
- `git diff --cached --name-status`: Empty (no staged changes).
- `git ls-tree -r --name-only 379415e`: Confirmed all 9 paths existed in `379415e`. No unrelated files or additional user changes were present; only empty project directories remained on disk.

## C. Recovery Results
- **Source Commit:** `379415e`
- **Restoration Method:** Explicit `git restore --source=379415e --worktree -- <9 explicit paths>` (no blanket restore, no index modification).
- **Exact Files Restored (9):**
  1. `.gitignore`
  2. `README.md`
  3. `docs/phase1/01_literature_review_and_gap.md`
  4. `docs/phase1/02_intent_taxonomy_and_annotation_guidelines.md`
  5. `docs/phase1/03_linguistic_representation_criteria.md`
  6. `docs/phase1/04_dataset_schema_and_provenance.md`
  7. `docs/phase1/05_scenario_and_pilot_collection_plan.md`
  8. `docs/phase1/06_quality_checks_and_go_nogo_criteria.md`
  9. `docs/phase1/07_repo_structure_and_time_budget.md`
- **Content Verification:** `git diff --name-status` and `git diff --stat` returned empty after restoration; all 9 files are present on disk and SHA-256 checksums were recorded.
- **Remaining Discrepancies:** Because Git `core.autocrlf` is `true` on Windows, `git status --porcelain` displays ` M` on the 9 restored files due to LF/CRLF stat/line-ending normalization even though `git diff` is empty. No content differences exist.

## D. Research Document Audit (Read-Only)
- **Existing Completed Work (Drafts Awaiting Approval):**
  - Clear problem statement, 5-intent domain scope, and exclusion of Shahmukhi (`01`, `02`).
  - Research gap and 3 focused research questions `RQ1`–`RQ3` (`01`).
  - Primary Actionable Need disambiguation rules and single-intent rule (`02`).
  - Operational boundaries and automated pre-check criteria for `gurmukhi`, `romanized`, and `code_mixed` (`03`).
  - 15-column UTF-8 CSV schema with honest `is_self_authored` disclosure and zero-PII rules (`04`).
  - 50-base-query pilot plan (10/intent, 5 sub-topics × 2) with anti-template rule (`05`).
  - 5 QA checks and quantitative Go/No-Go expansion thresholds (`06`).
  - Repository layout and Dec 20–25, 2026 time budget (`07`).
- **Missing Requirements:**
  - Formal falsifiable hypotheses (`H1`–`H3`).
  - Explicit test-set sealing protocol (G8) and cross-representation split integrity rules for `P9`.
  - Experimental protocols for `P4`–`P9` (ML/DNN hyperparameter spaces, controlled 6-optimizer protocol, regularization $\lambda$/dropout/patience, OOV/zero-vector definitions).
  - UCS551 Requirement Traceability Matrix (now initialized in `docs/requirement_traceability.md`).
- **Contradictions:**
  - `07_repo_structure_and_time_budget.md` uses legacy Phase 1–6 numbering instead of `P0`–`P11` (reconciled in `DEC-02`).
  - UCS551 PDF Task 4 specifies `KNN, Decision Tree, Random Forest, Naive Bayes`, while Task 9's reporting table lists `Logistic Regression, Decision Tree, Random Forest, SVM`; `07` only mentions Task 4's four models.
- **Methodological Concerns & Unverified Assumptions:**
  - `01_literature_review_and_gap.md` cites numeric claims (`80k–150k token social media datasets`, `85%–96% accuracy`) and named benchmarks without primary bibliographic citations (must be verified or removed before `P11` per G7).
  - `06_quality_checks_and_go_nogo_criteria.md` specifies blind re-annotation Cohen's $\kappa \ge 0.85$ without specifying the cooling-off duration or explicitly labeling it as **intra-annotator consistency** (not inter-annotator agreement).
  - `03_linguistic_representation_criteria.md` needs a concrete protected-acronym whitelist and Punjabi function-word list so `romanized` vs. `code_mixed` checks are deterministic.
  - `04_dataset_schema_and_provenance.md` lacks `contributor_authored` in `source_type` and lacks a `scenario_family_id` field for near-duplicate scenario grouping under G8.

## E. Governance Files Created (8)
1. `docs/project_specification.md`
2. `docs/research_protocol.md`
3. `docs/requirement_traceability.md`
4. `docs/project_status.md`
5. `docs/decision_log.md`
6. `docs/phase_reports/P00_recovery_and_audit_report.md`
7. `manifests/artifact_manifest.json`
8. `docs/master_guardrails.md`

## F. Files Modified
None (recovered `docs/phase1/*`, `README.md`, `.gitignore` were restored from `379415e` without content edits).

## G. Files Deleted, Moved, or Renamed
None.

## H. Phase Numbering Reconciliation
Legacy Phase 1 (`379415e`, `docs/phase1/*`) maps to `P0` under the `P0`–`P11` roadmap. Legacy Phases 2–6 in `07_repo_structure_and_time_budget.md` map to `P1`–`P11` as documented in `docs/project_status.md`. `docs/phase1/` paths are preserved intact.

## I. Artifact Integrity Verification
All 9 restored files were hashed with SHA-256 and recorded in `manifests/artifact_manifest.json` with status `Recovered` / `Pending review` (`RECOVERED — AUDITED — AWAITING USER APPROVAL`). All 8 newly created governance files are recorded as `Created` / `Pending review`.

## J. Decisions Made and Justification
Recorded in `docs/decision_log.md` (`DEC-01` through `DEC-06`).

## K. Pending User Decisions
Recorded in `docs/decision_log.md` (`PEND-01` through `PEND-05`).

## L. Unresolved Doubts (Blocking vs. Non-Blocking)
- **Blocking for `P1`:** `PEND-01` (P0 baseline approval), `PEND-03` (protected-acronym whitelist), `PEND-04` (intra-annotator cooling-off & labeling).
- **Non-blocking for `P1` (Blocking for later phases):** `PEND-02` (6 ML models vs. 4 ML models for `P4`/`P10`), `PEND-05` (literature citation verification for `P11`).

## M. Final Git Status and Proposed Commit Scope
See completion response Section M (verified after all 8 governance files are written).

## N. Readiness Assessment for P1 Data Collection
**Conditionally Ready — Blocked on User Approval.** The taxonomy, schema, 50-query pilot plan, and QA gates are well-structured, but `P1` cannot start until `PEND-01`, `PEND-03`, and `PEND-04` are approved and Git commit authorization is given.

## O. Exact Recommended Next Steps
1. Review and approve `P0` (`docs/phase1/*` + governance docs) and resolve `PEND-01`–`PEND-04`.
2. Authorize a clean commit of the restored/governance state (or specify Git handling for `core.autocrlf`).
3. Authorize `P1` (public university scenario collection + 50-base-query pilot authoring + QA audit).
