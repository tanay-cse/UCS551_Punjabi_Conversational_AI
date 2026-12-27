# P0 Amendment — 150-Group Contingency & Pilot Conditional GO (v1.0)

**Status:** Approved (`2026-12-26`)  
**Submission Deadline:** December 31, 2026  
**Preserves Unmodified:** All earlier frozen `P0` documents (`docs/phase1/*`, `docs/p0_methodological_amendment.md`, `docs/p0_hybrid_dataset_amendment_v1.md`, `docs/p0_human_authored_fallback_amendment_v1.md`, `docs/p0_provenance_reconciliation_amendment_v1.md`, `docs/p0_provenance_reconciliation_amendment_v1_1.md`, `docs/dataset_schema_amendment_v2.md`).

---

## 1. Pilot Gate Decision — **CONDITIONAL GO** (`pilot_review_candidate_v5.csv`)
- **Structural & QA v3:** `50` groups / `150` utterances (`30`/intent, `50`/representation), `0` exact/normalized duplicates, `0/150` QA v3 flags.
- **7-Criterion Human Review:** `50/50 ACCEPTED` (Reviewer `001`).
- **Intra-Annotator Consistency *(not inter-annotator agreement)*:**
  - Full `n=30`: Intent `90.00%` (`27/30`, $\kappa = 0.8750$); Representation `93.33%` (`28/30`, $\kappa = 0.9000$).
  - Sensitivity excluding `BLV5_30`/`G004` (`n=29`): Intent `89.66%` (`26/29`, $\kappa = 0.8711$); Representation `93.10%` (`27/29`, $\kappa = 0.8964$).
- **Required Disclosures & Limitations:**
  1. **Cooling-off Partial Compliance (`BLV5_30` / `G004:gurmukhi`):** `29/30` blind items met $\ge 24\text{ h}$ (`24.15 h` from `v4` review `LastWriteTime`). `BLV5_30` (`G004:gurmukhi`) did **not** meet 24 h (`22.67 h` from text edit `2026-12-25T03:24:56+05:30`; `0.55 h` from re-check acceptance `2026-12-26T01:32:04+05:30`).
  2. **`G029:romanized` Representation Limitation:** Kept **unchanged** (`"Paas hon ton baad provisional degree certificate layi apply kiwen karna hai?"`) and documented as a known boundary limitation (English loanwords `provisional degree certificate`, `apply` in a human `romanized` row).
  3. **AI-Assisted Rows Eligibility (Option B):** Researcher confirmed that **provider terms and coursework rules allow their use** for this non-commercial academic 5-class intent-classification project. Under Option B, the `40` AI-containing pilot groups (`120` utterances) are approved for **`train` only**; the `10` fully human-authored pilot groups (`30` utterances) are eligible for `train`, `val`, or `test`.

---

## 2. Approved 150-Group (`450`-Utterance) Contingency Target
Activates the `150`-group contingency (`30` groups / `90` utterances per intent) instead of the `200`-group target ahead of the December 31, 2026 deadline.

| Pool | Pilot Groups | New Human Groups (`P1-D`) | Total Groups | Total Utterances | Share | Authorship Rule |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`train`** | `40` (AI-containing) | `65` (`13`/intent) | **`105`** | **`315`** | **70.0%** | Hybrid (`40` pilot AI-containing + `65` new human) |
| **`val` + `test`** | `10` (fully human) | `35` (`7`/intent) | **`45`** | **`135`** | **30.0%** | **100% independently human-authored** (e.g., `23` val + `22` test in `P2`, grouped by `group_id` & `scenario_family_id`) |
| **Total** | **`50`** | **`100`** | **`150`** | **`450`** | **100%** | `30` groups / `90` utterances per intent |

---

## 3. Corrected Expansion Arithmetic & Quarantine-Fallback Deficit
- **Correction to prior `200`-group statement:** Total new groups needed beyond the `50` pilot groups is **`150` new groups (`450` utt.)**, not `140` — specifically `100` new `train` + `50` new `val/test` (if the `10` fully human pilot groups go to `val`/`test`), or `90` new `train` + `60` new `val/test` (if all `50` pilot groups stay in `train`).
- **If AI-assisted rows were quarantined (excluded from `train`) under the `150`-group target:**
  - The `40` AI-containing pilot groups (`120` utt.) are dropped; only `10` fully human pilot groups (`30` utt.) remain.
  - **Total human-authored deficit:** `150 - 10 =` **`140` new human-written groups (`420` utt.)** — i.e., **`+40` additional groups (`+120` utt.)** beyond the `100`-group `P1-D` template (`105` new `train` + `35` new `val/test`, using the `10` pilot human-only groups in `val`/`test`).

---

## 4. Authorized `P1-D` Scope (Preparation Only)
- Created blank template `data/templates/expansion_100_human_template_v1.csv` (`G051`–`G150`, `20` groups per intent, `300` blank utterance fields, `35` groups marked `val_or_test_reserved` and `65` marked `train_pool`).
- **Zero** utterances generated; **zero** final `train`/`val`/`test` splits created (splitting executes in `P2` after authoring and validation).
