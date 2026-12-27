# P0 Deadline and Execution-Schedule Amendment (v1.0)

**Status:** Approved Living Schedule Amendment (`2026-12-23`)  
**Scope:** Deadline and execution schedule **only**. Historical frozen `P0` documents (`docs/phase1/*`, `docs/p0_methodological_amendment.md`, `docs/p0_hybrid_dataset_amendment_v1.md`, `docs/dataset_schema_amendment_v2.md`) remain unmodified.  

---

## 1. Revised Submission Deadline
- **Original Deadline:** December 25, 2026 (recorded in historical `P0` documents)
- **Revised Deadline:** **December 31, 2026** (+6 days)

## 2. Revised Project Priorities
1. Retain the **50-base-query / 150-utterance** pilot (`40` hybrid + `10` fully human).
2. Retain **200 base-query groups / 600 utterances** as the initial full-dataset target (`300` groups / `900` utterances considered only after assessing speed, quality, and remaining time).
3. Preserve **100% independently human-authored** Validation (`30` groups) and Independent Test (`30` groups, sealed until `P10`).
4. Maintain the approved **24-hour intra-annotator cooling-off target**.
5. Prioritize **linguistic quality** during generation rather than minimum latency.
6. Initial local generation candidate: **`Qwen3-4B-Instruct Q4_K_M`** (Apache 2.0, zero Terms-of-Service ambiguity). If Punjabi quality is inadequate, propose a controlled comparison with `Qwen2.5-7B-Instruct Q4_K_M` (separate authorization required before downloading another model).
7. Target **multiple fixed-seed repetitions** for principal controlled experiments (`P6`–`P9`) where feasible.
8. Optional extensions (human-only vs. hybrid training ablation, confidence calibration, data-efficiency analysis) permitted **only after** all mandatory UCS551 requirements are complete.

## 3. Revised Execution Schedule (Dec 23 – Dec 31, 2026)
| Date | Target Phase / Gate | Feasibility Note |
| :--- | :--- | :--- |
| **Dec 23** | `P1-B` local `Qwen3-4B` setup, quality trial, 80-candidate generation & human review | Feasible (~1–2 h setup/trial/gen + ~1 h review) |
| **Dec 24–25** | `P1-C` validation (+ 24 h blind re-annotation) & `P1-D` expansion to 200 groups (600 utt.) | Realistic; 24 h cooling-off fits cleanly across Dec 24→25 |
| **Dec 26** | Dataset finalization (`v2.0` sealed splits) & `P2` (EDA, preprocessing, env setup) | Feasible once `numpy/pandas/sklearn/matplotlib` installed |
| **Dec 27** | `P3` (BoW/TF-IDF, word vs char, Chi2/MI/SVD) & `P4` (6 classical ML models + CV) | Tight but feasible (~6–8 h) |
| **Dec 28** | `P5` (NumPy scratch DNN + gradient check) & `P6` (6 scratch optimizers) | Core engineering day (~8 h) |
| **Dec 29** | `P7` (hyperparameter tuning) & `P8` (L1, L2, inverted dropout, early stopping) | Feasible on CPU with 420–600 utterances |
| **Dec 30** | `P9` (3 primary novelties + multi-seed) & `P10` (sealed test evaluation + error analysis) | High priority; keep optional ablations strictly after `P10` |
| **Dec 31** | `P11` (final UCS551 report, plots, ZIP packaging & reproducibility check) | Full buffer day before deadline |

## 4. Impact on Existing Research Methodology
- **None** on research questions (`RQ1`–`RQ3`), hypotheses (`H1`–`H3`), intent taxonomy, linguistic representation rules, schema `v2.0`, sealed test-set policy, or mandatory UCS551 tasks.
- Resolves **`BLK-P1B-TOS`** by switching from cloud/assistant generation to local **Apache 2.0 `Qwen3-4B-Instruct Q4_K_M`**.
