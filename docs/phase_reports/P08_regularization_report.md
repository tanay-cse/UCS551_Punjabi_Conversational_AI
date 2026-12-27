# Phase Report: P8 — Regularization & Generalization (Pure NumPy)

**Date:** 2026-12-27  
**Project:** Beyond Accuracy: Linguistic Robustness and Generalization of Lightweight Intent Classifiers for Low-Resource Punjabi Conversational AI  
**Status:** `P8 COMPLETE — AWAITING AUTHORIZATION FOR P9 (RESEARCH NOVELTY EXPERIMENTS)`  
**Sealed Test Set:** `data/splits/test_SEALED.csv` (`SHA-256: 706554b305143d5809663343789a475dc5afbaa6d811d4c3e92ddaaee97779af`) — **COMPLETELY UNTOUCHED**

---

## 1. Pure NumPy Implementation & Mathematical Conventions
- **Module:** [regularization.py](file:///c:/UCS551_Punjabi_Conversational_AI/src/optimization/regularization.py) (AST-verified: stdlib + NumPy + frozen `ScratchDNN`/`BaseOptimizer` ONLY; zero DL or sklearn imports).
- **Conventions (weights-only regularization; biases unregularized):**
  - Batch-averaged cross-entropy: $L_{\text{CE}} = -\frac{1}{N}\sum_{i,k} y_{ik}\log \hat{p}_{ik}$
  - L2 penalty: $R_{\text{L2}} = \frac{\lambda_2}{2}\sum_l \|W_l\|_F^2$ (grad $+\lambda_2 W_l$)
  - L1 penalty: $R_{\text{L1}} = \lambda_1\sum_l \|W_l\|_1$ (subgrad $+\lambda_1 \operatorname{sign}(W_l)$)
  - Total objective: $J = L_{\text{CE}} + R_{\text{L1}} + R_{\text{L2}}$ (reported separately)
  - Inverted dropout: `mask = (U >= p) / (1 - p)` on hidden post-activations during training ONLY; disabled during validation/inference; identical mask applied in backward pass.
  - `EarlyStopping(patience=15, min_delta=1e-4, mode="min")`: exact best-weight restoration & independent `reset()`.

### Numerical Gradient Checks (`eps=1e-5`, `tol=1e-5`)
| Case | `l1` | `l2` | `dropout` | Max `W` Rel Error | Max `b` Rel Error | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `l2_only` | 0.00 | 0.05 | 0.0 | `1.496e-10` | `1.713e-10` | PASS |
| `l1_only` | 0.05 | 0.00 | 0.0 | `1.130e-10` | `1.395e-10` | PASS |
| `dropout_only` | 0.00 | 0.00 | 0.3 | `1.238e-10` | `6.736e-11` | PASS |
| `combined_l1_l2_dropout` | 0.02 | 0.05 | 0.3 | `1.073e-10` | `2.493e-10` | PASS |

---

## 2. Leakage-Free Experimental Protocol
- **Retained P7 Bases (exact settings preserved):** `p7_best_cv` (`[64,32]`, `tanh+he`, `MBGD lr=0.1`), `p7_compact_tradeoff` (`[32,16]`, `64,645` params, `tanh+he`, `MBGD lr=0.1`), `p7_alt_optimizer` (`[64,32]`, `tanh+he`, `Adam lr=1e-4`).
- **Outer CV:** 5-fold `StratifiedGroupKFold` (`84g` outer-train / `21g` outer-score, `0` overlap).
- **Early-Stopping Isolation (`val_used_for_early_stopping = False`):** Inside each outer training fold, a group-disjoint inner split (`~67g` train / `~17g` monitor) drives `EarlyStopping`; the outer scoring fold is never used for stopping or feature fitting. On `val.csv`, `internal_mon` uses `84g/21g` from `train.csv`, and `cv_epoch_refit` uses the CV-derived median restored epoch on full `105g` `train.csv`.
- **Stages:** Stage 1 (`3 × 9 = 27` individual CV configs) + Stage 2 (`3 × 3 = 9` bounded combos) → Stage 3 (`3 × 4 × 5` matched seeds `42–46` = `60` val runs).

---

## 3. Shortlisted Stage 3 Results (`val.csv`, `n=69`, 100% Human, 5-Seed Mean)

| Base | Variant (Regime) | CV F1 | Val Acc | Val Macro-F1 | Val ROC-AUC | Tr / Val CE | Reg Pen / Obj | Acc / F1 Gap | Stop / Rest Ep | Updates | Med Time | `||W||_F` | Sparsity |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`p7_best_cv`** | `unreg_baseline` (`none`) | **0.8340** | 0.7304 | 0.7264 | 0.9388 | 0.0268 / 0.9680 | 0.0000 / 0.0268 | 0.2677 / 0.2717 | 150 / 150 | 1500 | 2.47s | 19.56 | 0.0020 |
| `p7_best_cv` | `best_reg_no_es` (`l2_1e-4`) | **0.8340** | 0.7304 | 0.7264 | **0.9389** | 0.0280 / 0.9578 | 0.0187 / 0.0468 | 0.2677 / 0.2717 | 150 / 150 | 1500 | 3.47s | 19.36 | 0.0021 |
| `p7_best_cv` | `best_es_internal_mon` (`l2+drop+es`) | 0.7518 | **0.7333** | **0.7322** | 0.9277 | 0.0766 / **0.8815** | 0.0166 / 0.0932 | **0.2547 / 0.2561** | 112.6 / 97.6 | 901 | 2.59s | **18.21** | 0.0022 |
| `p7_best_cv` | `best_es_cv_epoch_refit` (`l2+drop+es`) | 0.7518 | 0.7275 | 0.7253 | 0.9384 | 0.0579 / 0.9062 | 0.0177 / 0.0756 | 0.2655 / 0.2677 | 101 / 101 | 1010 | 2.44s | 18.80 | 0.0021 |
| **`p7_compact`** | `unreg_baseline` (`none`) | 0.8292 | 0.7333 | 0.7303 | 0.9369 | 0.0286 / 0.9407 | 0.0000 / 0.0286 | 0.2654 / 0.2685 | 150 / 150 | 1500 | 1.17s | 17.09 | 0.0021 |
| `p7_compact` | `best_reg_no_es` (`l1_1e-5`) | **0.8322** | 0.7333 | 0.7303 | **0.9370** | 0.0292 / 0.9375 | 0.0233 / 0.0525 | 0.2654 / 0.2685 | 150 / 150 | 1500 | 2.26s | 16.94 | **0.0152** |
| `p7_compact` | `best_es_internal_mon` (`early_stop`) | 0.7396 | **0.7391** | **0.7375** | 0.9245 | 0.0880 / 0.8639 | 0.0000 / 0.0880 | **0.2506 / 0.2522** | 108.8 / 93.8 | 870 | 0.88s | **15.43** | 0.0019 |
| `p7_compact` | `best_es_cv_epoch_refit` (`early_stop`) | 0.7396 | 0.7362 | 0.7353 | 0.9349 | 0.0822 / **0.8064** | 0.0000 / 0.0822 | 0.2549 / 0.2559 | 86 / 86 | 860 | **0.68s** | 15.88 | 0.0020 |
| **`p7_alt_opt`** | `unreg_baseline` (`none`) | 0.7950 | **0.7768** | **0.7699** | **0.9372** | 0.0974 / **0.7295** | 0.0000 / 0.0974 | **0.2168 / 0.2238** | 150 / 150 | 1500 | 5.29s | 21.92 | 0.0013 |
| `p7_alt_opt` | `best_reg_no_es` (`l2_1e-2`) | **0.8285** | 0.7507 | 0.7451 | 0.9302 | 0.3534 / 0.8315 | 0.6020 / 0.9554 | 0.2385 / 0.2442 | 150 / 150 | 1500 | 6.91s | **10.97** | 0.0042 |
| `p7_alt_opt` | `best_es_internal_mon` (`l2+es`) | 0.7530 | 0.7565 | 0.7526 | 0.9227 | 0.3690 / 0.8889 | 0.6118 / 0.9808 | 0.2316 / 0.2355 | 150 / 150 | 1200 | 6.17s | 11.06 | 0.0041 |
| `p7_alt_opt` | `best_es_cv_epoch_refit` (`l2+es`) | 0.7530 | 0.7507 | 0.7451 | 0.9302 | 0.3534 / 0.8315 | 0.6020 / 0.9554 | 0.2385 / 0.2442 | 150 / 150 | 1500 | 8.35s | **10.97** | 0.0042 |

*`0/60` non-finite divergences across all shortlisted runs.*

### Key Scientific Takeaways
1. **MBGD Bases Clearly Benefited from Early Stopping + Light Regularization:** Both `p7_best_cv` and `p7_compact_tradeoff` improved Val Macro-F1 (`+0.58` to `+0.72` pts), cut Val CE loss (`-0.09` to `-0.13`), shrank L2 weight norms, and narrowed generalization gaps (`-0.013` to `-0.015`) while stopping ~35–43% earlier (`86–101` epochs).
2. **L1 Induces Real Sparsity:** On `p7_compact_tradeoff`, even mild `l1=1e-5` lifted weight sparsity (`|W| < 1e-4`) by **7.2×** (`0.0021 → 0.0152`) and raised CV Macro-F1 (`0.8292 → 0.8322`).
3. **Strong L2 (`1e-2`) Helped Adam CV by `+3.35` Pts (`0.7950 → 0.8285`)** and halved weight norm (`21.92 → 10.97`), though on the small 69-row `val.csv` slice the unregularized `Adam(1e-4)` baseline remained highest (`0.7699`, slightly above frozen P4 `Naive Bayes: 0.7657`). We retain both `p7_alt_optimizer` (`unreg_baseline` & `l2_1e-2`) and `p7_compact_tradeoff` (`early_stop`) as clean candidates for **P9/P10**.
4. **Low-Resource Early-Stopping Sample Cost:** Carving a `~17`-group inner monitor out of an `84`-group outer fold lowered outer-CV Macro-F1 (`~0.83 → ~0.75`) simply because inner training dropped from `84` to `67` groups — a critical low-resource finding.

---

## 4. Verification & Artifacts
- **Pytest:** `.\.venv\Scripts\python.exe -m pytest tests/ -v` → **`61 passed in 5.17s`** (54 prior + 7 new P8 tests).
- **Plots:** [p8_regularization_comparison.png](file:///c:/UCS551_Punjabi_Conversational_AI/results/figures/p8_regularization_comparison.png), [p8_overfitting_learning_curves.png](file:///c:/UCS551_Punjabi_Conversational_AI/results/figures/p8_overfitting_learning_curves.png), [p8_generalization_gap_and_norms.png](file:///c:/UCS551_Punjabi_Conversational_AI/results/figures/p8_generalization_gap_and_norms.png), [p8_early_stopping_and_tradeoff.png](file:///c:/UCS551_Punjabi_Conversational_AI/results/figures/p8_early_stopping_and_tradeoff.png).
- **Tables & Code:** [regularization.py](file:///c:/UCS551_Punjabi_Conversational_AI/src/optimization/regularization.py), [p8_regularization_experiments.py](file:///c:/UCS551_Punjabi_Conversational_AI/src/optimization/p8_regularization_experiments.py), [p8_reg_gradient_check.csv](file:///c:/UCS551_Punjabi_Conversational_AI/results/tables/p8_reg_gradient_check.csv), [p8_shortlist_val_summary.csv](file:///c:/UCS551_Punjabi_Conversational_AI/results/tables/p8_shortlist_val_summary.csv), [p8_regularization_summary.json](file:///c:/UCS551_Punjabi_Conversational_AI/results/tables/p8_regularization_summary.json), [test_p8_regularization.py](file:///c:/UCS551_Punjabi_Conversational_AI/tests/test_p8_regularization.py).

## 5. Next-Step Gate
**STOPPED after P8.** Awaiting explicit authorization before proceeding to **P9 (Research Novelty Experiments)**.
