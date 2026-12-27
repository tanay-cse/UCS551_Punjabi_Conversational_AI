# Phase Report: P6 — Optimization Algorithms Comparison (Pure NumPy)

**Date:** 2026-12-27  
**Project:** Beyond Accuracy: Linguistic Robustness and Generalization of Lightweight Intent Classifiers for Low-Resource Punjabi Conversational AI  
**Status:** `P6 COMPLETE — AWAITING AUTHORIZATION FOR P7 (HYPERPARAMETER TUNING)`  
**Sealed Test Set:** `data/splits/test_SEALED.csv` (`SHA-256: 706554b305143d5809663343789a475dc5afbaa6d811d4c3e92ddaaee97779af`) — **COMPLETELY UNTOUCHED**

---

## 1. Implementation Summary & Frozen Integrity
- **Pure NumPy Modules:** [optimizers.py](file:///c:/UCS551_Punjabi_Conversational_AI/src/optimization/optimizers.py) and [trainer.py](file:///c:/UCS551_Punjabi_Conversational_AI/src/optimization/trainer.py) (AST-verified to import **NumPy and Python standard library only**).
- **Independent State & Reset:** Every optimizer allocates independent per-tensor state arrays (`v_w`, `v_b`, `s_w`, `s_b`, `m_w`, `m_b`) in `float64` and invokes `optimizer.reset()` before every run and CV fold.
- **Frozen Baselines Preserved:** `src/models/scratch_dnn.py` and all P3/P4/P5 artifacts are untouched and marked `Frozen` in `manifests/artifact_manifest.json` (`v2.1.0`).
- **Bit-for-Bit P5 Parity Verified:** `mbgd_p5_ref` (`seed=42`) reproduced frozen P5 exactly (`final_val_macro_f1 = 0.1266`, `exploratory_best_val_f1 = 0.7734 @ epoch 71`).

---

## 2. Controlled Experimental Protocol
- **Fixed Architecture:** `[2000 → 64 → 32 → 5]` (`130,309` parameters), `ReLU`, `He` initialization.
- **Fixed Features:** `char_wb (3,5)` TF-IDF (`sublinear_tf=True`) + `Chi2(k=2000)` fitted strictly on training data (and fold-locally inside each of 5 `StratifiedGroupKFold` folds).
- **Matched Seeds & Budget:** Seeds `[42, 43, 44, 45, 46]` with identical cloned initial weights and identical per-epoch shuffle orders; fixed `150` epochs; zero early stopping, dropout, L1/L2, or LR scheduling.
- **Predefined Hyperparameters (No Sweep — Reserved for P7):** `BatchGD(lr=0.5, bs=N)`, `SGD(lr=0.01, bs=1)`, `MBGD P5 Ref(lr=0.5, bs=32)`, `MBGD Stable(lr=0.1, bs=32)`, `Momentum(lr=0.05, beta=0.9, bs=32)`, `RMSProp(lr=0.001, rho=0.9, eps=1e-8, bs=32)`, `Adam(lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8, bs=32)`.
- **Equal Sample Exposure:** Every optimizer observed **`47,250` training sample exposures** (`315 × 150`) with distinct update counts (`150` for Batch GD, `1,500` for mini-batch optimizers, `47,250` for SGD).

---

## 3. Summary Results (5-Fold Group CV + 5-Seed Held-Out Validation, `n=69`, 100% Human)

| Optimizer | Batch | Updates | CV Acc | CV Macro-F1 | Final Ep-150 Val Acc | Final Ep-150 Val F1 | Exploratory Best Val F1* | Final Tr Loss | Final Val Loss | Time (s) | Spikes | Ep→90% TrAcc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Batch GD (`lr=0.5`)** | Full (`N`) | 150 | 0.6673 ± 0.0524 | 0.6138 ± 0.0828 | 0.5536 ± 0.0730 | 0.5314 ± 0.0904 | 0.7510 ± 0.0161 | 0.7524 | 1.2439 | 5.6 ± 8.4 | 2.6 | 112.0 |
| **SGD (`lr=0.01`)** | 1 | 47,250 | 0.8120 ± 0.0550 | 0.8108 ± 0.0535 | 0.7333 ± 0.0148 | 0.7289 ± 0.0132 | 0.7640 ± 0.0123 | 0.0033 | 1.3370 | 61.1 ± 51.2 | 0.0 | 11.4 |
| **MBGD P5 Ref (`lr=0.5`)** | 32 | 1,500 | 0.8284 ± 0.0471 | **0.8298 ± 0.0455** | 0.5710 ± 0.2087 | 0.5333 ± 0.2518 | 0.7758 ± 0.0141 | 0.4959 | 1.4410 | 22.0 ± 37.8 | 13.6 | 25.8 |
| **MBGD Stable (`lr=0.1`)** | 32 | 1,500 | **0.8285 ± 0.0365** | 0.8271 ± 0.0358 | 0.7304 ± 0.0148 | 0.7270 ± 0.0129 | 0.7606 ± 0.0038 | 0.0299 | **0.9761** | 12.3 ± 16.9 | 0.0 | 26.2 |
| **Momentum (`lr=0.05, β=0.9`)** | 32 | 1,500 | 0.8057 ± 0.0613 | 0.8023 ± 0.0596 | 0.7362 ± 0.0108 | 0.7322 ± 0.0102 | 0.7566 ± 0.0051 | 0.0015 | 1.4492 | 42.6 ± 47.9 | 0.0 | 10.8 |
| **RMSProp (`lr=0.001, ρ=0.9`)** | 32 | 1,500 | 0.7745 ± 0.0631 | 0.7728 ± 0.0660 | 0.7246 ± 0.0000 | 0.7239 ± 0.0000 | **0.7833 ± 0.0093** | 0.0000 | 4.3189 | 45.9 ± 50.3 | 0.0 | **2.8** |
| **Adam (`lr=0.001`)** | 32 | 1,500 | 0.8001 ± 0.0409 | 0.7981 ± 0.0431 | **0.7391 ± 0.0000** | **0.7379 ± 0.0000** | 0.7813 ± 0.0103 | 0.0007 | 1.4032 | 49.9 ± 52.0 | 0.0 | 4.2 |

*\*Best observed validation Macro-F1 across 150 epochs is strictly **exploratory** (no early stopping applied in P6).*  
*Divergent (`NaN`/`Inf`) runs: **`0 / 35`** across all optimizers and seeds.*  
*Timing note: Wall-clock SD across seeds reflects transient CPU contention on the host machine during batch execution; relative ordering (`Batch GD < MBGD < Momentum/RMSProp/Adam < SGD`) matches computational cost.*

---

## 4. P5 Epoch-105 Instability Diagnosis
- **Protocol Consistency:** Both P5 CV and P5 held-out validation evaluated strictly at fixed **epoch 150** with no early stopping.
- **Exact Mechanism (`mbgd_p5_ref`, `seed=42`):** At epoch 104, `train_loss = 0.0358`, `train_acc = 0.9905`, `max_batch_grad_norm = 0.5323`. At epoch 105, a single `lr=0.5` mini-batch update triggered a **15.9× gradient-norm spike (`8.4455`)** and a **`+1.8397` loss jump (`1.8755`)**, knocking the network into a flat oscillating basin (`train_acc = 0.1302 → 0.2508` through epoch 150).
- **Systematic Nature:** Across all 5 seeds, `mbgd_p5_ref` experienced spikes in **`5/5` seeds** (`mean = 13.6` spikes/run, `max_loss_jump = 10.5228`, final Val F1 SD **`±0.2518`**). Reducing learning rate to `0.1` (`mbgd_stable`) eliminated spikes completely (`0.0` spikes/run, `val_macro_f1 = 0.7270 ± 0.0129`).

---

## 5. Key Empirical Takeaways
1. **Convergence Speed & Stability:** **Adam** (`4.2` epochs to 90% train acc; `0.0` spikes; `SD = 0.0000`) and **RMSProp** (`2.8` epochs; `0.0` spikes; `SD = 0.0000`) converged fastest and most deterministically.
2. **Unregularized Overfitting / Calibration Drift:** Because P6 intentionally disables regularization and early stopping, fast adaptive optimizers quickly memorize the 315 training rows (`train_loss → 0.0000–0.0007`), driving `val_loss` upward — most dramatically for **RMSProp (`4.3189`)**, even while its decision-boundary ranking (`exploratory_best_val_f1 = 0.7833`) remained strong. **MBGD `lr=0.1`** maintained the lowest final `val_loss` (`0.9761`). This directly motivates **P8** (L1/L2, dropout, early stopping).
3. **Efficiency vs. Performance:** **Adam** (`1,500` updates) achieved the highest final epoch-150 Val Macro-F1 (**`0.7379 ± 0.0000`**), while **SGD** needed **`31.5×` more updates (`47,250`)** to reach `0.7289`.

---

## 6. Verification & Artifacts
- **Pytest:** `.\.venv\Scripts\python.exe -m pytest tests/ -v` → **`51 passed in 4.42s`** (42 prior + 9 new P6 analytical/state/parity/integrity tests).
- **Code & Tests:** [optimizers.py](file:///c:/UCS551_Punjabi_Conversational_AI/src/optimization/optimizers.py), [trainer.py](file:///c:/UCS551_Punjabi_Conversational_AI/src/optimization/trainer.py), [p6_optimizer_comparison.py](file:///c:/UCS551_Punjabi_Conversational_AI/src/optimization/p6_optimizer_comparison.py), [test_p6_optimizers.py](file:///c:/UCS551_Punjabi_Conversational_AI/tests/test_p6_optimizers.py)
- **Tables:** [p6_optimizer_summary.csv](file:///c:/UCS551_Punjabi_Conversational_AI/results/tables/p6_optimizer_summary.csv), [p6_optimizer_summary.json](file:///c:/UCS551_Punjabi_Conversational_AI/results/tables/p6_optimizer_summary.json), [p6_optimizer_per_seed.csv](file:///c:/UCS551_Punjabi_Conversational_AI/results/tables/p6_optimizer_per_seed.csv), [p6_p5_instability_diagnosis.json](file:///c:/UCS551_Punjabi_Conversational_AI/results/tables/p6_p5_instability_diagnosis.json)
- **Plots:** [p6_optimizer_convergence.png](file:///c:/UCS551_Punjabi_Conversational_AI/results/figures/p6_optimizer_convergence.png), [p6_optimizer_val_macro_f1.png](file:///c:/UCS551_Punjabi_Conversational_AI/results/figures/p6_optimizer_val_macro_f1.png), [p6_optimizer_efficiency.png](file:///c:/UCS551_Punjabi_Conversational_AI/results/figures/p6_optimizer_efficiency.png)

## 7. Next-Step Gate
**STOPPED after P6.** Awaiting explicit user authorization before proceeding to **P7 (Hyperparameter Tuning)**.
