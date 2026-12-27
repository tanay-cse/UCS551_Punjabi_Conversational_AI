# Phase Report: P7 — Activation Functions, Weight Initialization & Staged Hyperparameter Tuning

**Date:** 2026-12-27  
**Project:** Beyond Accuracy: Linguistic Robustness and Generalization of Lightweight Intent Classifiers for Low-Resource Punjabi Conversational AI  
**Status:** `P7 COMPLETE — AWAITING AUTHORIZATION FOR P8 (REGULARIZATION)`  
**Sealed Test Set:** `data/splits/test_SEALED.csv` (`SHA-256: 706554b305143d5809663343789a475dc5afbaa6d811d4c3e92ddaaee97779af`) — **COMPLETELY UNTOUCHED**

---

## 1. Preliminary Corrections — P6 Plots `v2`
Regenerated strictly from frozen P6 artifacts (no P6 rerun; original PNGs preserved unchanged):
- [p6_optimizer_convergence_v2.png](file:///c:/UCS551_Punjabi_Conversational_AI/results/figures/p6_optimizer_convergence_v2.png): Expanded validation-loss y-axis (`0.0–4.9`) showing the **complete RMSProp validation-loss curve** (peak `4.55`, final `4.32`).
- [p6_optimizer_efficiency_v2.png](file:///c:/UCS551_Punjabi_Conversational_AI/results/figures/p6_optimizer_efficiency_v2.png): Median bars + strictly non-negative asymmetric IQR (`Q25–Q75`) error bars + all 5 individual seed timings on a log y-axis.
- All P6 artifacts are marked `Frozen` in `manifests/artifact_manifest.json` (`v2.2.0`).

---

## 2. Staged Search Protocol & Zero-Leakage Guarantee
- **Primary Features:** `char_wb (3,5)` TF-IDF (`sublinear_tf=True`) + `Chi2(k=2000)` fitted strictly inside each training fold of `StratifiedGroupKFold(n_splits=5)` grouped by `group_id`.
- **Selection Criterion:** 5-fold group-CV **Macro-F1 (mean)** on `train.csv` ONLY (`val_touched_during_cv_selection = False` for Stages 1–4).
- **Disabled in P7:** Early stopping, dropout, L1/L2 regularization, and LR scheduling remain **OFF** (reserved for P8).
- **Script:** [p7_hyperparameter_tuning.py](file:///c:/UCS551_Punjabi_Conversational_AI/src/optimization/p7_hyperparameter_tuning.py) (pure NumPy `ScratchDNN` + P6 optimizers; zero DL/sklearn NN imports).

---

## 3. Stages 1–4 CV Selection Summary (`train.csv` 5-Fold Group CV Only)
| Stage | Search Space | Selected Best (by CV Macro-F1) | Notable Empirical Findings |
| :--- | :--- | :--- | :--- |
| **Stage 1: Activation × Init** (`12` configs, `MBGD lr=0.1`, `150` ep) | `{sigmoid, tanh, relu, leaky_relu} × {random, xavier, he}` | **`tanh + he`** (`0.8340 ± 0.0495`) | **All `random` (`std=0.01`) and all `sigmoid` configs collapsed to `0.064`** (vanishing gradient / tiny-scale stall); `tanh`/`relu`/`leaky_relu` + `xavier`/`he` all hit `0.821–0.834`. |
| **Stage 2: Optimizer / LR / β** (`15` configs, `tanh + he`, `150` ep) | `MBGD` (`0.1, 0.05, 0.01, 0.001`), `Adam` (`1e-2, 3e-3, 1e-3, 1e-4`), `RMSProp` (`1e-2, 1e-3, 1e-4`), `Momentum` (`β∈{0.8, 0.9, 0.99}`) | **`MBGD lr=0.1`** (`0.8340 ± 0.0495`); best Adam: **`lr=0.0001`** (`0.7950 ± 0.0510`) | `Momentum lr=0.05, β=0.99` was unstable (`0.480` ± high variance); `MBGD lr=0.001` underfit (`0.275`). |
| **Stage 3: Architecture** (`9` configs, `1–4` hidden layers, `150` ep) | `[16], [32], [64], [128], [32,16], [64,32], [128,64], [64,32,16], [64,32,16,16]` | **`[64, 32]`** (`130,309` params, `0.8340`); **Compact:** **`[32, 16]`** (`64,645` params, `0.8292`) | Halving parameters (`130k → 64.6k`) lost only `0.0048` CV Macro-F1; deeper 3–4 layer nets (`0.833 / 0.823`) did not beat 2 layers. |
| **Stage 4: Batch Size & Epochs** (`4` configs × `200` ep, ckpts `50,100,150,200`) | `batch_size ∈ {16, 32, 64, 128}` | **`batch_size=32`** @ `150` ep (`0.8340 ± 0.0495`) | `bs=16, 32` peaked at `150` ep; `bs=128` lagged behind (`0.795` @ `150` ep). |

Full tables: [p7_stage1_activation_init.csv](file:///c:/UCS551_Punjabi_Conversational_AI/results/tables/p7_stage1_activation_init.csv), [p7_stage2_optimizer_lr.csv](file:///c:/UCS551_Punjabi_Conversational_AI/results/tables/p7_stage2_optimizer_lr.csv), [p7_stage3_architecture.csv](file:///c:/UCS551_Punjabi_Conversational_AI/results/tables/p7_stage3_architecture.csv), [p7_stage4_batch_epoch.csv](file:///c:/UCS551_Punjabi_Conversational_AI/results/tables/p7_stage4_batch_epoch.csv).

---

## 4. Stage 5: Shortlisted Finalists (5 Matched Seeds `42–46`, `val.csv` `n=69`, 100% Human)

| Finalist | Arch (Params) | Act / Init / Opt | CV Macro-F1 | Final Ep-150 Val Acc | Final Ep-150 Val F1 | Val ROC-AUC | Expl. Best Val F1* | Tr / Val Loss | Acc Gen Gap | Loss Gen Gap | Med Time (s) | Spikes |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`p7_best_cv`** | `[64, 32]` (`130,309`) | `tanh` / `he` / `MBGD(0.1)` | **`0.8340 ± 0.0495`** | 0.7304 ± 0.0071 | 0.7264 ± 0.0054 | 0.9388 ± 0.0006 | 0.7706 ± 0.0117 | 0.0268 / 0.9680 | 0.2677 | 0.9412 | 2.63 | 0.0 |
| **`p7_compact_tradeoff`** | `[32, 16]` (**`64,645`**) | `tanh` / `he` / `MBGD(0.1)` | 0.8292 ± 0.0544 | 0.7333 ± 0.0071 | 0.7303 ± 0.0071 | 0.9369 ± 0.0022 | 0.7664 ± 0.0056 | 0.0286 / 0.9407 | 0.2654 | 0.9121 | **1.28** | 0.0 |
| **`p7_alt_optimizer`** | `[64, 32]` (`130,309`) | `tanh` / `he` / **`Adam(1e-4)`** | 0.7950 ± 0.0510 | **`0.7768 ± 0.0116`** | **`0.7699 ± 0.0103`** | 0.9372 ± 0.0012 | 0.7793 ± 0.0155 | 0.0974 / **`0.7295`** | **`0.2168`** | **`0.6321`** | 5.84 | 0.0 |
| **`p6_ref_adam`** | `[64, 32]` (`130,309`) | `relu` / `he` / `Adam(1e-3)` | 0.7981 ± 0.0431 | 0.7391 ± 0.0000 | 0.7379 ± 0.0000 | **`0.9395 ± 0.0027`** | **`0.7813 ± 0.0103`** | 0.0007 / 1.4032 | 0.2609 | 1.4025 | 5.80 | 0.0 |

*\*Exploratory peak-epoch validation Macro-F1 (no early stopping applied). `0/20` non-finite divergences across all finalists.*

### Key Scientific Takeaways for P8
1. **Substantial Generalization Gap Persists (`0.217–0.268`):** Even the best unregularized P7 finalists memorize `train.csv` (`train_loss = 0.0007–0.0974`), making **P8** (`L1`, `L2`, inverted dropout, early stopping) the highest-leverage next step.
2. **Recommended P8 Base Candidates:** Carry forward **`p7_best_cv`** (`tanh + he`, `MBGD lr=0.1`, `[64, 32]`, highest CV `0.8340`) and **`p7_alt_optimizer`** (`tanh + he`, `Adam lr=1e-4`, `[64, 32]`, lowest unregularized val loss `0.7295` & highest final Val Macro-F1 **`0.7699`** — exceeding frozen P4 `Naive Bayes: 0.7657`), noting **`p7_compact_tradeoff`** (`[32, 16]`, `64.6k` params, **2× faster**) as the efficiency benchmark.

---

## 5. Verification & Artifacts
- **Pytest:** `.\.venv\Scripts\python.exe -m pytest tests/ -v` → **`54 passed in 4.67s`** (51 prior + 3 new P7 tests).
- **Plots:** [p7_activation_init_heatmap.png](file:///c:/UCS551_Punjabi_Conversational_AI/results/figures/p7_activation_init_heatmap.png), [p7_lr_optimizer_comparison.png](file:///c:/UCS551_Punjabi_Conversational_AI/results/figures/p7_lr_optimizer_comparison.png), [p7_architecture_batch_epoch.png](file:///c:/UCS551_Punjabi_Conversational_AI/results/figures/p7_architecture_batch_epoch.png), [p7_finalists_comparison.png](file:///c:/UCS551_Punjabi_Conversational_AI/results/figures/p7_finalists_comparison.png).
- **Tables & Tests:** [p7_finalists_summary.csv](file:///c:/UCS551_Punjabi_Conversational_AI/results/tables/p7_finalists_summary.csv), [p7_finalists_per_seed.csv](file:///c:/UCS551_Punjabi_Conversational_AI/results/tables/p7_finalists_per_seed.csv), [p7_tuning_summary.json](file:///c:/UCS551_Punjabi_Conversational_AI/results/tables/p7_tuning_summary.json), [test_p7_hyperparameter_tuning.py](file:///c:/UCS551_Punjabi_Conversational_AI/tests/test_p7_hyperparameter_tuning.py).

## 6. Next-Step Gate
**STOPPED after P7.** Awaiting explicit user authorization before proceeding to **P8 (Regularization & Generalization)**.
