# Phase Report: P5 — Scratch NumPy-Only DNN Implementation

**Date:** 2026-12-27  
**Project:** Beyond Accuracy: Linguistic Robustness and Generalization of Lightweight Intent Classifiers for Low-Resource Punjabi Conversational AI  
**Status:** `P5 COMPLETE — AWAITING AUTHORIZATION FOR P6 (OPTIMIZATION ALGORITHMS)`  
**Sealed Test Set:** `data/splits/test_SEALED.csv` (`SHA-256: 706554b305143d5809663343789a475dc5afbaa6d811d4c3e92ddaaee97779af`) — **COMPLETELY UNTOUCHED**

---

## 1. Preliminary Correction — P3 Heatmap `v2`
- **Issue Fixed:** Original `p3_feature_selection_dimred_comparison.png` shared the y-axis with Panel 3 (`Naive Bayes`, which excluded SVD), clipping `svd_50`, `svd_100`, `svd_200` on Panels 1–2 and overlapping x-tick labels.
- **Solution:** Created [p3_regenerate_heatmap_v2.py](file:///c:/UCS551_Punjabi_Conversational_AI/src/preprocessing/p3_regenerate_heatmap_v2.py) reading strictly from frozen `results/tables/p3_feature_comparison.csv` (P3 was **not** rerun; original PNG preserved unchanged) → [p3_feature_selection_dimred_comparison_v2.png](file:///c:/UCS551_Punjabi_Conversational_AI/results/figures/p3_feature_selection_dimred_comparison_v2.png). All 9 regimes align across all 3 panels, with `Naive Bayes` SVD exclusions cleanly rendered as masked gray `"N/A (nonneg)"` cells and dedicated colorbar axis.
- **Frozen Baselines:** All P3/P4 artifacts are preserved and marked `Frozen` in `manifests/artifact_manifest.json` (`v2.0.0`).

---

## 2. Pure NumPy-Only `ScratchDNN` Architecture
- **Module:** [scratch_dnn.py](file:///c:/UCS551_Punjabi_Conversational_AI/src/models/scratch_dnn.py) (verified via AST test to import **NumPy and Python standard library ONLY** — zero PyTorch, TensorFlow, Keras, JAX, autograd, or sklearn).
- **Components Implemented (UCS551 Task 5):**
  - Configurable arbitrary hidden layers and neuron counts (`layer_dims = [input_dim, *hidden_dims, output_dim]`).
  - Weight initialization: `random` ($\mathcal{N}(0, 0.01^2)$), `xavier` ($\mathcal{N}(0, 2/(n_{\text{in}}+n_{\text{out}}))$), `he` ($\mathcal{N}(0, 2/n_{\text{in}})$); zero biases.
  - Hidden activations & exact analytical derivatives: `sigmoid`, `tanh`, `relu`, `leaky_relu`.
  - Numerically stable `log_softmax`, `softmax`, and logit-based `categorical_cross_entropy` (verified on $\pm 10^4$ extreme logits).
  - Vectorized forward pass, manual analytical backpropagation, vanilla mini-batch GD updates, deterministic per-epoch shuffling, pure NumPy `macro_f1_numpy` monitoring, and deep-copy `get_parameters()` / `set_parameters()` for P6 controlled optimizer comparisons.

---

## 3. Numerical Gradient Checking (`eps=1e-5`, Central Finite Differences)
- **Script:** [p5_verify_and_baseline.py](file:///c:/UCS551_Punjabi_Conversational_AI/src/models/p5_verify_and_baseline.py) | **Full Results:** [p5_gradient_check.csv](file:///c:/UCS551_Punjabi_Conversational_AI/results/tables/p5_gradient_check.csv), [p5_gradient_check.json](file:///c:/UCS551_Punjabi_Conversational_AI/results/tables/p5_gradient_check.json).
- **Primary Suite (`N=12, D=8, hidden=[6, 5], K=5`):** **12/12 passed** (`max_W_rel_error = 3.533e-06`).
- **Supplemental 1-Layer Probe (`hidden=[6]`, `random` init):** **2/2 passed** (`relu`: `W=3.289e-09`, `b=6.438e-09`; `leaky_relu`: `W=5.116e-09`, `b=8.402e-09`).
- **Float64 Cancellation Note:** For 2-layer `std=0.01` `random` init with `relu`/`leaky_relu`, layer-1 bias gradient norms are tiny (`7.88e-08` and `4.31e-07`), so IEEE-754 `float64` finite-difference rounding yields `rel_error` of `8.80e-05` / `6.22e-05` despite **`abs_error <= 5.36e-11`** (`< 1e-9`). All well-conditioned tensors (`||g||_2 >= 1e-4`), including all 8 Xavier/He configs (`5.04e-11` to `2.41e-09`) and the supplemental 1-layer `random`-init probe, pass **`rel_error < 1e-5`**.

---

## 4. Tiny-Dataset Overfitting Sanity Check
- **Setup:** `n=15` utterances (`3`/intent from `train.csv`), `char_wb (3,5)` TF-IDF fit strictly on those 15 samples, `ScratchDNN([D, 32, 16, 5], ReLU, He)`, vanilla MBGD (`lr=0.5`, `batch_size=5`, `epochs=250`).
- **Result:** **`final_train_loss = 0.000384`**, **`final_train_acc = 1.0000`** (`passed = True`). Plot: [p5_tiny_overfit_sanity.png](file:///c:/UCS551_Punjabi_Conversational_AI/results/figures/p5_tiny_overfit_sanity.png).

---

## 5. Bounded P5 Baseline Results (NO Optimizer/HP/Regularization Sweep)
- **Features:** `char_wb (3,5)` TF-IDF (`sublinear_tf=True`) + `Chi2(k=2000)`, fitted exclusively on `train.csv` (and strictly inside each fold for 5-fold group CV).
- **Architecture:** `[2000 → 64 → 32 → 5]` (**`130,309` parameters**), `ReLU`, `He` init, vanilla Mini-Batch GD (`lr=0.5`, `batch_size=32`, `epochs=150`, `1,500` updates, `seed=42`).
- **Reproducibility:** Bit-for-bit identical across two seeded runs (`max_abs_weight_diff = 0.0`, `max_abs_bias_diff = 0.0`).
- **Timing:** `train_time = 5.6157s` (CPU NumPy) | `val_infer_time = 2.160 ms` total (`0.0313 ms/sample`).

| Evaluation | Metric | Value | Notes |
| :--- | :--- | :---: | :--- |
| **5-Fold Group CV (`train.csv`)** | Macro-F1 / Accuracy | **`0.8298 ± 0.0455`** / `0.8284` | Comparable to P4 Linear SVM (`0.8536`), LR (`0.8392`) |
| **Peak Observed Curve Point** *(no early stopping)* | Min Val Loss (epoch 62) | `0.8245` | Train loss `0.1124`, Train Acc `0.9905` |
| **Peak Observed Curve Point** *(no early stopping)* | Best Val Macro-F1 (epoch 71) | **`0.7734`** (`Val Acc = 0.7826`) | Above P4 best Val (`Naive Bayes: 0.7657`) |
| **Final Fixed Epoch 150** *(unregularized, fixed `lr=0.5`)* | Val Acc / Macro-F1 / ROC-AUC | `0.2319` / `0.1266` / `0.6383` | Post-convergence overshoot at epoch 105 |

- **Per-Representation Final Epoch 150 (`val.csv`):** `gurmukhi`: Acc `0.3043` / F1 `0.1800`; `romanized`: Acc `0.1739` / F1 `0.0696`; `code_mixed`: Acc `0.2174` / F1 `0.1126`.
- **Diagnostic Interpretation (Motivation for P6–P8):** As shown in [p5_dnn_baseline_curves.png](file:///c:/UCS551_Punjabi_Conversational_AI/results/figures/p5_dnn_baseline_curves.png), vanilla Mini-Batch GD at fixed `lr=0.5` learns rapidly to `99%+` train accuracy and `0.7734` val Macro-F1 by epoch 71, then suffers a sharp mini-batch overshoot at epoch 105 (`train_loss`: `0.036 → 1.875`) and oscillates without recovery through epoch 150. This unvarnished baseline directly motivates **P6** (Momentum, RMSProp, Adam), **P7** (learning-rate/architecture tuning), and **P8** (L1/L2, dropout, early stopping).
- **Artifacts:** [p5_dnn_baseline_history.csv](file:///c:/UCS551_Punjabi_Conversational_AI/results/tables/p5_dnn_baseline_history.csv), [p5_dnn_baseline_results.json](file:///c:/UCS551_Punjabi_Conversational_AI/results/tables/p5_dnn_baseline_results.json), [p5_dnn_val_predictions.json](file:///c:/UCS551_Punjabi_Conversational_AI/results/tables/p5_dnn_val_predictions.json), [p5_dnn_val_confusion_matrix.png](file:///c:/UCS551_Punjabi_Conversational_AI/results/figures/p5_dnn_val_confusion_matrix.png).

---

## 6. Verification & Regression Suite
- **Pytest:** `.\.venv\Scripts\python.exe -m pytest tests/ -v` → **`42 passed in 6.84s`** (34 prior + 8 new P5 tests).
- **Sealed Test:** `data/splits/test_SEALED.csv` untouched (`SHA-256: 706554b305143d5809663343789a475dc5afbaa6d811d4c3e92ddaaee97779af`).
- **Git State:** Zero files staged or committed.

## 7. Next-Step Gate
**STOPPED after P5.** Awaiting explicit authorization before proceeding to **P6 (Optimization Algorithms Comparison)**.
