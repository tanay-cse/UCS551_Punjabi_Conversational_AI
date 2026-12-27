"""Controlled pure NumPy training loop for P6 optimizer comparisons.

Uses the frozen, verified ScratchDNN forward/backward/evaluation methods without
modifying src/models/scratch_dnn.py. Imports stdlib + NumPy + project modules ONLY.
"""

from __future__ import annotations

import math
import time

import numpy as np

from src.models.scratch_dnn import ScratchDNN, one_hot
from src.optimization.optimizers import BaseOptimizer


def train_scratch_dnn_with_optimizer(
    model: ScratchDNN,
    optimizer: BaseOptimizer,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    batch_size: int | None = 32,
    epochs: int = 150,
    seed: int = 42,
    spike_threshold: float = 0.5,
) -> dict:
    """Train ScratchDNN using an external pure NumPy optimizer.

    Always calls optimizer.reset() before epoch 1 so state never leaks across runs/folds.
    Handles non-finite gradients/weights/losses transparently (records diverged=True).
    """
    X_tr = np.asarray(X_train, dtype=np.float64)
    y_tr = np.asarray(y_train, dtype=np.int64).ravel()
    y_tr_oh = one_hot(y_tr, model.output_dim)
    n_samples = X_tr.shape[0]

    if batch_size is None or int(batch_size) >= n_samples:
        eff_batch = n_samples
    else:
        eff_batch = max(1, int(batch_size))

    updates_per_epoch = int(math.ceil(n_samples / eff_batch))
    optimizer.reset()
    rng = np.random.default_rng(int(seed))

    history: list[dict] = []
    cumulative_updates = 0
    cumulative_samples_seen = 0
    diverged = False
    diverged_epoch: int | None = None
    divergence_reason: str | None = None
    prev_loss: float | None = None
    n_loss_spikes = 0
    max_loss_jump = 0.0
    max_grad_norm_overall = 0.0
    epochs_to_train_acc_90: int | None = None
    epochs_to_val_f1_65: int | None = None

    t0 = time.perf_counter()

    for epoch in range(1, int(epochs) + 1):
        perm = rng.permutation(n_samples)
        max_batch_gnorm = 0.0

        for start in range(0, n_samples, eff_batch):
            batch_idx = perm[start : start + eff_batch]
            _, dW, db = model.compute_gradients(X_tr[batch_idx], y_tr_oh[batch_idx])

            if any(not np.all(np.isfinite(g)) for g in dW) or any(not np.all(np.isfinite(g)) for g in db):
                diverged = True
                diverged_epoch = epoch
                divergence_reason = "non_finite_gradient"
                break

            gn_sq = sum(float(np.sum(g * g)) for g in dW) + sum(float(np.sum(g * g)) for g in db)
            gn = math.sqrt(gn_sq)
            if gn > max_batch_gnorm:
                max_batch_gnorm = gn

            optimizer.step(model.weights, model.biases, dW, db)
            cumulative_updates += 1
            cumulative_samples_seen += len(batch_idx)

            if any(not np.all(np.isfinite(w)) for w in model.weights) or any(
                not np.all(np.isfinite(b)) for b in model.biases
            ):
                diverged = True
                diverged_epoch = epoch
                divergence_reason = "non_finite_parameters"
                break

        if diverged:
            break

        tr_metrics = model.evaluate(X_tr, y_tr)
        if not np.isfinite(tr_metrics["loss"]):
            diverged = True
            diverged_epoch = epoch
            divergence_reason = "non_finite_train_loss"
            break

        if prev_loss is not None:
            jump = tr_metrics["loss"] - prev_loss
            if jump > max_loss_jump:
                max_loss_jump = jump
            if jump > spike_threshold:
                n_loss_spikes += 1
        prev_loss = tr_metrics["loss"]

        if max_batch_gnorm > max_grad_norm_overall:
            max_grad_norm_overall = max_batch_gnorm

        if epochs_to_train_acc_90 is None and tr_metrics["accuracy"] >= 0.90:
            epochs_to_train_acc_90 = epoch

        wn_sq = sum(float(np.sum(w * w)) for w in model.weights)
        row = {
            "epoch": epoch,
            "train_loss": round(float(tr_metrics["loss"]), 6),
            "train_acc": round(float(tr_metrics["accuracy"]), 6),
            "train_macro_f1": round(float(tr_metrics["macro_f1"]), 6),
            "max_batch_grad_norm": round(float(max_batch_gnorm), 6),
            "weight_norm": round(math.sqrt(wn_sq), 6),
            "cumulative_updates": cumulative_updates,
            "cumulative_samples_seen": cumulative_samples_seen,
        }

        if X_val is not None and y_val is not None:
            va_metrics = model.evaluate(X_val, y_val)
            row["val_loss"] = round(float(va_metrics["loss"]), 6) if np.isfinite(va_metrics["loss"]) else None
            row["val_acc"] = round(float(va_metrics["accuracy"]), 6)
            row["val_macro_f1"] = round(float(va_metrics["macro_f1"]), 6)
            if epochs_to_val_f1_65 is None and va_metrics["macro_f1"] >= 0.65:
                epochs_to_val_f1_65 = epoch

        history.append(row)

    train_time_sec = time.perf_counter() - t0

    return {
        "history": history,
        "train_time_sec": round(train_time_sec, 4),
        "epochs_completed": len(history),
        "epochs_budget": int(epochs),
        "batch_size": eff_batch,
        "updates_per_epoch": updates_per_epoch,
        "cumulative_updates": cumulative_updates,
        "cumulative_samples_seen": cumulative_samples_seen,
        "diverged": diverged,
        "diverged_epoch": diverged_epoch,
        "divergence_reason": divergence_reason,
        "n_loss_spikes": n_loss_spikes,
        "max_loss_jump": round(float(max_loss_jump), 6),
        "max_grad_norm_overall": round(float(max_grad_norm_overall), 6),
        "epochs_to_train_acc_90": epochs_to_train_acc_90,
        "epochs_to_val_f1_65": epochs_to_val_f1_65,
    }
