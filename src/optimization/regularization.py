"""Pure NumPy-only regularization and early stopping for ScratchDNN (UCS551 Task 8 / P8).

Strict library rule:
- Imports Python standard library, NumPy, and frozen ScratchDNN/BaseOptimizer ONLY.
- Zero PyTorch, TensorFlow, Keras, JAX, autograd, or scikit-learn dependencies.

Mathematical conventions (weights-only regularization; biases unregularized):
- Batch-averaged cross-entropy:  L_CE = -(1/N) * sum_{i,k} y_{ik} log(p_{ik})
- L2 penalty (Frobenius):        R_L2 = (l2_lambda / 2) * sum_l ||W_l||_F^2
                                 dR_L2 / dW_l = l2_lambda * W_l
- L1 penalty (sum abs):          R_L1 = l1_lambda * sum_l ||W_l||_1
                                 dR_L1 / dW_l = l1_lambda * sign(W_l)
- Total training objective:      J = L_CE + R_L1 + R_L2
- Inverted dropout (rate p):     mask = (U >= p) / (1 - p), applied to hidden post-activations
                                 during training ONLY; disabled during validation/inference.
                                 Backward multiplies dA_prev by the identical mask.
"""

from __future__ import annotations

import math
import time

import numpy as np

from src.models.scratch_dnn import ScratchDNN, categorical_cross_entropy, one_hot, softmax
from src.optimization.optimizers import BaseOptimizer


def compute_reg_penalty(
    weights: list[np.ndarray], l1_lambda: float = 0.0, l2_lambda: float = 0.0
) -> tuple[float, float, float]:
    """Return (l1_penalty, l2_penalty, total_penalty) over weight matrices ONLY (biases excluded)."""
    l1_pen = float(l1_lambda) * sum(float(np.sum(np.abs(w))) for w in weights) if l1_lambda > 0.0 else 0.0
    l2_pen = 0.5 * float(l2_lambda) * sum(float(np.sum(w * w)) for w in weights) if l2_lambda > 0.0 else 0.0
    return l1_pen, l2_pen, l1_pen + l2_pen


def weight_stats(weights: list[np.ndarray], sparsity_tol: float = 1e-4) -> tuple[float, float]:
    """Return (l2_weight_norm, weight_sparsity_fraction_below_tol)."""
    sq = sum(float(np.sum(w * w)) for w in weights)
    total = sum(w.size for w in weights)
    near_zero = sum(int(np.sum(np.abs(w) < sparsity_tol)) for w in weights)
    return math.sqrt(sq), float(near_zero / max(total, 1))


def forward_with_dropout(
    model: ScratchDNN,
    X: np.ndarray,
    dropout_rate: float = 0.0,
    training: bool = False,
    rng: np.random.Generator | None = None,
    fixed_masks: list[np.ndarray] | None = None,
) -> tuple[np.ndarray, dict]:
    """Forward pass applying inverted dropout to hidden post-activations during training only."""
    p = float(dropout_rate)
    if not (0.0 <= p < 1.0):
        raise ValueError(f"dropout_rate must be in [0, 1), got {dropout_rate}")

    a = np.asarray(X, dtype=np.float64)
    activations = [a]
    pre_activations: list[np.ndarray] = []
    masks: list[np.ndarray | None] = []

    use_dropout = training and (p > 0.0 or fixed_masks is not None)
    keep_prob = 1.0 - p

    for idx in range(model.num_layers):
        z = a @ model.weights[idx] + model.biases[idx]
        pre_activations.append(z)
        if idx < model.num_layers - 1:
            a = model._activate(z)
            if use_dropout:
                if fixed_masks is not None:
                    mask = np.asarray(fixed_masks[idx], dtype=np.float64)
                else:
                    gen = rng if rng is not None else np.random.default_rng(0)
                    mask = (gen.random(a.shape) >= p).astype(np.float64) / keep_prob
                a = a * mask
                masks.append(mask)
            else:
                masks.append(None)
        else:
            a = z  # output logits
            masks.append(None)
        activations.append(a)

    return a, {"A": activations, "Z": pre_activations, "masks": masks}


def compute_regularized_gradients(
    model: ScratchDNN,
    X: np.ndarray,
    y_onehot: np.ndarray,
    l1_lambda: float = 0.0,
    l2_lambda: float = 0.0,
    dropout_rate: float = 0.0,
    training: bool = True,
    rng: np.random.Generator | None = None,
    fixed_masks: list[np.ndarray] | None = None,
) -> tuple[float, float, float, list[np.ndarray], list[np.ndarray]]:
    """Return (ce_loss, reg_penalty, total_objective, dW_list, db_list)."""
    logits, cache = forward_with_dropout(
        model,
        X,
        dropout_rate=dropout_rate,
        training=training,
        rng=rng,
        fixed_masks=fixed_masks,
    )
    y_oh = np.asarray(y_onehot, dtype=np.float64)
    n = logits.shape[0]
    ce_loss = categorical_cross_entropy(logits, y_oh)
    _, _, reg_pen = compute_reg_penalty(model.weights, l1_lambda=l1_lambda, l2_lambda=l2_lambda)
    total_obj = ce_loss + reg_pen

    probs = softmax(logits)
    dz = (probs - y_oh) / float(n)

    dW_list: list[np.ndarray] = [np.empty(0)] * model.num_layers
    db_list: list[np.ndarray] = [np.empty(0)] * model.num_layers

    l1 = float(l1_lambda)
    l2 = float(l2_lambda)

    for idx in range(model.num_layers - 1, -1, -1):
        a_prev = cache["A"][idx]
        dw = a_prev.T @ dz
        if l2 > 0.0:
            dw = dw + l2 * model.weights[idx]
        if l1 > 0.0:
            dw = dw + l1 * np.sign(model.weights[idx])
        dW_list[idx] = dw
        db_list[idx] = np.sum(dz, axis=0, keepdims=True)  # biases unregularized

        if idx > 0:
            da_prev = dz @ model.weights[idx].T
            mask = cache["masks"][idx - 1]
            if mask is not None:
                da_prev = da_prev * mask
            dz = da_prev * model._activate_grad(cache["Z"][idx - 1])

    return ce_loss, reg_pen, total_obj, dW_list, db_list


class EarlyStopping:
    """Early stopping with patience, min_delta, and exact best-weight restoration."""

    def __init__(self, patience: int = 15, min_delta: float = 1e-4, mode: str = "min") -> None:
        if int(patience) < 1:
            raise ValueError("patience must be >= 1")
        if mode not in ("min", "max"):
            raise ValueError("mode must be 'min' or 'max'")
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.mode = mode
        self.reset()

    def reset(self) -> None:
        self.best_score: float | None = None
        self.best_epoch: int | None = None
        self.stopped_epoch: int | None = None
        self.wait: int = 0
        self.triggered: bool = False
        self.best_weights: list[np.ndarray] | None = None
        self.best_biases: list[np.ndarray] | None = None

    def _is_improvement(self, score: float) -> bool:
        if self.best_score is None:
            return True
        if self.mode == "min":
            return score < (self.best_score - self.min_delta)
        return score > (self.best_score + self.min_delta)

    def step(self, epoch: int, score: float, model: ScratchDNN) -> bool:
        """Update state with current epoch score; return True when training should stop."""
        if not np.isfinite(score):
            self.triggered = True
            self.stopped_epoch = int(epoch)
            return True

        if self._is_improvement(float(score)):
            self.best_score = float(score)
            self.best_epoch = int(epoch)
            self.wait = 0
            self.best_weights, self.best_biases = model.get_parameters()
            return False

        self.wait += 1
        if self.wait >= self.patience:
            self.triggered = True
            self.stopped_epoch = int(epoch)
            return True
        return False

    def restore_best(self, model: ScratchDNN) -> bool:
        """Restore best recorded weights and biases into model."""
        if self.best_weights is not None and self.best_biases is not None:
            model.set_parameters(self.best_weights, self.best_biases)
            return True
        return False


def train_regularized_dnn(
    model: ScratchDNN,
    optimizer: BaseOptimizer,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_monitor: np.ndarray | None = None,
    y_monitor: np.ndarray | None = None,
    X_val_eval: np.ndarray | None = None,
    y_val_eval: np.ndarray | None = None,
    batch_size: int = 32,
    epochs: int = 150,
    seed: int = 42,
    l1_lambda: float = 0.0,
    l2_lambda: float = 0.0,
    dropout_rate: float = 0.0,
    early_stopping: EarlyStopping | None = None,
) -> dict:
    """Train ScratchDNN with optional L1/L2, inverted dropout, and internal early stopping.

    CRITICAL LEAKAGE RULE:
    - X_monitor, y_monitor MUST come from a group-disjoint subset of the training partition.
    - X_val_eval, y_val_eval is strictly passive observation and is NEVER read by early stopping.
    """
    if early_stopping is not None and (X_monitor is None or y_monitor is None):
        raise ValueError("EarlyStopping requires training-only X_monitor and y_monitor.")

    X_tr = np.asarray(X_train, dtype=np.float64)
    y_tr = np.asarray(y_train, dtype=np.int64).ravel()
    y_tr_oh = one_hot(y_tr, model.output_dim)
    n_samples = X_tr.shape[0]
    eff_batch = max(1, min(int(batch_size), n_samples))

    optimizer.reset()
    if early_stopping is not None:
        early_stopping.reset()

    shuffle_rng = np.random.default_rng(int(seed))
    dropout_rng = np.random.default_rng(int(seed) + 100_003)

    history: list[dict] = []
    cumulative_updates = 0
    diverged = False
    diverged_epoch: int | None = None
    t0 = time.perf_counter()

    for epoch in range(1, int(epochs) + 1):
        perm = shuffle_rng.permutation(n_samples)
        for start in range(0, n_samples, eff_batch):
            idx = perm[start : start + eff_batch]
            _, _, _, dW, db = compute_regularized_gradients(
                model,
                X_tr[idx],
                y_tr_oh[idx],
                l1_lambda=l1_lambda,
                l2_lambda=l2_lambda,
                dropout_rate=dropout_rate,
                training=True,
                rng=dropout_rng,
            )
            if any(not np.all(np.isfinite(g)) for g in dW) or any(not np.all(np.isfinite(g)) for g in db):
                diverged = True
                diverged_epoch = epoch
                break
            optimizer.step(model.weights, model.biases, dW, db)
            cumulative_updates += 1
            if any(not np.all(np.isfinite(w)) for w in model.weights) or any(
                not np.all(np.isfinite(b)) for b in model.biases
            ):
                diverged = True
                diverged_epoch = epoch
                break

        if diverged:
            break

        # Evaluation passes strictly with dropout DISABLED (model.evaluate uses forward without dropout)
        tr_m = model.evaluate(X_tr, y_tr)
        if not np.isfinite(tr_m["loss"]):
            diverged = True
            diverged_epoch = epoch
            break

        _, _, reg_pen = compute_reg_penalty(model.weights, l1_lambda=l1_lambda, l2_lambda=l2_lambda)
        w_norm, w_sparsity = weight_stats(model.weights)

        row = {
            "epoch": epoch,
            "train_ce_loss": round(float(tr_m["loss"]), 6),
            "reg_penalty": round(float(reg_pen), 6),
            "total_objective": round(float(tr_m["loss"] + reg_pen), 6),
            "train_acc": round(float(tr_m["accuracy"]), 6),
            "train_macro_f1": round(float(tr_m["macro_f1"]), 6),
            "weight_l2_norm": round(float(w_norm), 6),
            "weight_sparsity": round(float(w_sparsity), 6),
            "cumulative_updates": cumulative_updates,
        }

        stop_now = False
        if X_monitor is not None and y_monitor is not None:
            mon_m = model.evaluate(X_monitor, y_monitor)
            row["monitor_ce_loss"] = round(float(mon_m["loss"]), 6)
            row["monitor_acc"] = round(float(mon_m["accuracy"]), 6)
            row["monitor_macro_f1"] = round(float(mon_m["macro_f1"]), 6)
            if early_stopping is not None:
                score = mon_m["loss"] if early_stopping.mode == "min" else mon_m["macro_f1"]
                stop_now = early_stopping.step(epoch, score, model)

        # Passive evaluation ONLY (never drives EarlyStopping)
        if X_val_eval is not None and y_val_eval is not None:
            va_m = model.evaluate(X_val_eval, y_val_eval)
            row["val_ce_loss"] = round(float(va_m["loss"]), 6)
            row["val_acc"] = round(float(va_m["accuracy"]), 6)
            row["val_macro_f1"] = round(float(va_m["macro_f1"]), 6)

        history.append(row)
        if stop_now:
            break

    restored_epoch = None
    stopped_epoch = len(history)
    es_triggered = False
    if early_stopping is not None:
        es_triggered = early_stopping.triggered
        if early_stopping.restore_best(model):
            restored_epoch = early_stopping.best_epoch
        if early_stopping.stopped_epoch is not None:
            stopped_epoch = early_stopping.stopped_epoch

    train_time_sec = time.perf_counter() - t0
    w_norm_final, w_sparsity_final = weight_stats(model.weights)
    _, _, reg_pen_final = compute_reg_penalty(model.weights, l1_lambda=l1_lambda, l2_lambda=l2_lambda)

    return {
        "history": history,
        "train_time_sec": round(train_time_sec, 4),
        "cumulative_updates": cumulative_updates,
        "epochs_completed": len(history),
        "stopped_epoch": int(stopped_epoch),
        "restored_epoch": int(restored_epoch) if restored_epoch is not None else int(len(history)),
        "early_stopping_triggered": bool(es_triggered),
        "diverged": bool(diverged),
        "diverged_epoch": diverged_epoch,
        "final_weight_l2_norm": round(float(w_norm_final), 6),
        "final_weight_sparsity": round(float(w_sparsity_final), 6),
        "final_reg_penalty": round(float(reg_pen_final), 6),
    }
