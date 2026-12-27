"""Pure NumPy-only Deep Neural Network implemented from scratch (UCS551 Task 5 / P5).

Strict library rule:
- Imports Python standard library and NumPy ONLY.
- Zero PyTorch, TensorFlow, Keras, JAX, autograd, or scikit-learn dependencies.

Features:
- Configurable arbitrary hidden layers and neuron counts.
- Weight initializations: random, xavier (Glorot normal), he (Kaiming normal).
- Hidden activations: sigmoid, tanh, relu, leaky_relu (with exact analytical derivatives).
- Numerically stable log-softmax, softmax, and categorical cross-entropy loss.
- Full vectorized forward propagation and manual analytical backpropagation.
- Vanilla mini-batch gradient descent updates with deterministic shuffling.
- Built-in NumPy Macro-F1 monitoring and deep-copy parameter getter/setter for P6+.
"""

from __future__ import annotations

import time
from typing import Callable

import numpy as np

VALID_ACTIVATIONS = ("sigmoid", "tanh", "relu", "leaky_relu")
VALID_INITS = ("random", "xavier", "he")


def one_hot(y_idx: np.ndarray, num_classes: int) -> np.ndarray:
    """Convert integer class indices [0, num_classes-1] to float64 one-hot matrix."""
    y_arr = np.asarray(y_idx, dtype=np.int64).ravel()
    if y_arr.min() < 0 or y_arr.max() >= num_classes:
        raise ValueError(f"Class indices out of bounds for num_classes={num_classes}")
    out = np.zeros((len(y_arr), int(num_classes)), dtype=np.float64)
    out[np.arange(len(y_arr)), y_arr] = 1.0
    return out


def log_softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise log-softmax."""
    z = np.asarray(logits, dtype=np.float64)
    shifted = z - np.max(z, axis=1, keepdims=True)
    log_sum_exp = np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
    return shifted - log_sum_exp


def softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise softmax via exp(log_softmax(logits))."""
    return np.exp(log_softmax(logits))


def categorical_cross_entropy(logits: np.ndarray, y_onehot: np.ndarray) -> float:
    """Mean categorical cross-entropy computed directly from logits via log-softmax."""
    log_probs = log_softmax(logits)
    return float(-np.mean(np.sum(y_onehot * log_probs, axis=1)))


def macro_f1_numpy(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> float:
    """Pure NumPy macro-averaged F1 score."""
    yt = np.asarray(y_true, dtype=np.int64).ravel()
    yp = np.asarray(y_pred, dtype=np.int64).ravel()
    f1s = []
    for c in range(int(num_classes)):
        tp = float(np.sum((yt == c) & (yp == c)))
        fp = float(np.sum((yt != c) & (yp == c)))
        fn = float(np.sum((yt == c) & (yp != c)))
        denom = 2.0 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0.0 else 0.0)
    return float(np.mean(f1s))


class ScratchDNN:
    """Configurable fully-connected neural network implemented purely in NumPy."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int] | tuple[int, ...],
        output_dim: int,
        activation: str = "relu",
        init: str = "he",
        leaky_alpha: float = 0.01,
        seed: int = 42,
    ) -> None:
        if activation not in VALID_ACTIVATIONS:
            raise ValueError(f"Unsupported activation '{activation}'. Choose from {VALID_ACTIVATIONS}.")
        if init not in VALID_INITS:
            raise ValueError(f"Unsupported init '{init}'. Choose from {VALID_INITS}.")
        if int(input_dim) <= 0 or int(output_dim) <= 1:
            raise ValueError("input_dim must be > 0 and output_dim must be >= 2.")
        if not hidden_dims or any(int(h) <= 0 for h in hidden_dims):
            raise ValueError("hidden_dims must be a non-empty sequence of positive integers.")

        self.input_dim = int(input_dim)
        self.hidden_dims = [int(h) for h in hidden_dims]
        self.output_dim = int(output_dim)
        self.layer_dims = [self.input_dim] + self.hidden_dims + [self.output_dim]
        self.num_layers = len(self.layer_dims) - 1
        self.activation = activation
        self.init = init
        self.leaky_alpha = float(leaky_alpha)
        self.seed = int(seed)

        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        self._init_parameters()

    def _init_parameters(self) -> None:
        rng = np.random.default_rng(self.seed)
        self.weights = []
        self.biases = []
        for idx in range(self.num_layers):
            n_in = self.layer_dims[idx]
            n_out = self.layer_dims[idx + 1]
            if self.init == "random":
                std = 0.01
            elif self.init == "xavier":
                std = np.sqrt(2.0 / (n_in + n_out))
            else:  # "he"
                std = np.sqrt(2.0 / n_in)
            w = rng.normal(loc=0.0, scale=std, size=(n_in, n_out)).astype(np.float64)
            b = np.zeros((1, n_out), dtype=np.float64)
            self.weights.append(w)
            self.biases.append(b)

    def count_parameters(self) -> int:
        return int(sum(w.size + b.size for w, b in zip(self.weights, self.biases)))

    def get_parameters(self) -> tuple[list[np.ndarray], list[np.ndarray]]:
        return (
            [w.copy() for w in self.weights],
            [b.copy() for b in self.biases],
        )

    def set_parameters(self, weights: list[np.ndarray], biases: list[np.ndarray]) -> None:
        if len(weights) != self.num_layers or len(biases) != self.num_layers:
            raise ValueError("Parameter list length must match num_layers.")
        self.weights = [np.asarray(w, dtype=np.float64).copy() for w in weights]
        self.biases = [np.asarray(b, dtype=np.float64).copy() for b in biases]

    def _activate(self, z: np.ndarray) -> np.ndarray:
        if self.activation == "sigmoid":
            z_clip = np.clip(z, -500.0, 500.0)
            return 1.0 / (1.0 + np.exp(-z_clip))
        if self.activation == "tanh":
            return np.tanh(z)
        if self.activation == "relu":
            return np.maximum(0.0, z)
        # leaky_relu
        return np.where(z > 0.0, z, self.leaky_alpha * z)

    def _activate_grad(self, z: np.ndarray) -> np.ndarray:
        if self.activation == "sigmoid":
            z_clip = np.clip(z, -500.0, 500.0)
            s = 1.0 / (1.0 + np.exp(-z_clip))
            return s * (1.0 - s)
        if self.activation == "tanh":
            t = np.tanh(z)
            return 1.0 - t * t
        if self.activation == "relu":
            return (z > 0.0).astype(np.float64)
        # leaky_relu
        return np.where(z > 0.0, 1.0, self.leaky_alpha)

    def forward(self, X: np.ndarray) -> tuple[np.ndarray, dict]:
        """Vectorized forward pass returning (logits, cache)."""
        a = np.asarray(X, dtype=np.float64)
        if a.ndim != 2 or a.shape[1] != self.input_dim:
            raise ValueError(f"Expected X shape (N, {self.input_dim}), got {a.shape}")

        activations = [a]
        pre_activations = []
        for idx in range(self.num_layers):
            z = a @ self.weights[idx] + self.biases[idx]
            pre_activations.append(z)
            if idx < self.num_layers - 1:
                a = self._activate(z)
            else:
                a = z  # logits
            activations.append(a)

        cache = {"A": activations, "Z": pre_activations}
        return a, cache

    def compute_gradients(
        self, X: np.ndarray, y_onehot: np.ndarray
    ) -> tuple[float, list[np.ndarray], list[np.ndarray]]:
        """Compute mean CCE loss and exact analytical gradients (dW, db) for all layers."""
        logits, cache = self.forward(X)
        y_oh = np.asarray(y_onehot, dtype=np.float64)
        n = logits.shape[0]
        if y_oh.shape != (n, self.output_dim):
            raise ValueError(f"Expected y_onehot shape ({n}, {self.output_dim}), got {y_oh.shape}")

        loss = categorical_cross_entropy(logits, y_oh)
        probs = softmax(logits)
        dz = (probs - y_oh) / float(n)

        dW_list: list[np.ndarray] = [np.empty(0)] * self.num_layers
        db_list: list[np.ndarray] = [np.empty(0)] * self.num_layers

        for idx in range(self.num_layers - 1, -1, -1):
            a_prev = cache["A"][idx]
            dW_list[idx] = a_prev.T @ dz
            db_list[idx] = np.sum(dz, axis=0, keepdims=True)
            if idx > 0:
                da_prev = dz @ self.weights[idx].T
                dz = da_prev * self._activate_grad(cache["Z"][idx - 1])

        return loss, dW_list, db_list

    def update_parameters(
        self, dW_list: list[np.ndarray], db_list: list[np.ndarray], lr: float
    ) -> None:
        """Vanilla gradient descent parameter update."""
        step = float(lr)
        for idx in range(self.num_layers):
            self.weights[idx] -= step * dW_list[idx]
            self.biases[idx] -= step * db_list[idx]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        logits, _ = self.forward(X)
        return softmax(logits)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)

    def evaluate(self, X: np.ndarray, y_idx: np.ndarray) -> dict[str, float]:
        logits, _ = self.forward(X)
        y_arr = np.asarray(y_idx, dtype=np.int64).ravel()
        y_oh = one_hot(y_arr, self.output_dim)
        loss = categorical_cross_entropy(logits, y_oh)
        preds = np.argmax(softmax(logits), axis=1)
        acc = float(np.mean(preds == y_arr))
        mf1 = macro_f1_numpy(y_arr, preds, self.output_dim)
        return {"loss": loss, "accuracy": acc, "macro_f1": mf1}

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        lr: float = 0.5,
        batch_size: int = 32,
        epochs: int = 150,
        seed: int | None = None,
        eval_fn: Callable[[np.ndarray, np.ndarray], float] | None = None,
    ) -> dict:
        """Train using vanilla mini-batch gradient descent with deterministic shuffling."""
        X_tr = np.asarray(X_train, dtype=np.float64)
        y_tr = np.asarray(y_train, dtype=np.int64).ravel()
        y_tr_oh = one_hot(y_tr, self.output_dim)
        n_samples = X_tr.shape[0]
        eff_batch = max(1, min(int(batch_size), n_samples))

        rng = np.random.default_rng(self.seed if seed is None else int(seed))
        history: list[dict] = []
        cumulative_updates = 0
        t0 = time.perf_counter()

        for epoch in range(1, int(epochs) + 1):
            perm = rng.permutation(n_samples)
            for start in range(0, n_samples, eff_batch):
                batch_idx = perm[start : start + eff_batch]
                _, dW, db = self.compute_gradients(X_tr[batch_idx], y_tr_oh[batch_idx])
                self.update_parameters(dW, db, lr=lr)
                cumulative_updates += 1

            tr_metrics = self.evaluate(X_tr, y_tr)
            if not np.isfinite(tr_metrics["loss"]):
                raise FloatingPointError(f"Non-finite training loss at epoch {epoch}: {tr_metrics['loss']}")

            row = {
                "epoch": epoch,
                "train_loss": round(tr_metrics["loss"], 6),
                "train_acc": round(tr_metrics["accuracy"], 6),
                "train_macro_f1": round(tr_metrics["macro_f1"], 6),
                "cumulative_updates": cumulative_updates,
            }
            if X_val is not None and y_val is not None:
                va_metrics = self.evaluate(X_val, y_val)
                row["val_loss"] = round(va_metrics["loss"], 6)
                row["val_acc"] = round(va_metrics["accuracy"], 6)
                if eval_fn is not None:
                    row["val_macro_f1"] = round(float(eval_fn(y_val, self.predict(X_val))), 6)
                else:
                    row["val_macro_f1"] = round(va_metrics["macro_f1"], 6)
            history.append(row)

        train_time_sec = time.perf_counter() - t0
        return {
            "history": history,
            "train_time_sec": train_time_sec,
            "cumulative_updates": cumulative_updates,
            "epochs": int(epochs),
            "batch_size": eff_batch,
            "lr": float(lr),
        }
