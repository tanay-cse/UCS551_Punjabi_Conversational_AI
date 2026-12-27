"""Pure NumPy-only optimization algorithms for ScratchDNN (UCS551 Task 6 / P6).

Strict library rule:
- Imports Python standard library and NumPy ONLY.
- Zero PyTorch, TensorFlow, Keras, JAX, autograd, or scikit-learn dependencies.

Algorithms implemented with independent per-tensor state in float64:
1. BatchGD       (used with batch_size = N)
2. SGD           (used with batch_size = 1)
3. MiniBatchGD   (used with batch_size = 32)
4. MomentumGD    (v = beta * v + g; theta -= lr * v)
5. RMSProp       (s = rho * s + (1 - rho) * g^2; theta -= lr * g / (sqrt(s) + eps))
6. Adam          (m, v EMAs with bias correction by 1 - beta^t)
"""

from __future__ import annotations

import numpy as np


class BaseOptimizer:
    """Base class for pure NumPy optimizers with independent per-tensor state."""

    name: str = "base"

    def __init__(self, lr: float) -> None:
        if float(lr) <= 0.0:
            raise ValueError(f"Learning rate must be > 0, got {lr}")
        self.lr = float(lr)
        self.reset()

    def reset(self) -> None:
        """Clear all accumulated optimizer state between runs and CV folds."""
        self.t: int = 0

    def step(
        self,
        weights: list[np.ndarray],
        biases: list[np.ndarray],
        dW_list: list[np.ndarray],
        db_list: list[np.ndarray],
    ) -> None:
        raise NotImplementedError


class BatchGD(BaseOptimizer):
    """Batch Gradient Descent update rule (used with batch_size = N)."""

    name = "batch_gd"

    def step(self, weights, biases, dW_list, db_list) -> None:
        self.t += 1
        step_lr = self.lr
        for i in range(len(weights)):
            weights[i] -= step_lr * dW_list[i]
            biases[i] -= step_lr * db_list[i]


class SGD(BaseOptimizer):
    """Stochastic Gradient Descent update rule (used with batch_size = 1)."""

    name = "sgd"

    def step(self, weights, biases, dW_list, db_list) -> None:
        self.t += 1
        step_lr = self.lr
        for i in range(len(weights)):
            weights[i] -= step_lr * dW_list[i]
            biases[i] -= step_lr * db_list[i]


class MiniBatchGD(BaseOptimizer):
    """Mini-Batch Gradient Descent update rule (used with batch_size = 32)."""

    name = "minibatch_gd"

    def step(self, weights, biases, dW_list, db_list) -> None:
        self.t += 1
        step_lr = self.lr
        for i in range(len(weights)):
            weights[i] -= step_lr * dW_list[i]
            biases[i] -= step_lr * db_list[i]


class MomentumGD(BaseOptimizer):
    """Classical Momentum: v = beta * v + g; theta -= lr * v."""

    name = "momentum"

    def __init__(self, lr: float = 0.05, beta: float = 0.9) -> None:
        if not (0.0 <= float(beta) < 1.0):
            raise ValueError(f"beta must be in [0, 1), got {beta}")
        self.beta = float(beta)
        super().__init__(lr=lr)

    def reset(self) -> None:
        super().reset()
        self.v_w: list[np.ndarray] | None = None
        self.v_b: list[np.ndarray] | None = None

    def _ensure_state(self, weights: list[np.ndarray], biases: list[np.ndarray]) -> None:
        if self.v_w is None or self.v_b is None:
            self.v_w = [np.zeros_like(w, dtype=np.float64) for w in weights]
            self.v_b = [np.zeros_like(b, dtype=np.float64) for b in biases]

    def step(self, weights, biases, dW_list, db_list) -> None:
        self._ensure_state(weights, biases)
        assert self.v_w is not None and self.v_b is not None
        self.t += 1
        beta = self.beta
        lr = self.lr
        for i in range(len(weights)):
            self.v_w[i] = beta * self.v_w[i] + dW_list[i]
            self.v_b[i] = beta * self.v_b[i] + db_list[i]
            weights[i] -= lr * self.v_w[i]
            biases[i] -= lr * self.v_b[i]


class RMSProp(BaseOptimizer):
    """RMSProp: s = rho * s + (1 - rho) * g^2; theta -= lr * g / (sqrt(s) + eps)."""

    name = "rmsprop"

    def __init__(self, lr: float = 0.001, rho: float = 0.9, eps: float = 1e-8) -> None:
        if not (0.0 <= float(rho) < 1.0):
            raise ValueError(f"rho must be in [0, 1), got {rho}")
        if float(eps) <= 0.0:
            raise ValueError(f"eps must be > 0, got {eps}")
        self.rho = float(rho)
        self.eps = float(eps)
        super().__init__(lr=lr)

    def reset(self) -> None:
        super().reset()
        self.s_w: list[np.ndarray] | None = None
        self.s_b: list[np.ndarray] | None = None

    def _ensure_state(self, weights: list[np.ndarray], biases: list[np.ndarray]) -> None:
        if self.s_w is None or self.s_b is None:
            self.s_w = [np.zeros_like(w, dtype=np.float64) for w in weights]
            self.s_b = [np.zeros_like(b, dtype=np.float64) for b in biases]

    def step(self, weights, biases, dW_list, db_list) -> None:
        self._ensure_state(weights, biases)
        assert self.s_w is not None and self.s_b is not None
        self.t += 1
        rho = self.rho
        one_minus_rho = 1.0 - rho
        lr = self.lr
        eps = self.eps
        for i in range(len(weights)):
            self.s_w[i] = rho * self.s_w[i] + one_minus_rho * (dW_list[i] ** 2)
            self.s_b[i] = rho * self.s_b[i] + one_minus_rho * (db_list[i] ** 2)
            weights[i] -= lr * dW_list[i] / (np.sqrt(self.s_w[i]) + eps)
            biases[i] -= lr * db_list[i] / (np.sqrt(self.s_b[i]) + eps)


class Adam(BaseOptimizer):
    """Adam optimizer with bias-corrected first and second moment estimates."""

    name = "adam"

    def __init__(
        self,
        lr: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        if not (0.0 <= float(beta1) < 1.0):
            raise ValueError(f"beta1 must be in [0, 1), got {beta1}")
        if not (0.0 <= float(beta2) < 1.0):
            raise ValueError(f"beta2 must be in [0, 1), got {beta2}")
        if float(eps) <= 0.0:
            raise ValueError(f"eps must be > 0, got {eps}")
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        super().__init__(lr=lr)

    def reset(self) -> None:
        super().reset()
        self.m_w: list[np.ndarray] | None = None
        self.v_w: list[np.ndarray] | None = None
        self.m_b: list[np.ndarray] | None = None
        self.v_b: list[np.ndarray] | None = None

    def _ensure_state(self, weights: list[np.ndarray], biases: list[np.ndarray]) -> None:
        if self.m_w is None or self.v_w is None or self.m_b is None or self.v_b is None:
            self.m_w = [np.zeros_like(w, dtype=np.float64) for w in weights]
            self.v_w = [np.zeros_like(w, dtype=np.float64) for w in weights]
            self.m_b = [np.zeros_like(b, dtype=np.float64) for b in biases]
            self.v_b = [np.zeros_like(b, dtype=np.float64) for b in biases]

    def step(self, weights, biases, dW_list, db_list) -> None:
        self._ensure_state(weights, biases)
        assert (
            self.m_w is not None
            and self.v_w is not None
            and self.m_b is not None
            and self.v_b is not None
        )
        self.t += 1
        b1, b2 = self.beta1, self.beta2
        bias_corr1 = 1.0 - (b1 ** self.t)
        bias_corr2 = 1.0 - (b2 ** self.t)
        lr = self.lr
        eps = self.eps

        for i in range(len(weights)):
            self.m_w[i] = b1 * self.m_w[i] + (1.0 - b1) * dW_list[i]
            self.v_w[i] = b2 * self.v_w[i] + (1.0 - b2) * (dW_list[i] ** 2)
            m_w_hat = self.m_w[i] / bias_corr1
            v_w_hat = self.v_w[i] / bias_corr2
            weights[i] -= lr * m_w_hat / (np.sqrt(v_w_hat) + eps)

            self.m_b[i] = b1 * self.m_b[i] + (1.0 - b1) * db_list[i]
            self.v_b[i] = b2 * self.v_b[i] + (1.0 - b2) * (db_list[i] ** 2)
            m_b_hat = self.m_b[i] / bias_corr1
            v_b_hat = self.v_b[i] / bias_corr2
            biases[i] -= lr * m_b_hat / (np.sqrt(v_b_hat) + eps)


def create_optimizer(opt_type: str, **kwargs) -> BaseOptimizer:
    key = opt_type.lower()
    if key == "batch_gd":
        return BatchGD(**kwargs)
    if key == "sgd":
        return SGD(**kwargs)
    if key in ("minibatch_gd", "mbgd"):
        return MiniBatchGD(**kwargs)
    if key == "momentum":
        return MomentumGD(**kwargs)
    if key == "rmsprop":
        return RMSProp(**kwargs)
    if key == "adam":
        return Adam(**kwargs)
    raise ValueError(f"Unknown optimizer type: {opt_type}")
