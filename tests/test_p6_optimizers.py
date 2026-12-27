"""Analytical unit, state-isolation, parity, and integrity tests for P6 optimizers."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import numpy as np

from src.models.scratch_dnn import ScratchDNN
from src.optimization.optimizers import (
    Adam,
    BatchGD,
    MiniBatchGD,
    MomentumGD,
    RMSProp,
    SGD,
)
from src.optimization.trainer import train_scratch_dnn_with_optimizer

ROOT = Path(__file__).resolve().parents[1]
SEALED_TEST_SHA256 = "706554b305143d5809663343789a475dc5afbaa6d811d4c3e92ddaaee97779af"


def test_optimizers_and_trainer_pure_numpy_only():
    forbidden = {"torch", "tensorflow", "keras", "jax", "autograd", "sklearn", "scipy"}
    for rel in ["src/optimization/optimizers.py", "src/optimization/trainer.py"]:
        tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
        found = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                found.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                found.add(node.module.split(".")[0])
        assert found.isdisjoint(forbidden), f"Forbidden imports in {rel}: {found & forbidden}"
        assert "numpy" in found


def test_p6_never_reads_sealed_test():
    ts = ROOT / "data/splits/test_SEALED.csv"
    assert hashlib.sha256(ts.read_bytes()).hexdigest() == SEALED_TEST_SHA256
    for rel in [
        "src/optimization/optimizers.py",
        "src/optimization/trainer.py",
        "src/optimization/p6_optimizer_comparison.py",
    ]:
        text = (ROOT / rel).read_text(encoding="utf-8")
        for ln in text.splitlines():
            if any(tok in ln for tok in ("read_csv", "open(", "read_text")):
                assert "test_SEALED" not in ln and "TEST_CSV" not in ln


def test_gd_variants_exact_closed_form():
    for cls in (BatchGD, SGD, MiniBatchGD):
        opt = cls(lr=0.1)
        w = [np.array([[1.0, -2.0]]), np.array([[0.5]])]
        b = [np.array([[0.0, 0.25]]), np.array([[-0.1]])]
        dw = [np.array([[2.0, -4.0]]), np.array([[1.0]])]
        db = [np.array([[0.5, -0.5]]), np.array([[0.2]])]
        opt.step(w, b, dw, db)
        assert np.allclose(w[0], np.array([[0.8, -1.6]]), atol=1e-12)
        assert np.allclose(w[1], np.array([[0.4]]), atol=1e-12)
        assert np.allclose(b[0], np.array([[-0.05, 0.30]]), atol=1e-12)
        assert np.allclose(b[1], np.array([[-0.12]]), atol=1e-12)


def test_momentum_two_step_and_independent_state():
    opt = MomentumGD(lr=0.1, beta=0.9)
    w = [np.array([[1.0]]), np.array([[2.0]])]
    b = [np.array([[0.0]]), np.array([[0.0]])]
    dw1 = [np.array([[1.0]]), np.array([[0.5]])]
    db1 = [np.array([[0.2]]), np.array([[-0.1]])]
    opt.step(w, b, dw1, db1)
    # Step 1: v1 = dw1; w = w - lr * v1
    assert np.allclose(w[0], [[0.9]], atol=1e-12)
    assert np.allclose(w[1], [[1.95]], atol=1e-12)
    assert opt.v_w[0] is not opt.v_w[1]

    dw2 = [np.array([[2.0]]), np.array([[0.0]])]
    db2 = [np.array([[0.0]]), np.array([[0.3]])]
    opt.step(w, b, dw2, db2)
    # Step 2: v2 = 0.9 * dw1 + dw2
    assert np.allclose(opt.v_w[0], [[2.9]], atol=1e-12)
    assert np.allclose(opt.v_w[1], [[0.45]], atol=1e-12)
    assert np.allclose(w[0], [[0.9 - 0.29]], atol=1e-12)
    assert np.allclose(w[1], [[1.95 - 0.045]], atol=1e-12)


def test_rmsprop_two_step_exact():
    opt = RMSProp(lr=0.01, rho=0.9, eps=1e-8)
    w = [np.array([[1.0]])]
    b = [np.array([[0.0]])]
    g1 = 2.0
    s1 = 0.1 * (g1 ** 2)
    exp_w1 = 1.0 - 0.01 * g1 / (np.sqrt(s1) + 1e-8)
    opt.step(w, b, [np.array([[g1]])], [np.array([[0.0]])])
    assert np.allclose(w[0], [[exp_w1]], atol=1e-12)

    g2 = -1.0
    s2 = 0.9 * s1 + 0.1 * (g2 ** 2)
    exp_w2 = exp_w1 - 0.01 * g2 / (np.sqrt(s2) + 1e-8)
    opt.step(w, b, [np.array([[g2]])], [np.array([[0.0]])])
    assert np.allclose(w[0], [[exp_w2]], atol=1e-12)


def test_adam_two_step_bias_correction_exact():
    b1, b2, eps, lr = 0.9, 0.999, 1e-8, 0.001
    opt = Adam(lr=lr, beta1=b1, beta2=b2, eps=eps)
    w = [np.array([[1.0]])]
    b = [np.array([[0.5]])]

    m = 0.0
    v = 0.0
    exp_w = 1.0
    for t, g in [(1, 2.0), (2, -0.5)]:
        m = b1 * m + (1.0 - b1) * g
        v = b2 * v + (1.0 - b2) * (g ** 2)
        m_hat = m / (1.0 - b1 ** t)
        v_hat = v / (1.0 - b2 ** t)
        exp_w -= lr * m_hat / (np.sqrt(v_hat) + eps)
        opt.step(w, b, [np.array([[g]])], [np.array([[0.0]])])
        assert opt.t == t
        assert np.allclose(w[0], [[exp_w]], atol=1e-12)


def test_state_reset_and_p5_mbgd_parity():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(24, 10))
    y = np.array([i % 5 for i in range(24)], dtype=np.int64)

    # Bit-for-bit parity with frozen ScratchDNN.fit(lr=0.5)
    m_p5 = ScratchDNN(10, [8], 5, activation="relu", init="he", seed=42)
    m_p6 = ScratchDNN(10, [8], 5, activation="relu", init="he", seed=42)
    m_p5.fit(X, y, lr=0.5, batch_size=8, epochs=6, seed=42)
    opt_mb = MiniBatchGD(lr=0.5)
    train_scratch_dnn_with_optimizer(m_p6, opt_mb, X, y, batch_size=8, epochs=6, seed=42)
    assert all(np.array_equal(a, b) for a, b in zip(m_p5.weights, m_p6.weights))
    assert all(np.array_equal(a, b) for a, b in zip(m_p5.biases, m_p6.biases))

    # Optimizer reset gives bit-for-bit identical Adam trajectories
    opt_adam = Adam(lr=0.01)
    a = ScratchDNN(10, [8], 5, activation="relu", init="he", seed=42)
    b = ScratchDNN(10, [8], 5, activation="relu", init="he", seed=42)
    train_scratch_dnn_with_optimizer(a, opt_adam, X, y, batch_size=8, epochs=5, seed=42)
    train_scratch_dnn_with_optimizer(b, opt_adam, X, y, batch_size=8, epochs=5, seed=42)
    assert all(np.array_equal(wa, wb) for wa, wb in zip(a.weights, b.weights))


def test_divergence_handling_transparent():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(16, 6))
    y = np.array([i % 5 for i in range(16)], dtype=np.int64)
    m = ScratchDNN(6, [8], 5, activation="relu", init="he", seed=42)
    res = train_scratch_dnn_with_optimizer(m, MiniBatchGD(lr=1e6), X, y, batch_size=8, epochs=10, seed=42)
    assert res["diverged"] is True or res["n_loss_spikes"] > 0


def test_p6_expected_artifacts_complete():
    required = [
        "results/tables/p6_optimizer_summary.csv",
        "results/tables/p6_optimizer_summary.json",
        "results/tables/p6_optimizer_per_seed.csv",
        "results/tables/p6_p5_instability_diagnosis.json",
        "results/figures/p6_optimizer_convergence.png",
        "results/figures/p6_optimizer_val_macro_f1.png",
        "results/figures/p6_optimizer_efficiency.png",
    ]
    for rel in required:
        p = ROOT / rel
        assert p.exists(), f"Missing P6 artifact: {rel}"
        assert p.stat().st_size > 0, f"Empty P6 artifact: {rel}"

    s = json.loads((ROOT / "results/tables/p6_optimizer_summary.json").read_text(encoding="utf-8"))
    assert len(s["summary"]) == 7
    assert s["p5_parity_verified"] is True
