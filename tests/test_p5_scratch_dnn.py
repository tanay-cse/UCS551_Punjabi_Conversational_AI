"""Unit, numerical, leakage, and integrity tests for Phase P5 (Scratch NumPy-Only DNN)."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import numpy as np

from src.models.scratch_dnn import (
    ScratchDNN,
    VALID_ACTIVATIONS,
    VALID_INITS,
    categorical_cross_entropy,
    one_hot,
    softmax,
)

ROOT = Path(__file__).resolve().parents[1]
SEALED_TEST_SHA256 = "706554b305143d5809663343789a475dc5afbaa6d811d4c3e92ddaaee97779af"


def test_scratch_dnn_imports_numpy_and_stdlib_only():
    src = (ROOT / "src/models/scratch_dnn.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden = {"torch", "tensorflow", "keras", "jax", "autograd", "sklearn", "scipy"}
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module.split(".")[0])
    assert found.isdisjoint(forbidden), f"Forbidden imports in scratch_dnn.py: {found & forbidden}"
    assert "numpy" in found


def test_p5_never_reads_sealed_test_and_hash_unchanged():
    ts_path = ROOT / "data/splits/test_SEALED.csv"
    assert hashlib.sha256(ts_path.read_bytes()).hexdigest() == SEALED_TEST_SHA256

    for rel in ["src/models/scratch_dnn.py", "src/models/p5_verify_and_baseline.py"]:
        text = (ROOT / rel).read_text(encoding="utf-8")
        for ln in text.splitlines():
            if any(tok in ln for tok in ("read_csv", "open(", "read_text")):
                assert "test_SEALED" not in ln and "TEST_CSV" not in ln


def test_softmax_and_loss_numerical_stability():
    extreme = np.array([
        [1000.0, 1001.0, 999.0, -500.0, 0.0],
        [-10000.0, -10001.0, -9999.0, -10002.0, -10003.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
    ])
    probs = softmax(extreme)
    assert np.all(np.isfinite(probs))
    assert np.all(probs >= 0.0) and np.all(probs <= 1.0)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-12)

    y_oh = one_hot(np.array([0, 2, 4]), 5)
    loss = categorical_cross_entropy(extreme, y_oh)
    assert np.isfinite(loss) and loss >= 0.0

    # Zero logits -> exact loss = ln(5)
    zero_logits = np.zeros((3, 5))
    assert np.isclose(categorical_cross_entropy(zero_logits, y_oh), np.log(5.0), atol=1e-12)


def test_configurable_architecture_shapes_and_param_counts():
    X = np.random.default_rng(0).normal(size=(7, 10))
    for hdims in ([16], [64, 32], [32, 16, 8]):
        m = ScratchDNN(10, hdims, 5, activation="relu", init="he", seed=42)
        logits, _ = m.forward(X)
        assert logits.shape == (7, 5)
        dims = [10] + list(hdims) + [5]
        expected_params = sum(dims[i] * dims[i + 1] + dims[i + 1] for i in range(len(dims) - 1))
        assert m.count_parameters() == expected_params


def test_all_activations_and_inits_forward_backward_finite():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(8, 6))
    y_oh = one_hot(np.array([i % 5 for i in range(8)]), 5)
    for act in VALID_ACTIVATIONS:
        for init in VALID_INITS:
            m = ScratchDNN(6, [5, 4], 5, activation=act, init=init, seed=11)
            loss, dW, db = m.compute_gradients(X, y_oh)
            assert np.isfinite(loss)
            assert all(np.all(np.isfinite(g)) for g in dW)
            assert all(np.all(np.isfinite(g)) for g in db)


def test_numerical_gradient_check_below_1e_5():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(6, 5))
    y_oh = one_hot(np.array([0, 1, 2, 3, 4, 0]), 5)
    eps = 1e-5
    for act in VALID_ACTIVATIONS:
        m = ScratchDNN(5, [4], 5, activation=act, init="xavier", seed=99)
        _, dW_a, db_a = m.compute_gradients(X, y_oh)
        bw, bb = m.get_parameters()
        for l_idx in range(m.num_layers):
            num_w = np.zeros_like(bw[l_idx])
            it = np.nditer(bw[l_idx], flags=["multi_index"])
            for _ in it:
                mi = it.multi_index
                wp = [w.copy() for w in bw]
                wn = [w.copy() for w in bw]
                wp[l_idx][mi] += eps
                wn[l_idx][mi] -= eps
                m.set_parameters(wp, bb)
                lp = categorical_cross_entropy(m.forward(X)[0], y_oh)
                m.set_parameters(wn, bb)
                ln = categorical_cross_entropy(m.forward(X)[0], y_oh)
                num_w[mi] = (lp - ln) / (2.0 * eps)
            m.set_parameters(bw, bb)
            rel_w = np.linalg.norm(dW_a[l_idx] - num_w) / max(np.linalg.norm(dW_a[l_idx]) + np.linalg.norm(num_w), 1e-12)
            assert rel_w < 1e-5, f"{act} layer {l_idx} W rel error {rel_w:.3e}"


def test_parameter_update_and_reproducibility():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(20, 10))
    y = np.array([i % 5 for i in range(20)], dtype=np.int64)
    y_oh = one_hot(y, 5)

    m1 = ScratchDNN(10, [16, 8], 5, activation="tanh", init="xavier", seed=42)
    w_before, _ = m1.get_parameters()
    loss_before, dW, db = m1.compute_gradients(X, y_oh)
    m1.update_parameters(dW, db, lr=0.1)
    loss_after, _, _ = m1.compute_gradients(X, y_oh)
    assert loss_after < loss_before
    assert any(not np.allclose(a, b) for a, b in zip(w_before, m1.weights))

    # Reproducibility across two identical seeded fits
    a = ScratchDNN(10, [16, 8], 5, activation="relu", init="he", seed=42)
    b = ScratchDNN(10, [16, 8], 5, activation="relu", init="he", seed=42)
    a.fit(X, y, lr=0.1, batch_size=5, epochs=10, seed=42)
    b.fit(X, y, lr=0.1, batch_size=5, epochs=10, seed=42)
    assert all(np.array_equal(wa, wb) for wa, wb in zip(a.weights, b.weights))
    assert np.array_equal(a.predict(X), b.predict(X))


def test_p5_artifacts_and_gradient_report_passed():
    required = [
        "results/figures/p3_feature_selection_dimred_comparison_v2.png",
        "results/tables/p5_gradient_check.csv",
        "results/tables/p5_gradient_check.json",
        "results/tables/p5_tiny_overfit_sanity.json",
        "results/figures/p5_tiny_overfit_sanity.png",
        "results/tables/p5_dnn_baseline_history.csv",
        "results/tables/p5_dnn_baseline_results.json",
        "results/tables/p5_dnn_val_predictions.json",
        "results/figures/p5_dnn_baseline_curves.png",
        "results/figures/p5_dnn_val_confusion_matrix.png",
    ]
    for rel in required:
        p = ROOT / rel
        assert p.exists(), f"Missing P5 artifact: {rel}"
        assert p.stat().st_size > 0, f"Empty P5 artifact: {rel}"

    gc = json.loads((ROOT / "results/tables/p5_gradient_check.json").read_text(encoding="utf-8"))
    assert gc["all_passed"] is True
    assert gc["passed_configs"] == 12
    ts = json.loads((ROOT / "results/tables/p5_tiny_overfit_sanity.json").read_text(encoding="utf-8"))
    assert ts["passed"] is True
