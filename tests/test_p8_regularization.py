"""Analytical, gradient-check, dropout, early-stopping, and integrity tests for P8."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import numpy as np

from src.models.scratch_dnn import ScratchDNN, categorical_cross_entropy, one_hot
from src.optimization.optimizers import Adam
from src.optimization.regularization import (
    EarlyStopping,
    compute_reg_penalty,
    compute_regularized_gradients,
    forward_with_dropout,
    train_regularized_dnn,
)

ROOT = Path(__file__).resolve().parents[1]
SEALED_TEST_SHA256 = "706554b305143d5809663343789a475dc5afbaa6d811d4c3e92ddaaee97779af"


def test_regularization_module_pure_numpy_only():
    tree = ast.parse((ROOT / "src/optimization/regularization.py").read_text(encoding="utf-8"))
    forbidden = {"torch", "tensorflow", "keras", "jax", "autograd", "sklearn", "scipy"}
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module.split(".")[0])
    assert found.isdisjoint(forbidden), f"Forbidden imports: {found & forbidden}"
    assert "numpy" in found


def test_p8_never_reads_sealed_test():
    ts = ROOT / "data/splits/test_SEALED.csv"
    assert hashlib.sha256(ts.read_bytes()).hexdigest() == SEALED_TEST_SHA256
    for rel in [
        "src/optimization/regularization.py",
        "src/optimization/p8_regularization_experiments.py",
    ]:
        text = (ROOT / rel).read_text(encoding="utf-8")
        for ln in text.splitlines():
            if any(tok in ln for tok in ("read_csv", "open(", "read_text")):
                assert "test_SEALED" not in ln and "TEST_CSV" not in ln


def test_reg_penalty_excludes_biases_and_matches_closed_form():
    w = [np.array([[1.0, -2.0]]), np.array([[3.0]])]
    l1, l2, tot = compute_reg_penalty(w, l1_lambda=0.1, l2_lambda=0.2)
    assert np.isclose(l1, 0.1 * (1 + 2 + 3), atol=1e-12)
    assert np.isclose(l2, 0.5 * 0.2 * (1 + 4 + 9), atol=1e-12)
    assert np.isclose(tot, l1 + l2, atol=1e-12)


def test_regularization_and_dropout_numerical_gradients():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(8, 6))
    y_oh = one_hot(np.array([i % 5 for i in range(8)]), 5)
    m = ScratchDNN(6, [5, 4], 5, activation="tanh", init="he", seed=9)
    bw, bb = m.get_parameters()
    # Push tiny weights away from 0 for smooth L1 finite differences
    bw_safe = [np.where(np.abs(w) < 0.05, np.where(w >= 0, 0.08, -0.08), w) for w in bw]
    m.set_parameters(bw_safe, bb)

    mask_rng = np.random.default_rng(123)
    p = 0.3
    fixed_masks = [
        (mask_rng.random((8, 5)) >= p).astype(np.float64) / (1.0 - p),
        (mask_rng.random((8, 4)) >= p).astype(np.float64) / (1.0 - p),
    ]

    eps = 1e-5
    for l1, l2, use_drop in [(0.0, 0.05, False), (0.05, 0.0, False), (0.0, 0.0, True), (0.02, 0.05, True)]:
        masks = fixed_masks if use_drop else None
        dr = p if use_drop else 0.0
        _, _, _, dW_a, db_a = compute_regularized_gradients(
            m, X, y_oh, l1_lambda=l1, l2_lambda=l2, dropout_rate=dr, training=True, fixed_masks=masks
        )
        base_w, base_b = m.get_parameters()
        for l_idx in range(m.num_layers):
            num_w = np.zeros_like(base_w[l_idx])
            it = np.nditer(base_w[l_idx], flags=["multi_index"])
            for _ in it:
                mi = it.multi_index
                wp = [w.copy() for w in base_w]
                wn = [w.copy() for w in base_w]
                wp[l_idx][mi] += eps
                wn[l_idx][mi] -= eps
                m.set_parameters(wp, base_b)
                lp = categorical_cross_entropy(forward_with_dropout(m, X, dr, True, fixed_masks=masks)[0], y_oh) + compute_reg_penalty(wp, l1, l2)[2]
                m.set_parameters(wn, base_b)
                ln = categorical_cross_entropy(forward_with_dropout(m, X, dr, True, fixed_masks=masks)[0], y_oh) + compute_reg_penalty(wn, l1, l2)[2]
                num_w[mi] = (lp - ln) / (2.0 * eps)
            m.set_parameters(base_w, base_b)
            rel_w = np.linalg.norm(dW_a[l_idx] - num_w) / max(np.linalg.norm(dW_a[l_idx]) + np.linalg.norm(num_w), 1e-12)
            assert rel_w < 1e-5, f"l1={l1} l2={l2} drop={use_drop} L{l_idx} W err={rel_w:.3e}"


def test_inverted_dropout_train_vs_eval_and_scaling():
    X = np.random.default_rng(1).normal(size=(20, 6))
    m = ScratchDNN(6, [12], 5, activation="relu", init="he", seed=42)
    # Disabled in eval mode -> identical to standard forward
    z_eval, _ = forward_with_dropout(m, X, dropout_rate=0.5, training=False)
    z_std, _ = m.forward(X)
    assert np.array_equal(z_eval, z_std)
    # Deterministic per seed & inverted scaling factor == 1 / (1 - p)
    _, c1 = forward_with_dropout(m, X, dropout_rate=0.4, training=True, rng=np.random.default_rng(77))
    _, c2 = forward_with_dropout(m, X, dropout_rate=0.4, training=True, rng=np.random.default_rng(77))
    assert np.array_equal(c1["masks"][0], c2["masks"][0])
    uniq = set(np.unique(c1["masks"][0]).tolist())
    assert uniq.issubset({0.0, 1.0 / 0.6})


def test_early_stopping_patience_restore_and_reset():
    m = ScratchDNN(4, [4], 3, activation="tanh", init="he", seed=1)
    es = EarlyStopping(patience=2, min_delta=1e-3, mode="min")
    w_ep1, b_ep1 = m.get_parameters()
    assert es.step(1, 1.0, m) is False
    # Mutate weights at epoch 2 (worse) and epoch 3 (worse -> stop!)
    m.weights[0] += 5.0
    assert es.step(2, 1.1, m) is False
    m.weights[0] += 5.0
    assert es.step(3, 1.2, m) is True
    assert es.best_epoch == 1 and es.stopped_epoch == 3
    assert es.restore_best(m) is True
    assert all(np.array_equal(a, b) for a, b in zip(m.weights, w_ep1))
    assert all(np.array_equal(a, b) for a, b in zip(m.biases, b_ep1))
    es.reset()
    assert es.best_score is None and es.triggered is False and es.wait == 0


def test_p8_artifacts_and_no_val_leakage():
    summary = json.loads((ROOT / "results/tables/p8_regularization_summary.json").read_text(encoding="utf-8"))
    assert summary["sealed_test_touched"] is False
    assert summary["val_used_for_early_stopping"] is False
    assert summary["all_grad_checks_passed"] is True

    required = [
        "results/tables/p8_reg_gradient_check.csv",
        "results/tables/p8_reg_gradient_check.json",
        "results/tables/p8_stage1_individual_cv.csv",
        "results/tables/p8_stage2_combinations_cv.csv",
        "results/tables/p8_shortlist_val_summary.csv",
        "results/tables/p8_shortlist_per_seed.csv",
        "results/tables/p8_regularization_summary.json",
        "results/figures/p8_regularization_comparison.png",
        "results/figures/p8_overfitting_learning_curves.png",
        "results/figures/p8_generalization_gap_and_norms.png",
        "results/figures/p8_early_stopping_and_tradeoff.png",
    ]
    for rel in required:
        p = ROOT / rel
        assert p.exists(), f"Missing P8 artifact: {rel}"
        assert p.stat().st_size > 0, f"Empty P8 artifact: {rel}"
