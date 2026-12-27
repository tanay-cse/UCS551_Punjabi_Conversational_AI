"""Verification, leakage, coverage, and integrity tests for P7 hyperparameter tuning."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SEALED_TEST_SHA256 = "706554b305143d5809663343789a475dc5afbaa6d811d4c3e92ddaaee97779af"


def test_p7_no_dl_frameworks_and_sealed_test_untouched():
    ts = ROOT / "data/splits/test_SEALED.csv"
    assert hashlib.sha256(ts.read_bytes()).hexdigest() == SEALED_TEST_SHA256

    forbidden = {"torch", "tensorflow", "keras", "jax", "autograd"}
    for rel in [
        "src/optimization/p6_regenerate_plots_v2.py",
        "src/optimization/p7_hyperparameter_tuning.py",
    ]:
        src = (ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src)
        found = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                found.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                found.add(node.module.split(".")[0])
        assert found.isdisjoint(forbidden), f"Forbidden import in {rel}: {found & forbidden}"
        assert "MLPClassifier" not in src
        for ln in src.splitlines():
            if any(tok in ln for tok in ("read_csv", "open(", "read_text")):
                assert "test_SEALED" not in ln and "TEST_CSV" not in ln


def test_p7_protocol_flags_and_coverage():
    summary = json.loads((ROOT / "results/tables/p7_tuning_summary.json").read_text(encoding="utf-8"))
    assert summary["sealed_test_touched"] is False
    assert summary["val_touched_during_cv_selection"] is False
    assert summary["regularization_disabled"] is True
    assert summary["early_stopping_disabled"] is True

    s1 = pd.read_csv(ROOT / "results/tables/p7_stage1_activation_init.csv")
    assert len(s1) == 12
    assert set(s1["activation"]) == {"sigmoid", "tanh", "relu", "leaky_relu"}
    assert set(s1["init"]) == {"random", "xavier", "he"}

    s2 = pd.read_csv(ROOT / "results/tables/p7_stage2_optimizer_lr.csv")
    assert len(s2) == 15
    assert set(s2["opt_type"]) == {"minibatch_gd", "adam", "rmsprop", "momentum"}

    s3 = pd.read_csv(ROOT / "results/tables/p7_stage3_architecture.csv")
    assert len(s3) == 9
    assert set(s3["n_hidden_layers"]) == {1, 2, 3, 4}

    s4 = pd.read_csv(ROOT / "results/tables/p7_stage4_batch_epoch.csv")
    assert len(s4) == 16
    assert set(s4["batch_size"]) == {16, 32, 64, 128}
    assert set(s4["epoch_ckpt"]) == {50, 100, 150, 200}

    fin_seed = pd.read_csv(ROOT / "results/tables/p7_finalists_per_seed.csv")
    assert len(fin_seed) == 20
    assert set(fin_seed["seed"]) == {42, 43, 44, 45, 46}


def test_p6_v2_and_p7_expected_artifacts_exist():
    required = [
        "results/figures/p6_optimizer_convergence_v2.png",
        "results/figures/p6_optimizer_efficiency_v2.png",
        "results/tables/p7_stage1_activation_init.csv",
        "results/tables/p7_stage2_optimizer_lr.csv",
        "results/tables/p7_stage3_architecture.csv",
        "results/tables/p7_stage4_batch_epoch.csv",
        "results/tables/p7_finalists_summary.csv",
        "results/tables/p7_finalists_per_seed.csv",
        "results/tables/p7_tuning_summary.json",
        "results/figures/p7_activation_init_heatmap.png",
        "results/figures/p7_lr_optimizer_comparison.png",
        "results/figures/p7_architecture_batch_epoch.png",
        "results/figures/p7_finalists_comparison.png",
    ]
    for rel in required:
        p = ROOT / rel
        assert p.exists(), f"Missing P7 artifact: {rel}"
        assert p.stat().st_size > 0, f"Empty P7 artifact: {rel}"
