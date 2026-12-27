"""Verification, audit, and integrity tests for P10 final sealed-test evaluation."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SEALED_TEST_SHA256 = "706554b305143d5809663343789a475dc5afbaa6d811d4c3e92ddaaee97779af"


def test_sealed_test_preserved_unchanged_and_audited():
    ts = ROOT / "data/splits/test_SEALED.csv"
    assert hashlib.sha256(ts.read_bytes()).hexdigest() == SEALED_TEST_SHA256

    audit = json.loads((ROOT / "results/tables/p10_evaluation_audit.json").read_text(encoding="utf-8"))
    assert audit["test_sha256_verified"] == SEALED_TEST_SHA256
    assert audit["train_only_fit_verified"] is True
    assert audit["zero_group_overlap_verified"] is True
    assert audit["test_used_for_tuning"] is False
    assert audit["train_plus_val_refit"] is False
    assert audit["status"] == "OFFICIALLY_EVALUATED"
    assert audit["n_models_evaluated"] == 13


def test_analyzer_never_retrains_or_imports_models():
    src = (ROOT / "src/evaluation/p10_analyze_and_plot.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module)
    assert "src.models.scratch_dnn" not in mods
    assert "src.optimization.regularization" not in mods
    for ln in src.splitlines():
        if any(tok in ln for tok in ("read_csv", "open(", "read_text")):
            assert "test_SEALED" not in ln and "TEST_CSV" not in ln


def test_p10_predictions_metrics_and_consistency_valid():
    raw = json.loads((ROOT / "results/tables/p10_test_predictions_raw.json").read_text(encoding="utf-8"))
    assert len(raw["models"]) == 13
    for mid, mdata in raw["models"].items():
        for s in mdata["seeds"]:
            assert len(mdata["per_seed"][str(s)]["y_pred"]) == 66

    met = pd.read_csv(ROOT / "results/tables/p10_final_test_metrics.csv")
    assert len(met) == 13
    for col in ["accuracy_mean", "macro_f1_mean", "weighted_f1_mean", "roc_auc_ovr_mean"]:
        vals = met[col].astype(float)
        assert np.isfinite(vals).all() and ((vals >= 0.0) & (vals <= 1.0)).all()

    cons = pd.read_csv(ROOT / "results/tables/p10_semantic_consistency_test.csv")
    assert len(cons) == 6
    for _, r in cons.iterrows():
        assert r["n_groups"] == 22
        assert np.isclose(r["all_three_correct_rate"] + r["consistent_incorrect_rate"], r["overall_consistency_rate"], atol=1e-3)
        tot = r["all_three_correct_rate"] + r["consistent_incorrect_rate"] + r["partial_agreement_rate"] + r["all_disagree_rate"]
        assert np.isclose(tot, 1.0, atol=2e-3)


def test_p9_v2_and_p10_expected_artifacts_exist():
    required = [
        "results/figures/p9_efficiency_and_bootstrap_v2.png",
        "results/tables/p10_test_predictions_raw.json",
        "results/tables/p10_test_timing_and_sizes.json",
        "results/tables/p10_evaluation_audit.json",
        "results/tables/p10_test_transfer_and_budget.json",
        "results/tables/p10_final_test_metrics.csv",
        "results/tables/p10_classwise_report.csv",
        "results/tables/p10_val_vs_test_comparison.csv",
        "results/tables/p10_semantic_consistency_test.csv",
        "results/tables/p10_paired_bootstrap_test.json",
        "results/tables/p10_error_analysis_test.csv",
        "results/tables/p10_error_analysis_test.json",
        "results/tables/p10_test_transfer_summary.csv",
        "results/tables/p10_test_equal_budget_summary.csv",
        "results/figures/p10_ml_vs_dnn_test_comparison.png",
        "results/figures/p10_test_confusion_matrices.png",
        "results/figures/p10_test_roc_curves.png",
        "results/figures/p10_test_per_rep_and_consistency.png",
        "results/figures/p10_test_transfer_and_equal_budget.png",
        "results/figures/p10_test_bootstrap_and_efficiency.png",
    ]
    for rel in required:
        p = ROOT / rel
        assert p.exists(), f"Missing P10 artifact: {rel}"
        assert p.stat().st_size > 0, f"Empty P10 artifact: {rel}"
