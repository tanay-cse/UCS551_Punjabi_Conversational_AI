"""Verification, leakage, arithmetic, and integrity tests for Phase P9."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SEALED_TEST_SHA256 = "706554b305143d5809663343789a475dc5afbaa6d811d4c3e92ddaaee97779af"


def test_p9_never_reads_sealed_test_and_hash_unchanged():
    ts = ROOT / "data/splits/test_SEALED.csv"
    assert hashlib.sha256(ts.read_bytes()).hexdigest() == SEALED_TEST_SHA256
    src = (ROOT / "src/evaluation/p9_novelty_and_selection.py").read_text(encoding="utf-8")
    for ln in src.splitlines():
        if any(tok in ln for tok in ("read_csv", "open(", "read_text")):
            assert "test_SEALED" not in ln and "TEST_CSV" not in ln


def test_p9_transfer_source_only_and_clamped_dims():
    df = pd.read_csv(ROOT / "results/tables/p9_dnn_transfer_matrix_val.csv")
    # 2 vecs * 3 DNNs * 3 src * 3 tgt = 54 rows
    assert len(df) == 54
    assert (df["effective_feature_dim"] <= 2000).all()
    cross_gr = df[
        ((df["source_rep"] == "gurmukhi") & (df["target_rep"] == "romanized"))
        | ((df["source_rep"] == "romanized") & (df["target_rep"] == "gurmukhi"))
    ]
    assert (cross_gr["all_zero_vector_rate"] > 0.85).all()


def test_p9_equal_budget_and_consistency_arithmetic():
    eq = pd.read_csv(ROOT / "results/tables/p9_dnn_equal_budget_val.csv")
    assert len(eq) == 18  # 2 vecs * 3 regimes * 3 DNNs
    assert (eq[eq["regime"] != "mixed_315_all"]["n_utterances"] == 105).all()

    cons = pd.read_csv(ROOT / "results/tables/p9_semantic_consistency_val.csv")
    assert len(cons) == 6
    for _, r in cons.iterrows():
        assert np.isclose(r["all_three_correct_rate"] + r["consistent_incorrect_rate"], r["overall_consistency_rate"], atol=1e-3)
        total = r["all_three_correct_rate"] + r["consistent_incorrect_rate"] + r["partial_agreement_rate"] + r["all_disagree_rate"]
        assert np.isclose(total, 1.0, atol=2e-3)


def test_p10_protocol_frozen_and_artifacts_exist():
    proto = json.loads((ROOT / "configs/p10_frozen_evaluation_protocol.json").read_text(encoding="utf-8"))
    assert proto["sealed_test_opened_in_p9"] is False
    assert proto["expected_test_sha256"] == SEALED_TEST_SHA256
    assert len(proto["principal_candidates"]) == 6

    required = [
        "results/tables/p9_dnn_transfer_matrix_val.csv",
        "results/tables/p9_transfer_ml_vs_dnn.csv",
        "results/tables/p9_dnn_equal_budget_val.csv",
        "results/tables/p9_equal_budget_ml_vs_dnn.csv",
        "results/tables/p9_semantic_consistency_val.csv",
        "results/tables/p9_semantic_consistency_per_intent.csv",
        "results/tables/p9_comparative_efficiency_and_bootstrap.csv",
        "results/tables/p9_comparative_efficiency_and_bootstrap.json",
        "results/figures/p9_dnn_transfer_heatmaps.png",
        "results/figures/p9_equal_budget_ml_vs_dnn.png",
        "results/figures/p9_semantic_consistency.png",
        "results/figures/p9_efficiency_and_bootstrap.png",
        "configs/p10_frozen_evaluation_protocol.json",
    ]
    for rel in required:
        p = ROOT / rel
        assert p.exists(), f"Missing P9 artifact: {rel}"
        assert p.stat().st_size > 0, f"Empty P9 artifact: {rel}"
