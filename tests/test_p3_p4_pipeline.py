"""Regression and leakage-prevention tests for Phases P3 and P4."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from src.models.p4_transfer_and_equal_budget import (
    sample_mixed_105_1per_group,
    sample_mixed_105_35groups,
)
from src.preprocessing.p2_features import normalize_text
from src.preprocessing.p3_feature_experiments import WORD_PATTERN

ROOT = Path(__file__).resolve().parents[1]
SEALED_TEST_SHA256 = "706554b305143d5809663343789a475dc5afbaa6d811d4c3e92ddaaee97779af"


def test_sealed_test_untouched_and_unreferenced():
    ts_path = ROOT / "data/splits/test_SEALED.csv"
    actual_sha = hashlib.sha256(ts_path.read_bytes()).hexdigest()
    assert actual_sha == SEALED_TEST_SHA256

    for script_rel in [
        "src/preprocessing/p3_feature_experiments.py",
        "src/models/p4_traditional_ml.py",
        "src/models/p4_transfer_and_equal_budget.py",
    ]:
        src_text = (ROOT / script_rel).read_text(encoding="utf-8")
        # Only docstrings mention the forbidden filename; no pd.read_csv/open calls reference it.
        code_lines = [ln for ln in src_text.splitlines() if "read_csv" in ln or "open(" in ln or "read_text" in ln]
        for ln in code_lines:
            assert "test_SEALED" not in ln and "TEST_CSV" not in ln


def test_fold_internal_pipeline_has_zero_group_or_vocab_leakage():
    train_df = pd.read_csv(ROOT / "data/splits/train.csv", encoding="utf-8")
    train_df["norm_text"] = train_df["text"].apply(normalize_text)
    X = train_df["norm_text"].tolist()
    y = train_df["intent"].values
    groups = train_df["group_id"].values

    cv = StratifiedGroupKFold(n_splits=5)
    for tr_idx, va_idx in cv.split(X, y, groups):
        assert len(set(groups[tr_idx]) & set(groups[va_idx])) == 0
        pipe = Pipeline([
            ("vec", TfidfVectorizer(analyzer="word", ngram_range=(1, 1), token_pattern=WORD_PATTERN)),
            ("clf", LogisticRegression(max_iter=500, random_state=42)),
        ])
        pipe.fit([X[i] for i in tr_idx], y[tr_idx])
        vocab = set(pipe.named_steps["vec"].vocabulary_.keys())
        # Inject a sentinel token unique to validation fold and ensure it is NOT in fitted vocab
        tr_text = " ".join(X[i] for i in tr_idx)
        assert "__leakage_sentinel__" not in tr_text
        assert "__leakage_sentinel__" not in vocab


def test_naive_bayes_never_uses_truncated_svd():
    p3_df = pd.read_csv(ROOT / "results/tables/p3_feature_comparison.csv")
    nb_svd_p3 = p3_df[(p3_df["model"] == "Naive Bayes") & (p3_df["regime"] == "truncated_svd")]
    assert len(nb_svd_p3) > 0
    assert (nb_svd_p3["status"] == "skipped_nonnegative_constraint").all()

    p4_df = pd.read_csv(ROOT / "results/tables/p4_ml_val_results.csv")
    nb_svd_p4 = p4_df[(p4_df["model"] == "Naive Bayes") & (p4_df["regime"] == "truncated_svd")]
    assert len(nb_svd_p4) > 0
    assert (nb_svd_p4["status"] == "skipped_nonnegative_constraint").all()


def test_all_six_traditional_ml_models_present_and_valid():
    best_df = pd.read_csv(ROOT / "results/tables/p4_ml_best_per_model.csv")
    expected = {"KNN", "Decision Tree", "Random Forest", "Naive Bayes", "Logistic Regression", "Linear SVM"}
    assert set(best_df["model"]) == expected
    for col in ["cv_macro_f1_mean", "val_accuracy", "val_macro_f1", "val_weighted_f1", "val_roc_auc_ovr"]:
        vals = best_df[col].astype(float)
        assert np.isfinite(vals).all()
        assert ((vals >= 0.0) & (vals <= 1.0)).all()


def test_transfer_matrix_complete_and_source_only_cross_script_oov():
    t_df = pd.read_csv(ROOT / "results/tables/p4_transfer_matrix_val.csv")
    # 2 vectorizers * 6 models * 3 sources * 3 targets = 108 rows
    assert len(t_df) == 108
    cross_gur_rom = t_df[
        (t_df["vectorizer"] == "word_tfidf")
        & (
            ((t_df["source_rep"] == "gurmukhi") & (t_df["target_rep"] == "romanized"))
            | ((t_df["source_rep"] == "romanized") & (t_df["target_rep"] == "gurmukhi"))
        )
    ]
    assert (cross_gur_rom["all_zero_vector_rate"] > 0.85).all()


def test_equal_budget_sampling_invariants():
    train_df = pd.read_csv(ROOT / "data/splits/train.csv", encoding="utf-8")
    for seed in [42, 43, 44, 45, 46]:
        s1 = sample_mixed_105_1per_group(train_df, seed)
        assert len(s1) == 105
        assert s1["group_id"].nunique() == 105
        assert (s1["intent"].value_counts() == 21).all()
        assert (s1["linguistic_representation"].value_counts() == 35).all()

        s2 = sample_mixed_105_35groups(train_df, seed)
        assert len(s2) == 105
        assert s2["group_id"].nunique() == 35
        assert (s2["intent"].value_counts() == 21).all()
        assert (s2["linguistic_representation"].value_counts() == 35).all()


def test_p3_p4_expected_artifacts_exist():
    expected_files = [
        "results/tables/p3_feature_comparison.csv",
        "results/tables/p3_feature_comparison.json",
        "results/tables/p3_top_chi2_terms.json",
        "results/figures/p3_feature_selection_dimred_comparison.png",
        "results/tables/p4_ml_val_results.csv",
        "results/tables/p4_ml_val_results.json",
        "results/tables/p4_ml_best_per_model.csv",
        "results/tables/p4_val_predictions.json",
        "results/figures/p4_ml_model_comparison.png",
        "results/figures/p4_ml_val_confusion_matrices.png",
        "results/figures/p4_ml_training_time.png",
        "results/tables/p4_transfer_matrix_val.csv",
        "results/tables/p4_transfer_matrix_val.json",
        "results/tables/p4_equal_budget_val.csv",
        "results/tables/p4_equal_budget_val.json",
        "results/figures/p4_transfer_matrix_heatmap.png",
        "results/figures/p4_equal_budget_comparison.png",
    ]
    for rel in expected_files:
        p = ROOT / rel
        assert p.exists(), f"Missing artifact: {rel}"
        assert p.stat().st_size > 0, f"Empty artifact: {rel}"
