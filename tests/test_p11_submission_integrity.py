"""P11 regression and submission-integrity tests.

Strictly read-only: verifies corrected v2 P10 figures, reconciliation audit,
compliance matrix, research report, executed nbformat 4 notebooks, submission ZIP
structure, and frozen file hashes without retraining or reopening test_SEALED.csv.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEST_SEALED_SHA = "706554b305143d5809663343789a475dc5afbaa6d811d4c3e92ddaaee97779af"
P0_README_SHA = "7b21e36e6fcafccd0510047e1e80138dce1ef82927a9f70a189f5c858a21c3b8"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def test_p11_corrected_v2_figures_and_preserved_v1() -> None:
    fig_dir = ROOT / "results/figures"
    for name in [
        "p10_test_confusion_matrices.png",
        "p10_test_confusion_matrices_v2.png",
        "p10_test_roc_curves.png",
        "p10_test_roc_curves_v2.png",
        "p10_test_bootstrap_and_efficiency.png",
        "p10_test_bootstrap_and_efficiency_v2.png",
    ]:
        p = fig_dir / name
        assert p.exists() and p.stat().st_size > 10_000, f"Missing or tiny figure: {name}"


def test_p11_reconciliation_audit() -> None:
    audit = json.loads((ROOT / "results/tables/p11_p10_reconciliation_audit.json").read_text(encoding="utf-8"))
    assert audit["test_sealed_csv_opened"] is False
    assert audit["models_retrained"] is False
    hr = audit["headline_rankings_verified"]
    assert hr["highest_overall_test_model"] == "ml_random_forest"
    assert hr["highest_principal_candidate"] == "ml_logistic_regression"
    assert hr["highest_scratch_dnn"] == "dnn_compact_mbgd_es"
    assert hr["all_paired_bootstrap_95ci_cross_zero"] is True
    ea = audit["error_analysis_denominator_reconciliation"]
    assert ea["total_model_utterance_slots"] == 396
    assert ea["n_utterances_misclassified_by_any_principal"] == 28
    assert ea["n_consensus_hard_ge4_wrong"] == 25


def test_p11_report_and_compliance_matrix() -> None:
    report_md = (ROOT / "report/UCS551_Punjabi_Intent_Research_Report.md").read_text(encoding="utf-8")
    report_html = (ROOT / "report/UCS551_Punjabi_Intent_Research_Report.html").read_text(encoding="utf-8")
    matrix = (ROOT / "docs/p11_assignment_compliance_matrix.md").read_text(encoding="utf-8")

    for forbidden in ["80k–150k", "80k-150k", "85%–96%", "85%-96%"]:
        assert forbidden not in report_md, f"Unverified literature claim leaked into report: {forbidden}"

    for token in ["ml_random_forest", "ml_logistic_regression", "dnn_compact_mbgd_es", "PunjabiSafetyBench", "MASSIVE", "MuRIL"]:
        assert token in report_md, f"Missing expected report content: {token}"

    assert "<html" in report_html.lower() and len(report_html) > 20_000
    assert "Task 1" in matrix and "Task 9" in matrix and "Complete" in matrix


def test_p11_notebooks_valid_executed_and_nb04_read_only() -> None:
    nb_dir = ROOT / "notebooks"
    expected = [
        "01_preprocessing_eda.ipynb",
        "02_ml_baselines.ipynb",
        "03_dnn_experiments.ipynb",
        "04_final_evaluation_and_novelty.ipynb",
    ]
    for name in expected:
        nb = json.loads((nb_dir / name).read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        assert len(code_cells) >= 4
        assert all(c["execution_count"] is not None for c in code_cells), f"Un-executed code cell in {name}"

    nb04_code = "\n".join(
        "".join(c["source"])
        for c in json.loads((nb_dir / "04_final_evaluation_and_novelty.ipynb").read_text(encoding="utf-8"))["cells"]
        if c["cell_type"] == "code"
    )
    assert "test_SEALED.csv" not in nb04_code
    assert "p10_run_sealed_test_eval" not in nb04_code


def test_p11_submission_zip_integrity() -> None:
    zip_path = ROOT / "submission/UCS551_Punjabi_Conversational_AI_Submission.zip"
    assert zip_path.exists() and zip_path.stat().st_size > 100_000
    with zipfile.ZipFile(zip_path, "r") as zf:
        assert zf.testzip() is None
        names = zf.namelist()
        for bad in [".venv/", ".git/", "__pycache__/", ".pytest_cache/", "AI_DRAFT_NOT_APPROVED"]:
            assert not any(bad in n for n in names), f"Forbidden ZIP member matching {bad}"
        prefix = "UCS551_Punjabi_Conversational_AI_Submission/"
        assert f"{prefix}README.md" in names
        assert f"{prefix}requirements.txt" in names
        for req_dir in ["data/raw/", "data/processed/", "data/splits/", "src/data_collection/", "src/optimization/", "notebooks/", "results/tables/", "results/figures/", "report/"]:
            assert any(n.startswith(prefix + req_dir) for n in names), f"Missing {req_dir} in ZIP"


def test_p11_frozen_sealed_test_and_p0_readme_hashes() -> None:
    assert _sha256(ROOT / "data/splits/test_SEALED.csv") == TEST_SEALED_SHA
    assert _sha256(ROOT / "README.md") == P0_README_SHA
