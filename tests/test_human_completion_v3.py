"""Regression tests for 100% human-authored completion worksheet & validation v3."""

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "data_collection"))

from human_completion_v3 import (  # noqa: E402
    _extract_original_70,
    assemble_human_v2_dataset,
    generate_completion_worksheet_v3,
    validate_human_v2_dataset,
)

BASE_CSV = ROOT / "data" / "raw" / "pilot_hybrid_human_base_v1.csv"


def test_completion_worksheet_preserves_70_and_leaves_80_blank(tmp_path: Path) -> None:
    out = tmp_path / "pilot_human_completion_v3.csv"
    stats = generate_completion_worksheet_v3(BASE_CSV, out)

    assert stats["total_groups"] == 50
    assert stats["total_representation_fields"] == 150
    assert stats["prefilled_utterances"] == 70
    assert stats["remaining_blank_fields"] == 80
    assert stats["remaining_by_representation"] == {"gurmukhi": 26, "romanized": 27, "code_mixed": 27}

    orig_70 = _extract_original_70(BASE_CSV)
    with out.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 50
    for r in rows:
        gid = r["group_id"]
        assert r["effective_collection_mode"] == "fully_human_authored"
        for rep, col in [("gurmukhi", "gurmukhi_text"), ("romanized", "romanized_text"), ("code_mixed", "code_mixed_text")]:
            if (gid, rep) in orig_70:
                assert r[col] == orig_70[(gid, rep)]
            else:
                assert r[col] == ""


def test_incomplete_worksheet_refuses_assembly(tmp_path: Path) -> None:
    ws = tmp_path / "ws_incomplete.csv"
    out_v2 = tmp_path / "out.csv"
    generate_completion_worksheet_v3(BASE_CSV, ws)
    try:
        assemble_human_v2_dataset(ws, BASE_CSV, out_v2)
        raise AssertionError("Expected ValueError for incomplete worksheet")
    except ValueError as exc:
        assert "80 blank fields remain" in str(exc)


def test_complete_assembly_and_bad_provenance_rejection(tmp_path: Path) -> None:
    ws = tmp_path / "ws_full.csv"
    out_v2 = tmp_path / "pilot_human_v2.csv"
    generate_completion_worksheet_v3(BASE_CSV, ws)

    with ws.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for i, r in enumerate(rows):
        if not r["gurmukhi_text"].strip():
            r["gurmukhi_text"] = f"ਮਨੁੱਖੀ ਟੈਸਟ ਸਵਾਲ {i} ਕੀ ਹੈ?"
        if not r["romanized_text"].strip():
            r["romanized_text"] = f"Manukhi test sawal {i} ki hai?"
        if not r["code_mixed_text"].strip():
            r["code_mixed_text"] = f"Human test query {i} ki hai?"
    with ws.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    n = assemble_human_v2_dataset(ws, BASE_CSV, out_v2)
    assert n == 150
    rep = validate_human_v2_dataset(out_v2, original_base_csv=BASE_CSV)
    assert rep["valid"] is True
    assert rep["total_groups"] == 50
    assert rep["provenance_errors"] == []
    assert rep["original_70_drift"] == []
    assert rep["meaning_equivalence_status"] == "REQUIRES_HUMAN_REVIEW"

    # Inject invalid provenance (AI flag + fabricated model) and verify rejection
    with out_v2.open("r", encoding="utf-8", newline="") as f:
        v2_rows = list(csv.DictReader(f))
    v2_rows[0]["ai_assisted"] = "True"
    v2_rows[0]["is_self_authored"] = "False"
    v2_rows[0]["generation_method"] = "ai_rewrite_unedited"
    v2_rows[0]["generation_model"] = "fake-model"
    bad_csv = tmp_path / "pilot_bad_prov.csv"
    with bad_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(v2_rows[0].keys()))
        w.writeheader()
        w.writerows(v2_rows)

    bad_rep = validate_human_v2_dataset(bad_csv, original_base_csv=BASE_CSV)
    assert bad_rep["valid"] is False
    assert len(bad_rep["provenance_errors"]) >= 4
