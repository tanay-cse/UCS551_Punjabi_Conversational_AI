"""Regression tests for versioned 7-criterion review worksheet v2 (PEND-P1B-01)."""

import csv
import sys
from pathlib import Path

SRC_DC = Path(__file__).resolve().parents[1] / "src" / "data_collection"
sys.path.insert(0, str(SRC_DC))

from hybrid_provenance import build_rewrite_requests, run_rewrite_backend  # noqa: E402
from hybrid_review_v2 import (  # noqa: E402
    REVIEW_WORKSHEET_COLUMNS_V2,
    SEVEN_REVIEW_CRITERIA,
    assemble_v2_dataset_strict,
    enrich_candidates_for_review_v2,
    generate_empty_review_worksheet_v2,
    validate_review_worksheet_v2,
)
from hybrid_worksheet_tools import generate_hybrid_worksheet  # noqa: E402
from validate_hybrid_pilot import validate_hybrid_pilot_csv  # noqa: E402


def test_review_v2_template_columns(tmp_path: Path) -> None:
    out = tmp_path / "hybrid_review_worksheet_v2.csv"
    generate_empty_review_worksheet_v2(out)
    with out.open("r", encoding="utf-8-sig", newline="") as f:
        cols = csv.DictReader(f).fieldnames
    assert cols == REVIEW_WORKSHEET_COLUMNS_V2
    assert len(cols) == 25
    for crit in SEVEN_REVIEW_CRITERIA:
        assert crit in cols


def test_review_v2_rejects_missing_new_criteria(tmp_path: Path) -> None:
    rev_csv = tmp_path / "rev_bad.csv"
    row = {c: "" for c in REVIEW_WORKSHEET_COLUMNS_V2}
    row.update(
        {
            "candidate_id": "CAND_001",
            "group_id": "G001",
            "generated_candidate_text": "Test rewrite",
            "meaning_preservation_ok": "True",
            "intent_preservation_ok": "True",
            "representation_ok": "True",
            "naturalness_ok": "True",
            # Leave the 3 new criteria blank/false
            "grammatical_acceptability_ok": "",
            "no_new_facts_ok": "False",
            "no_pii_ok": "True",
            "review_decision": "ACCEPTED",
        }
    )
    with rev_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=REVIEW_WORKSHEET_COLUMNS_V2)
        w.writeheader()
        w.writerows([row])

    report = validate_review_worksheet_v2(rev_csv)
    assert report["valid"] is False
    assert any("grammatical_acceptability_ok" in e for e in report["criteria_failures"])
    assert any("no_new_facts_ok" in e for e in report["criteria_failures"])


def test_review_v2_end_to_end_strict_assembly(tmp_path: Path) -> None:
    ws = tmp_path / "ws.csv"
    rev_csv = tmp_path / "rev_v2.csv"
    out_v2 = tmp_path / "pilot_v2.csv"

    generate_hybrid_worksheet(ws)
    with ws.open("r", encoding="utf-8-sig", newline="") as f:
        ws_rows = list(csv.DictReader(f))
    for i, r in enumerate(ws_rows):
        if r["collection_mode"] == "hybrid":
            rep = r["human_base_representation"]
            r["human_base_text"] = (
                f"ਦਾਖਲੇ ਲਈ ਤਾਰੀਖ {i} ਕੀ ਹੈ?" if rep == "gurmukhi"
                else f"Daakhle layi tareekh {i} ki hai?" if rep == "romanized"
                else f"Admission layi last date {i} ki hai?"
            )
        else:
            r["gurmukhi_text"] = f"ਪੂਰੀ ਮਨੁੱਖੀ ਪੁੱਛਗਿੱਛ {i} ਕੀ ਹੈ?"
            r["romanized_text"] = f"Puri manukhi puchhgich {i} ki hai?"
            r["code_mixed_text"] = f"Full human query {i} ki hai?"
    with ws.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ws_rows[0].keys()))
        w.writeheader()
        w.writerows(ws_rows)

    reqs = build_rewrite_requests(ws)

    def mock_backend(req: dict[str, str]) -> str:
        t, g = req["target_representation"], req["group_id"]
        if t == "gurmukhi":
            return f"ਸਵਾਲ {g} ਦੀ ਜਾਣਕਾਰੀ ਕੀ ਹੈ?"
        if t == "romanized":
            return f"Sawal {g} di jaankari ki hai?"
        return f"Query {g} di information ki hai?"

    cands_v1 = run_rewrite_backend(reqs, mock_backend, "mock-model", "RUN_REV_V2_TEST")
    cands_v2 = enrich_candidates_for_review_v2(cands_v1)
    for idx, c in enumerate(cands_v2):
        for crit in SEVEN_REVIEW_CRITERIA:
            c[crit] = "True"
        if idx % 5 == 0:
            c["review_decision"] = "ACCEPTED_WITH_EDITS"
            c["human_corrected_text"] = c["generated_candidate_text"]
        else:
            c["review_decision"] = "ACCEPTED"
        c["review_timestamp"] = "2026-12-22T23:45:00Z"

    with rev_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=REVIEW_WORKSHEET_COLUMNS_V2)
        w.writeheader()
        w.writerows(cands_v2)

    count, rev_report = assemble_v2_dataset_strict(ws, rev_csv, out_v2)
    assert count == 150
    assert rev_report["valid"] is True

    qa_report = validate_hybrid_pilot_csv(out_v2)
    assert qa_report["schema_errors"] == []
    assert qa_report["provenance_errors"] == []
    assert qa_report["review_incomplete"] == []
