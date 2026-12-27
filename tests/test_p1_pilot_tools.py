"""Unit tests for P1 pilot preparation tools (schema, template, QA screening, blind scoring)."""

import csv
import sys
from pathlib import Path

SRC_DC = Path(__file__).resolve().parents[1] / "src" / "data_collection"
sys.path.insert(0, str(SRC_DC))

from generate_pilot_template import build_pilot_rows, write_template  # noqa: E402
from schema import REQUIRED_COLUMNS, normalize_for_screening  # noqa: E402
from validate_pilot import (  # noqa: E402
    prepare_blind_subset,
    run_qa_screening,
    score_blind_subset,
    screen_representation,
)
from worksheet_tools import convert_worksheet_to_schema, generate_worksheet  # noqa: E402


def test_template_structure(tmp_path: Path) -> None:
    out = tmp_path / "pilot_template.csv"
    count = write_template(out)
    assert count == 150
    with out.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == REQUIRED_COLUMNS
        rows = list(reader)
    assert len(rows) == 150
    assert all(r["text"] == "" for r in rows)
    assert len({r["group_id"] for r in rows}) == 50


def test_protected_acronyms_do_not_trigger_code_mixed() -> None:
    raw = "B.Tech vich CGPA te NOC da ki hisaab hai?"
    norm = normalize_for_screening(raw)
    assert "btech" in norm
    assert raw == "B.Tech vich CGPA te NOC da ki hisaab hai?"
    flags = screen_representation(raw, "romanized")
    assert flags == []


def test_qa_screening_flags_gurmukhi_with_latin() -> None:
    flags = screen_representation("ਬੀ.ਟੈਕ admission ਕਦੋਂ ਹੈ?", "gurmukhi")
    assert any("gurmukhi_contains_latin" in fl for fl in flags)


def test_blind_prepare_and_score(tmp_path: Path) -> None:
    pilot_csv = tmp_path / "pilot.csv"
    rows = build_pilot_rows()
    for i, r in enumerate(rows):
        if r["linguistic_representation"] == "gurmukhi":
            r["text"] = f"ਦਾਖਲੇ ਲਈ ਤਾਰੀਖ {i} ਕੀ ਹੈ?"
        elif r["linguistic_representation"] == "romanized":
            r["text"] = f"Daakhle layi tareekh {i} ki hai?"
        else:
            r["text"] = f"Admission layi last date {i} ki hai?"
        r["annotation_status"] = "pilot_authored"

    with pilot_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=REQUIRED_COLUMNS)
        w.writeheader()
        w.writerows(rows)

    report = run_qa_screening(pilot_csv)
    assert report["total_rows"] == 150
    assert report["schema_errors"] == []
    assert report["incomplete_groups"] == []
    assert report["meaning_equivalence_status"] == "REQUIRES_HUMAN_REVIEW"

    blind_csv = tmp_path / "blind.csv"
    key_json = tmp_path / "blind_key.json"
    n_blind = prepare_blind_subset(pilot_csv, blind_csv, key_json, per_slice=2, seed=42)
    assert n_blind == 30

    import json

    key = json.loads(key_json.read_text(encoding="utf-8"))
    with blind_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == ["blind_id", "text", "reannotated_intent", "reannotated_representation"]
        blind_rows = list(reader)
    for b in blind_rows:
        assert b["blind_id"].startswith("BLIND_")
        b["reannotated_intent"] = key[b["blind_id"]]["orig_intent"]
        b["reannotated_representation"] = key[b["blind_id"]]["orig_representation"]
    with blind_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["blind_id", "text", "reannotated_intent", "reannotated_representation"],
        )
        w.writeheader()
        w.writerows(blind_rows)

    scores = score_blind_subset(key_json, blind_csv, cooling_off_hours=24.0)
    assert scores["assessment_type"] == "intra_annotator_consistency"
    assert scores["intent_cohens_kappa"] == 1.0
    assert scores["representation_cohens_kappa"] == 1.0


def test_worksheet_generate_and_convert(tmp_path: Path) -> None:
    ws_csv = tmp_path / "ws.csv"
    out_csv = tmp_path / "converted.csv"
    assert generate_worksheet(ws_csv) == 50
    with ws_csv.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 50
    assert all(r["gurmukhi_text"] == "" and r["romanized_text"] == "" and r["code_mixed_text"] == "" for r in rows)
    rows[0]["gurmukhi_text"] = "ਬੀ.ਟੈਕ ਵਿੱਚ ਦਾਖਲੇ ਲਈ ਯੋਗਤਾ ਕੀ ਹੈ?"
    rows[0]["romanized_text"] = "B.Tech vich daakhle layi yogta ki hai?"
    rows[0]["code_mixed_text"] = "B.Tech admission layi eligibility ki hai?"
    rows[0]["source_basis"] = "official_source_inspiration"
    rows[0]["source_reference"] = "https://admissions.puchd.ac.in/"
    with ws_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    assert convert_worksheet_to_schema(ws_csv, out_csv) == 150
    with out_csv.open("r", encoding="utf-8", newline="") as f:
        conv = list(csv.DictReader(f))
    assert conv[0]["text"] == "ਬੀ.ਟੈਕ ਵਿੱਚ ਦਾਖਲੇ ਲਈ ਯੋਗਤਾ ਕੀ ਹੈ?"
    assert conv[0]["source_type"] == "human_self_authored_elicited"
    assert conv[0]["is_self_authored"] == "True"
    assert conv[0]["annotation_status"] == "pilot_authored"
    assert conv[3]["annotation_status"] == "draft"


def test_exact_dup_conflict_and_cross_family_leakage(tmp_path: Path) -> None:
    pilot_csv = tmp_path / "dup.csv"
    rows = build_pilot_rows()
    for i, r in enumerate(rows):
        if r["linguistic_representation"] == "gurmukhi":
            r["text"] = f"ਦਾਖਲੇ ਲਈ ਤਾਰੀਖ {i} ਕੀ ਹੈ?"
        elif r["linguistic_representation"] == "romanized":
            r["text"] = f"Daakhle layi tareekh {i} ki hai?"
        else:
            r["text"] = f"Admission layi last date {i} ki hai?"
    # Inject identical text across two different intents/families
    rows[0]["text"] = "ਇੱਕੋ ਜਿਹਾ ਸਵਾਲ ਟੈਸਟ?"
    rows[30]["text"] = "ਇੱਕੋ ਜਿਹਾ ਸਵਾਲ ਟੈਸਟ?"
    with pilot_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=REQUIRED_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    report = run_qa_screening(pilot_csv)
    assert len(report["exact_duplicate_intent_conflicts"]) == 1
    assert any(nd["cross_family_leakage_risk"] for nd in report["near_duplicates"])
