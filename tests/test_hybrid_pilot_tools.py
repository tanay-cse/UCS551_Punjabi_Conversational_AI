"""Unit tests for Gate P1-A hybrid pilot infrastructure (schema v2, worksheets, rewrite prep, QA, blind)."""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

SRC_DC = Path(__file__).resolve().parents[1] / "src" / "data_collection"
sys.path.insert(0, str(SRC_DC))

from hybrid_provenance import (  # noqa: E402
    build_rewrite_requests,
    load_schema_v2,
    migrate_v1_row_to_v2,
    run_rewrite_backend,
)
from hybrid_worksheet_tools import (  # noqa: E402
    REVIEW_WORKSHEET_COLUMNS,
    assemble_v2_dataset,
    generate_empty_review_worksheet,
    generate_hybrid_worksheet,
)
from validate_hybrid_pilot import (  # noqa: E402
    prepare_hybrid_blind_subset,
    score_hybrid_blind_subset,
    validate_hybrid_pilot_csv,
)


def test_schema_v2_config() -> None:
    schema = load_schema_v2()
    assert schema["schema_version"] == "2.0.0"
    assert len(schema["required_columns"]) == 27
    assert schema["pilot_targets"]["human_utterances"] == 70
    assert schema["pilot_targets"]["ai_assisted_utterances"] == 80


def test_hybrid_worksheet_composition_and_balance(tmp_path: Path) -> None:
    ws = tmp_path / "pilot_hybrid_v2.csv"
    assert generate_hybrid_worksheet(ws) == 50
    with ws.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    modes = Counter(r["collection_mode"] for r in rows)
    assert modes == {"hybrid": 40, "fully_human": 10}
    rep_balance = Counter(r["human_base_representation"] for r in rows if r["collection_mode"] == "hybrid")
    assert sorted(rep_balance.values()) == [13, 13, 14]
    # Zero pre-filled utterances
    for r in rows:
        assert r["human_base_text"] == ""
        assert r["gurmukhi_text"] == ""
        assert r["romanized_text"] == ""
        assert r["code_mixed_text"] == ""


def test_end_to_end_hybrid_pipeline_and_qa(tmp_path: Path) -> None:
    ws = tmp_path / "ws.csv"
    rev_template = tmp_path / "rev_empty.csv"
    rev_filled = tmp_path / "rev_filled.csv"
    out_v2 = tmp_path / "pilot_v2.csv"

    generate_hybrid_worksheet(ws)
    generate_empty_review_worksheet(rev_template)
    with rev_template.open("r", encoding="utf-8-sig", newline="") as f:
        assert csv.DictReader(f).fieldnames == REVIEW_WORKSHEET_COLUMNS

    # Simulate human authoring in test fixture only
    with ws.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for i, r in enumerate(rows):
        if r["collection_mode"] == "hybrid":
            rep = r["human_base_representation"]
            if rep == "gurmukhi":
                r["human_base_text"] = f"ਦਾਖਲੇ ਲਈ ਤਾਰੀਖ {i} ਕੀ ਹੈ?"
            elif rep == "romanized":
                r["human_base_text"] = f"Daakhle layi tareekh {i} ki hai?"
            else:
                r["human_base_text"] = f"Admission layi last date {i} ki hai?"
        else:
            r["gurmukhi_text"] = f"ਪੂਰੀ ਮਨੁੱਖੀ ਪੁੱਛਗਿੱਛ {i} ਕੀ ਹੈ?"
            r["romanized_text"] = f"Puri manukhi puchhgich {i} ki hai?"
            r["code_mixed_text"] = f"Full human query {i} ki hai?"

    with ws.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    reqs = build_rewrite_requests(ws)
    assert len(reqs) == 80  # 40 hybrid groups x 2 missing reps; 0 for fully_human

    def mock_backend(req: dict[str, str]) -> str:
        t = req["target_representation"]
        g = req["group_id"]
        if t == "gurmukhi":
            return f"ਸਵਾਲ {g} ਦੀ ਜਾਣਕਾਰੀ ਕੀ ਹੈ?"
        if t == "romanized":
            return f"Sawal {g} di jaankari ki hai?"
        return f"Query {g} di information ki hai?"

    cands = run_rewrite_backend(reqs, mock_backend, "mock-local-model", "RUN_TEST_01")
    assert len(cands) == 80
    assert all(c["review_decision"] == "PENDING" for c in cands)

    # Simulate human review acceptance (some edited, some as-is)
    for idx, c in enumerate(cands):
        if idx % 4 == 0:
            c["review_decision"] = "ACCEPTED_WITH_EDITS"
            c["human_corrected_text"] = c["generated_candidate_text"]
        else:
            c["review_decision"] = "ACCEPTED"
        c["review_timestamp"] = "2026-12-21T02:00:00Z"

    with rev_filled.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=REVIEW_WORKSHEET_COLUMNS)
        w.writeheader()
        w.writerows(cands)

    assert assemble_v2_dataset(ws, rev_filled, out_v2) == 150
    report = validate_hybrid_pilot_csv(out_v2)
    assert report["total_rows"] == 150
    assert report["total_groups"] == 50
    assert report["hybrid_groups"] == 40
    assert report["fully_human_groups"] == 10
    assert report["authorship_distribution"] == {"human_independent": 70, "ai_assisted": 80}
    assert report["schema_errors"] == []
    assert report["provenance_errors"] == []
    assert report["group_composition_errors"] == []
    assert report["review_incomplete"] == []

    # Blind re-annotation hiding intent, rep, authorship, and sample_id
    blind_csv = tmp_path / "blind_v2.csv"
    key_json = tmp_path / "blind_v2_key.json"
    n_blind = prepare_hybrid_blind_subset(out_v2, blind_csv, key_json, per_slice=1, seed=42)
    assert n_blind == 30  # 5 intents x 3 reps x 2 authorship flags

    key = json.loads(key_json.read_text(encoding="utf-8"))
    with blind_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == ["blind_id", "text", "reannotated_intent", "reannotated_representation"]
        b_rows = list(reader)
    for b in b_rows:
        b["reannotated_intent"] = key[b["blind_id"]]["orig_intent"]
        b["reannotated_representation"] = key[b["blind_id"]]["orig_representation"]
    with blind_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["blind_id", "text", "reannotated_intent", "reannotated_representation"])
        w.writeheader()
        w.writerows(b_rows)

    scores = score_hybrid_blind_subset(key_json, blind_csv, cooling_off_hours=24.0)
    assert scores["intent_cohens_kappa"] == 1.0
    assert scores["representation_cohens_kappa"] == 1.0


def test_v1_to_v2_migration() -> None:
    v1_sample = {"sample_id": "S0001", "annotator_id": "researcher_01"}
    v2_sample = migrate_v1_row_to_v2(v1_sample)
    assert v2_sample["generation_method"] == "human_independent"
    assert v2_sample["ai_assisted"] == "False"
    assert v2_sample["human_review_status"] == "not_applicable"
