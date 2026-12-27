"""Regression tests for representation_qa_v2 using previously failed Qwen3-4B outputs as diagnostic fixtures."""

import csv
import sys
from pathlib import Path

SRC_DC = Path(__file__).resolve().parents[1] / "src" / "data_collection"
sys.path.insert(0, str(SRC_DC))

from representation_qa_v2 import screen_representation_v2  # noqa: E402


def test_catches_all_previously_missed_qwen3_4b_failures() -> None:
    trial_csv = Path(__file__).resolve().parents[1] / "results" / "trials" / "p1b_qwen3_4b_trial_v1.csv"
    with trial_csv.open("r", encoding="utf-8-sig", newline="") as f:
        rows = {r["candidate_id"]: r for r in csv.DictReader(f)}

    # CAND_Q3T01: Pure English output for romanized
    f1 = screen_representation_v2(
        rows["CAND_Q3T01"]["generated_candidate_text"],
        "romanized",
        source_text=rows["CAND_Q3T01"]["human_base_text"],
    )
    assert any("potential_pure_english" in x for x in f1)

    # CAND_Q3T02: Hindi drift + hallucinated 'Punjab'
    f2 = screen_representation_v2(
        rows["CAND_Q3T02"]["generated_candidate_text"],
        "code_mixed",
        source_text=rows["CAND_Q3T02"]["human_base_text"],
    )
    assert any("potential_hindi_drift" in x for x in f2)
    assert any("unexpected_institution_addition(punjab)" in x for x in f2)

    # CAND_Q3T03: Devanagari character contamination inside Gurmukhi
    f3 = screen_representation_v2(
        rows["CAND_Q3T03"]["generated_candidate_text"],
        "gurmukhi",
        source_text=rows["CAND_Q3T03"]["human_base_text"],
    )
    assert any("devanagari_contamination" in x for x in f3)

    # CAND_Q3T04: Exact copy of human-authored source text
    f4 = screen_representation_v2(
        rows["CAND_Q3T04"]["generated_candidate_text"],
        "code_mixed",
        source_text=rows["CAND_Q3T04"]["human_base_text"],
    )
    assert "exact_source_copy" in f4

    # CAND_Q3T06: Pure English output for romanized
    f6 = screen_representation_v2(
        rows["CAND_Q3T06"]["generated_candidate_text"],
        "romanized",
        source_text=rows["CAND_Q3T06"]["human_base_text"],
    )
    assert any("potential_pure_english" in x for x in f6)


def test_unrelated_script_and_protected_acronyms() -> None:
    # Unrelated Arabic script
    f_ar = screen_representation_v2("سلام admission ki hai?", "code_mixed")
    assert any("unrelated_script_chars" in x for x in f_ar)

    # Protected acronyms in Gurmukhi and Romanized must pass cleanly
    f_gur = screen_representation_v2("ਕੀ NOC ਲਈ ਅਰਜ਼ੀ ਦੇਣੀ ਪਵੇਗੀ?", "gurmukhi")
    assert f_gur == []
    f_rom = screen_representation_v2("Ki CGPA te NOC layi benti karni pavegi?", "romanized")
    assert f_rom == []
