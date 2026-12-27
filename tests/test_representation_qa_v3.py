"""Regression tests for representation_qa_v3 (danda/double-danda fix + strict Devanagari checks)."""

import sys
from pathlib import Path

SRC_DC = Path(__file__).resolve().parents[1] / "src" / "data_collection"
sys.path.insert(0, str(SRC_DC))

from representation_qa_v3 import screen_representation_v3  # noqa: E402


def test_gurmukhi_danda_and_double_danda_pass() -> None:
    s1 = "ਮੈਂ ਹੋਸਟਲ ਜਾਂ ਮੈੱਸ ਦੀ ਅਣਵਰਤੀ ਫ਼ੀਸ ਵਾਪਸ ਲੈਣ ਲਈ ਅਰਜ਼ੀ ਦਿੱਤੀ ਸੀ। ਇਸ ਬਾਰੇ ਮੈਂ ਕੀ ਕਰਾਂ?"
    s2 = "ਦਾਖ਼ਲੇ ਦੀ ਤਾਰੀਖ ਆ ਗਈ ਹੈ॥ ਕਿਰਪਾ ਕਰਕੇ ਦੱਸੋ।"
    assert screen_representation_v3(s1, "gurmukhi") == []
    assert screen_representation_v3(s2, "gurmukhi") == []


def test_actual_devanagari_still_flagged() -> None:
    s_bad = "ਕਿ ਇੰਟਰਨਸ ਏਕਸਾਮ ਵਿਚ ਮੇਰਾ ਇਹ ਸਕੋਰ ਅੱडਮੀਸ਼ਨ ਲਈ ਕਿਹੜਾ ਹੈ?"
    fl = screen_representation_v3(s_bad, "gurmukhi")
    assert any("devanagari_contamination" in x for x in fl)


def test_unrelated_script_and_protected_acronyms_preserved() -> None:
    assert any("unrelated_script_chars" in x for x in screen_representation_v3("سلام admission ki hai?", "code_mixed"))
    assert screen_representation_v3("ਆਫ਼-ਕੈਂਪਸ ਨੌਕਰੀ ਜਾਂ ਇੰਟਰਨਸ਼ਿਪ ਲਈ ਐਨ.ਓ.ਸੀ. (NOC) ਕਿਵੇਂ ਮਿਲੇਗੀ?", "gurmukhi") == []
    assert screen_representation_v3("Ki CGPA te NOC layi benti karni pavegi?", "romanized") == []


def test_previous_checks_remain_operational() -> None:
    f_en = screen_representation_v3("For admission to this university degree what is required?", "romanized")
    assert any("potential_pure_english" in x for x in f_en)
    f_hi = screen_representation_v3("University degree ke liye apply aur kitne percentage chahiye?", "code_mixed")
    assert any("potential_hindi_drift" in x for x in f_hi)
    f_copy = screen_representation_v3("Same text", "code_mixed", source_text="Same text")
    assert "exact_source_copy" in f_copy
