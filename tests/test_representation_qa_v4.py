"""Regression tests for representation_qa_v4 (adds PPO to protected acronyms)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "data_collection"))

from representation_qa_v4 import PROTECTED_ACRONYMS_V4, screen_representation_v4  # noqa: E402


def test_ppo_allowed_in_gurmukhi() -> None:
    assert "ppo" in PROTECTED_ACRONYMS_V4
    s = "ਕੀ ਇੰਟਰਨਸ਼ਿਪ ਤੋਂ ਮਿਲਿਆ ਪ੍ਰੀ-ਪਲੇਸਮੈਂਟ ਆਫ਼ਰ (PPO) ਅੱਗੇ ਦੀਆਂ ਡਰਾਈਵਾਂ 'ਤੇ ਅਸਰ ਪਾਉਂਦਾ ਹੈ?"
    assert screen_representation_v4(s, "gurmukhi") == []


def test_non_acronym_latin_still_flagged_in_gurmukhi() -> None:
    s = "ਕੀ placement ਲਈ ਅਰਜ਼ੀ ਦੇਣੀ ਪਵੇਗੀ?"
    assert any("gurmukhi_contains_non_acronym_latin" in f for f in screen_representation_v4(s, "gurmukhi"))


def test_danda_and_devanagari_checks_preserved() -> None:
    assert screen_representation_v4("ਦਾਖ਼ਲਾ ਫਾਰਮ ਭਰਨਾ ਹੈ।", "gurmukhi") == []
    assert any("devanagari_contamination" in f for f in screen_representation_v4("ਅੱडਮੀਸ਼ਨ ਲਈ", "gurmukhi"))
