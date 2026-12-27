"""Versioned QA extension v3 (T5 — preserves representation_qa_v2.py & validate_pilot.py).

Fixes the false-positive Devanagari flag on shared Indic punctuation:
  - Danda: U+0964 ('।')
  - Double Danda: U+0965 ('॥')
while keeping Devanagari letter/digit contamination checks and all unrelated
script checks strictly enforced.
"""

import re

from representation_qa_v2 import (
    AMBIGUOUS_EN_PA_HOMOGRAPHS,
    ENGLISH_FUNCTION_WORDS,
    EXPANDED_PUNJABI_MARKERS,
    GURMUKHI_RE,
    HINDI_BIGRAMS,
    INSTITUTION_ENTITIES,
    STRONG_HINDI_TOKENS,
    UNRELATED_SCRIPT_RE,
    _extract_numbers,
    _norm_compare,
)
from schema import PROTECTED_ACRONYMS, normalize_for_screening

# Shared Indic punctuation (valid in Gurmukhi, Devanagari, Bengali, etc.)
SHARED_INDIC_PUNCTUATION = {"\u0964", "\u0965"}
# Devanagari block excluding shared danda (U+0964) and double danda (U+0965)
DEVANAGARI_NON_PUNCT_RE = re.compile(r"[\u0900-\u0963\u0966-\u097F]")


def screen_representation_v3(
    text: str,
    declared_rep: str,
    source_text: str | None = None,
) -> list[str]:
    """Screen text with danda/double-danda exempted from Devanagari contamination."""
    flags: list[str] = []
    if not text or not text.strip():
        return ["empty_text"]

    # 1. Devanagari contamination (excluding shared danda/double-danda punctuation)
    dev_hits = DEVANAGARI_NON_PUNCT_RE.findall(text)
    if dev_hits:
        flags.append(f"devanagari_contamination({len(dev_hits)})")

    # 2. Unrelated scripts (strictly preserved)
    unrel_hits = UNRELATED_SCRIPT_RE.findall(text)
    if unrel_hits:
        flags.append(f"unrelated_script_chars({len(unrel_hits)})")

    # 5. Exact source-query copying
    if source_text and _norm_compare(text) == _norm_compare(source_text):
        flags.append("exact_source_copy")

    # 7. Unexpected factual additions
    if source_text:
        src_toks = set(normalize_for_screening(source_text).split())
        txt_toks = set(normalize_for_screening(text).split())
        new_inst = sorted((txt_toks & INSTITUTION_ENTITIES) - src_toks)
        if new_inst:
            flags.append(f"unexpected_institution_addition({','.join(new_inst)})")
        new_nums = sorted(_extract_numbers(text) - _extract_numbers(source_text))
        if new_nums:
            flags.append(f"unexpected_numeric_addition({','.join(new_nums)})")

    gurmukhi_chars = len(GURMUKHI_RE.findall(text))
    non_space_non_punct = len(
        [ch for ch in re.findall(r"[^\s\W_]", text) if ch not in SHARED_INDIC_PUNCTUATION]
    )

    norm_full = normalize_for_screening(text)
    if declared_rep == "gurmukhi":
        non_protected_latin = [
            t for t in re.findall(r"[A-Za-z]+", norm_full)
            if t.lower() not in PROTECTED_ACRONYMS and t.lower() != "course_code"
        ]
        if non_protected_latin:
            flags.append(f"gurmukhi_contains_non_acronym_latin({len(non_protected_latin)})")
        ratio = gurmukhi_chars / max(non_space_non_punct, 1)
        if ratio < 0.70:
            flags.append(f"gurmukhi_low_ratio({ratio:.2f})")
        return flags

    if gurmukhi_chars > 0:
        flags.append(f"{declared_rep}_contains_gurmukhi({gurmukhi_chars})")

    tokens = [t for t in norm_full.split() if t != "<course_code>" and not t.isdigit()]
    non_protected = [t for t in tokens if t not in PROTECTED_ACRONYMS]
    punjabi_hits = [t for t in non_protected if t in EXPANDED_PUNJABI_MARKERS]
    unambiguous_punjabi_hits = [t for t in punjabi_hits if t not in AMBIGUOUS_EN_PA_HOMOGRAPHS]
    eng_func_hits = [t for t in non_protected if t in ENGLISH_FUNCTION_WORDS]
    hindi_hits = [t for t in non_protected if t in STRONG_HINDI_TOKENS]
    bigram_str = " " + " ".join(tokens) + " "
    hindi_bigram_hits = [bg for bg in HINDI_BIGRAMS if f" {bg} " in bigram_str]

    if len(hindi_hits) >= 2 or (len(hindi_hits) >= 1 and hindi_bigram_hits):
        flags.append(f"potential_hindi_drift(tokens={','.join(sorted(set(hindi_hits)))})")

    eng_ratio = len(eng_func_hits) / max(len(non_protected), 1)
    if len(unambiguous_punjabi_hits) == 0 and (len(eng_func_hits) >= 3 or eng_ratio >= 0.30):
        flags.append(f"potential_pure_english(eng_func={len(eng_func_hits)},punjabi=0)")

    if declared_rep == "romanized":
        if len(unambiguous_punjabi_hits) < 2:
            flags.append(f"romanized_missing_punjabi_indicators({len(unambiguous_punjabi_hits)})")
    elif declared_rep == "code_mixed":
        if len(unambiguous_punjabi_hits) < 2:
            flags.append(f"code_mixed_few_punjabi_tokens({len(unambiguous_punjabi_hits)})")
        non_punjabi = [t for t in non_protected if t not in EXPANDED_PUNJABI_MARKERS]
        if len(non_punjabi) < 1:
            flags.append("code_mixed_no_english_content_candidate")

    return flags
