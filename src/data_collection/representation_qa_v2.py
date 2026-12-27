"""Versioned extension of representation QA screening (Task 4, preserves validate_pilot.py).

Heuristics act strictly as screening flags for human review — never definitive
linguistic judgments or silent relabelers.
"""

import re

from schema import PROTECTED_ACRONYMS, PUNJABI_FUNCTION_WORDS, normalize_for_screening

GURMUKHI_RE = re.compile(r"[\u0A00-\u0A7F]")
DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
LATIN_RE = re.compile(r"[A-Za-z]")
# Unrelated scripts (Arabic/Perso-Arabic, Bengali, Gujarati, Tamil, Telugu, CJK, Cyrillic, etc.)
UNRELATED_SCRIPT_RE = re.compile(
    r"[\u0600-\u06FF\u0750-\u077F\u0980-\u09FF\u0A80-\u0DFF\u0400-\u04FF\u4E00-\u9FFF]"
)

EXPANDED_PUNJABI_MARKERS = PUNJABI_FUNCTION_WORDS | {
    "kiwen", "kiven", "kive", "ta", "taan", "tan", "ho", "par", "nahi", "nhi",
    "hun", "kehdiyan", "kehde", "kehda", "han", "haan", "haanji", "si", "san",
    "waaste", "vaaste", "rahi", "raahi", "dakhla", "daakhla", "tareekh",
    "tarikh", "karwaun", "karwayiye", "kariye", "laiye", "karaan", "sakde",
    "hove", "reha", "baad", "pehlan", "aje", "takk", "ihnu", "eh",
    "mera", "mere", "meri", "aapna", "apna", "kise", "benti", "niyam", "waapsi",
    "wapas", "kamre", "kamra", "vidyarthi", "arzi", "ank", "yogta", "kafi",
    "di", "da", "de", "vich", "layi", "ton", "ki", "hai",
}

STRONG_HINDI_TOKENS = {
    "liye", "chahiye", "aur", "kya", "kaise", "kahan", "mein", "hain",
    "kamse", "kitne", "kitna", "kitni", "hota", "hoti", "sakte", "sakti",
    "karnay", "krna", "bataye", "bataiye", "kripya", "chahie",
}
HINDI_BIGRAMS = {"ke liye", "kamse kam", "kya hai", "hai kya", "ho sakta", "nahi hai"}

ENGLISH_FUNCTION_WORDS = {
    "the", "is", "are", "was", "were", "what", "which", "when", "where", "how",
    "for", "to", "in", "of", "and", "or", "with", "from", "there", "this",
    "that", "can", "will", "would", "should", "needed", "required",
    "does", "do", "have", "has", "any", "an", "be", "about", "my", "your",
}

# Tokens shared with common English function words (do not count as unambiguous Punjabi markers)
AMBIGUOUS_EN_PA_HOMOGRAPHS = {"to", "do", "no", "an", "in", "or", "is", "are", "be", "the", "a"}

INSTITUTION_ENTITIES = {
    "punjab", "panjab", "patiala", "amritsar", "chandigarh", "thapar",
    "gndu", "puchd", "pup", "ptu", "ikgptu", "lpu", "cu",
}


def _norm_compare(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s\u0A00-\u0A7F]", "", text.lower())).strip()


def _extract_numbers(text: str) -> set[str]:
    return set(re.findall(r"\b\d+(?:\.\d+)?%?\b", text))


def screen_representation_v2(
    text: str,
    declared_rep: str,
    source_text: str | None = None,
) -> list[str]:
    """Extended screening checker covering Devanagari, unrelated scripts, English, Hindi drift,
    exact source copy, missing Punjabi markers, factual additions, and protected acronyms.
    """
    flags: list[str] = []
    if not text or not text.strip():
        return ["empty_text"]

    # 1. Devanagari contamination
    dev_hits = DEVANAGARI_RE.findall(text)
    if dev_hits:
        flags.append(f"devanagari_contamination({len(dev_hits)})")

    # 2. Unrelated scripts
    unrel_hits = UNRELATED_SCRIPT_RE.findall(text)
    if unrel_hits:
        flags.append(f"unrelated_script_chars({len(unrel_hits)})")

    # 5. Exact source-query copying
    if source_text and _norm_compare(text) == _norm_compare(source_text):
        flags.append("exact_source_copy")

    # 7. Unexpected factual additions (institution names or new numbers not in source)
    if source_text:
        src_norm = normalize_for_screening(source_text)
        txt_norm = normalize_for_screening(text)
        src_toks = set(src_norm.split())
        txt_toks = set(txt_norm.split())
        new_inst = sorted((txt_toks & INSTITUTION_ENTITIES) - src_toks)
        if new_inst:
            flags.append(f"unexpected_institution_addition({','.join(new_inst)})")
        new_nums = sorted(_extract_numbers(text) - _extract_numbers(source_text))
        if new_nums:
            flags.append(f"unexpected_numeric_addition({','.join(new_nums)})")

    gurmukhi_chars = len(GURMUKHI_RE.findall(text))
    non_space_non_punct = len(re.findall(r"[^\s\W_]", text))

    # Strip protected acronyms before checking Latin leaks in Gurmukhi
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

    # Latin-script targets: romanized / code_mixed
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

    # 4. Hindi linguistic drift check
    if len(hindi_hits) >= 2 or (len(hindi_hits) >= 1 and hindi_bigram_hits):
        flags.append(f"potential_hindi_drift(tokens={','.join(sorted(set(hindi_hits)))})")

    # 3. Potential pure-English output check (ignores English/Punjabi homographs like 'to')
    eng_ratio = len(eng_func_hits) / max(len(non_protected), 1)
    if len(unambiguous_punjabi_hits) == 0 and (len(eng_func_hits) >= 3 or eng_ratio >= 0.30):
        flags.append(f"potential_pure_english(eng_func={len(eng_func_hits)},punjabi=0)")

    # 6. Missing Punjabi linguistic indicators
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
