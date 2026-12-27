"""Canonical dataset schema, controlled vocabularies, and QA constants (P0-v1.0)."""

import re

REQUIRED_COLUMNS = [
    "sample_id",
    "group_id",
    "scenario_family_id",
    "text",
    "intent",
    "linguistic_representation",
    "author_id",
    "source_type",
    "source_reference",
    "is_self_authored",
    "annotation_status",
    "review_status",
    "scenario_topic",
    "speech_act",
    "annotation_method",
    "annotator_id",
    "created_at",
]

INTENTS = ["Admission", "Fees", "Examination", "Hostel", "Placement"]

REPRESENTATIONS = ["gurmukhi", "romanized", "code_mixed"]

SOURCE_TYPES = [
    "human_self_authored_elicited",
    "human_contributor_authored",
    "publicly_sourced",
    "ai_generated_or_assisted",
    "artificial_robustness_perturbation",
]

ALLOWED_PRIMARY_SOURCE_TYPES = {
    "human_self_authored_elicited",
    "human_contributor_authored",
    "publicly_sourced",
}

ANNOTATION_STATUSES = ["draft", "pilot_authored", "reannotated", "verified"]
REVIEW_STATUSES = ["pending", "passed_auto_qa", "flagged_for_review", "approved"]
SPEECH_ACTS = ["wh_question", "yes_no", "procedural", "problem_report"]
ANNOTATION_METHODS = ["guideline_authored", "blind_reaudit"]

PROTECTED_ACRONYMS = {
    "btech",
    "mtech",
    "cgpa",
    "sgpa",
    "gpa",
    "noc",
    "dmc",
    "wifi",
    "tpo",
    "mst",
    "est",
    "ug",
    "pg",
    "phd",
    "pu",
    "pup",
    "gndu",
    "sbi",
}

COURSE_CODE_RE = re.compile(r"\b[a-z]{2,4}\s*-?\s*\d{3,4}\b", re.IGNORECASE)

PUNJABI_FUNCTION_WORDS = {
    "da", "di", "de", "dian", "vich", "ch", "layi", "lai", "kiven", "kive",
    "kithon", "kithe", "kitthe", "ki", "hai", "ha", "aa", "ne", "nu", "ton",
    "to", "te", "hor", "koi", "kado", "kadon", "kinni", "kinna", "kinne",
    "tusi", "tussi", "main", "sanu", "mera", "mere", "meri", "sada", "milda",
    "mildi", "bharna", "bharni", "karna", "karni", "karvauna", "chahida",
    "chahidi", "hunda", "hundi", "sakta", "sakda", "sakdi", "miluga", "milugi",
    "lagda", "lagdi", "puchhna", "dass", "dasso", "naal", "nal", "upar", "andar",
    "baad", "pehle", "pehlan", "vaaste", "waste", "lyi",
}


def normalize_for_screening(text: str) -> str:
    """Return a case/punctuation-normalized copy for QA screening only (never overwrites raw text)."""
    cleaned = text.lower()
    cleaned = cleaned.replace("b.tech", "btech").replace("b. tech", "btech")
    cleaned = cleaned.replace("m.tech", "mtech").replace("m. tech", "mtech")
    cleaned = cleaned.replace("wi-fi", "wifi").replace("wi fi", "wifi")
    cleaned = COURSE_CODE_RE.sub(" <course_code> ", cleaned)
    cleaned = re.sub(r"[^\w\s<>]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()
