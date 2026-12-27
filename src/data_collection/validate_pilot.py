"""Preliminary QA screening & intra-annotator blind re-annotation tool (P1).

Automated rules act strictly as screening mechanisms (flagging ambiguous cases
for human review) and never silently overwrite raw text or linguistic labels.
"""

import argparse
import csv
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from schema import (
    ALLOWED_PRIMARY_SOURCE_TYPES,
    ANNOTATION_METHODS,
    ANNOTATION_STATUSES,
    INTENTS,
    PROTECTED_ACRONYMS,
    PUNJABI_FUNCTION_WORDS,
    REPRESENTATIONS,
    REQUIRED_COLUMNS,
    REVIEW_STATUSES,
    SPEECH_ACTS,
    normalize_for_screening,
)

GURMUKHI_RE = re.compile(r"[\u0A00-\u0A7F]")
LATIN_RE = re.compile(r"[A-Za-z]")


def screen_representation(text: str, declared_rep: str) -> list[str]:
    """Screen a single utterance against representation criteria without modifying raw text."""
    flags: list[str] = []
    gurmukhi_chars = len(GURMUKHI_RE.findall(text))
    latin_chars = len(LATIN_RE.findall(text))
    non_space_non_punct = len(re.findall(r"[^\s\W_]", text))

    if declared_rep == "gurmukhi":
        if latin_chars > 0:
            flags.append(f"gurmukhi_contains_latin({latin_chars})")
        ratio = gurmukhi_chars / max(non_space_non_punct, 1)
        if ratio < 0.70:
            flags.append(f"gurmukhi_low_ratio({ratio:.2f})")
        return flags

    if gurmukhi_chars > 0:
        flags.append(f"{declared_rep}_contains_gurmukhi({gurmukhi_chars})")

    norm = normalize_for_screening(text)
    tokens = [t for t in norm.split() if t != "<course_code>" and not t.isdigit()]
    non_protected = [t for t in tokens if t not in PROTECTED_ACRONYMS]
    punjabi_hits = [t for t in non_protected if t in PUNJABI_FUNCTION_WORDS]

    if declared_rep == "romanized":
        if len(punjabi_hits) == 0 and len(non_protected) > 0:
            flags.append("romanized_no_punjabi_function_words_detected")
    elif declared_rep == "code_mixed":
        if len(punjabi_hits) < 2:
            flags.append(f"code_mixed_few_punjabi_tokens({len(punjabi_hits)})")
        non_punjabi = [t for t in non_protected if t not in PUNJABI_FUNCTION_WORDS]
        if len(non_punjabi) < 1:
            flags.append("code_mixed_no_english_content_candidate")

    return flags


def run_qa_screening(input_csv: Path, near_dup_threshold: float = 0.85) -> dict:
    """Run schema, duplicate, near-duplicate, and representation screening on a pilot CSV."""
    with input_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        rows = list(reader)

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in fieldnames]
    schema_errors: list[str] = []
    if missing_cols:
        schema_errors.append(f"Missing columns: {missing_cols}")

    sample_ids = Counter()
    group_reps: dict[str, set[str]] = defaultdict(set)
    group_intents: dict[str, set[str]] = defaultdict(set)
    intent_groups: dict[str, set[str]] = defaultdict(set)
    rep_flags: list[dict[str, str]] = []
    norm_text_map: dict[str, list[str]] = defaultdict(list)

    for idx, row in enumerate(rows, start=2):
        sid = row.get("sample_id", "").strip()
        gid = row.get("group_id", "").strip()
        text = row.get("text", "").strip()
        intent = row.get("intent", "").strip()
        rep = row.get("linguistic_representation", "").strip()
        src_type = row.get("source_type", "").strip()

        if sid:
            sample_ids[sid] += 1
        for col in REQUIRED_COLUMNS:
            if not row.get(col, "").strip():
                schema_errors.append(f"Row {idx} ({sid}): empty required field '{col}'")

        if intent not in INTENTS:
            schema_errors.append(f"Row {idx} ({sid}): invalid intent '{intent}'")
        if rep not in REPRESENTATIONS:
            schema_errors.append(f"Row {idx} ({sid}): invalid representation '{rep}'")
        if src_type not in ALLOWED_PRIMARY_SOURCE_TYPES:
            schema_errors.append(f"Row {idx} ({sid}): disallowed primary source_type '{src_type}'")
        if row.get("annotation_status", "").strip() not in ANNOTATION_STATUSES:
            schema_errors.append(f"Row {idx} ({sid}): invalid annotation_status")
        if row.get("review_status", "").strip() not in REVIEW_STATUSES:
            schema_errors.append(f"Row {idx} ({sid}): invalid review_status")
        if row.get("speech_act", "").strip() not in SPEECH_ACTS:
            schema_errors.append(f"Row {idx} ({sid}): invalid speech_act")
        if row.get("annotation_method", "").strip() not in ANNOTATION_METHODS:
            schema_errors.append(f"Row {idx} ({sid}): invalid annotation_method")

        if gid and rep in REPRESENTATIONS:
            group_reps[gid].add(rep)
        if gid and intent in INTENTS:
            group_intents[gid].add(intent)
            intent_groups[intent].add(gid)

        if text and rep in REPRESENTATIONS:
            flags = screen_representation(text, rep)
            if flags:
                rep_flags.append({"sample_id": sid, "representation": rep, "flags": "; ".join(flags)})
            norm_key = re.sub(r"\s+", " ", re.sub(r"[^\w\s\u0A00-\u0A7F]", "", text.lower())).strip()
            if norm_key:
                norm_text_map[norm_key].append(sid)

    dup_ids = [sid for sid, cnt in sample_ids.items() if cnt > 1]
    if dup_ids:
        schema_errors.append(f"Duplicate sample_ids: {dup_ids}")

    incomplete_groups = [g for g, reps in group_reps.items() if reps != set(REPRESENTATIONS)]
    mixed_intent_groups = [g for g, ints in group_intents.items() if len(ints) > 1]
    exact_duplicates = [sids for sids in norm_text_map.values() if len(sids) > 1]
    sid_to_intent = {r.get("sample_id", "").strip(): r.get("intent", "").strip() for r in rows}
    exact_duplicate_intent_conflicts = [
        {"sample_ids": sids, "intents": sorted({sid_to_intent.get(s, "") for s in sids})}
        for sids in exact_duplicates
        if len({sid_to_intent.get(s, "") for s in sids}) > 1
    ]

    near_duplicates: list[dict] = []
    # Check across all groups/intents within each linguistic_representation
    rep_map: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if r.get("text", "").strip():
            rep_map[r.get("linguistic_representation", "")].append(r)

    for rep, slice_rows in rep_map.items():
        if len(slice_rows) < 2:
            continue
        texts = [r["text"] for r in slice_rows]
        doc_tf: list[Counter[str]] = []
        df: Counter[str] = Counter()
        for txt in texts:
            ngrams = Counter(
                txt[k : k + n]
                for n in (3, 4, 5)
                if len(txt) >= n
                for k in range(len(txt) - n + 1)
            )
            doc_tf.append(ngrams)
            for g in ngrams:
                df[g] += 1
        n_docs = len(texts)
        vecs: list[dict[str, float]] = []
        norms: list[float] = []
        for tf in doc_tf:
            v = {g: cnt * (math.log((1 + n_docs) / (1 + df[g])) + 1.0) for g, cnt in tf.items()}
            norm = math.sqrt(sum(val * val for val in v.values()))
            vecs.append(v)
            norms.append(norm)
        for i in range(len(slice_rows)):
            for j in range(i + 1, len(slice_rows)):
                # Never flag equivalent representations sharing the same group_id
                if slice_rows[i].get("group_id") == slice_rows[j].get("group_id"):
                    continue
                denom = norms[i] * norms[j]
                if denom == 0.0:
                    continue
                dot = sum(val * vecs[j].get(g, 0.0) for g, val in vecs[i].items())
                sim_val = dot / denom
                if sim_val > near_dup_threshold:
                    fam_a = slice_rows[i].get("scenario_family_id", "")
                    fam_b = slice_rows[j].get("scenario_family_id", "")
                    near_duplicates.append(
                        {
                            "representation": rep,
                            "sample_a": slice_rows[i]["sample_id"],
                            "sample_b": slice_rows[j]["sample_id"],
                            "group_a": slice_rows[i].get("group_id", ""),
                            "group_b": slice_rows[j].get("group_id", ""),
                            "family_a": fam_a,
                            "family_b": fam_b,
                            "intent_a": slice_rows[i].get("intent", ""),
                            "intent_b": slice_rows[j].get("intent", ""),
                            "cross_family_leakage_risk": fam_a != fam_b,
                            "cosine_similarity": round(float(sim_val), 4),
                        }
                    )

    return {
        "total_rows": len(rows),
        "total_groups": len(group_reps),
        "groups_per_intent": {k: len(v) for k, v in intent_groups.items()},
        "schema_errors": schema_errors,
        "incomplete_groups": incomplete_groups,
        "mixed_intent_groups": mixed_intent_groups,
        "exact_duplicates": exact_duplicates,
        "exact_duplicate_intent_conflicts": exact_duplicate_intent_conflicts,
        "near_duplicates": near_duplicates,
        "representation_flags": rep_flags,
        "meaning_equivalence_status": "REQUIRES_HUMAN_REVIEW",
    }


def prepare_blind_subset(
    input_csv: Path,
    output_csv: Path,
    key_json: Path,
    per_slice: int = 2,
    seed: int = 42,
) -> int:
    """Create a truly blind re-annotation CSV with opaque BLIND_XX IDs and a separate answer key."""
    with input_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    rng = random.Random(seed)
    buckets: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        buckets[(r["intent"], r["linguistic_representation"])].append(r)

    selected: list[dict] = []
    for key in sorted(buckets.keys()):
        pool = list(buckets[key])
        rng.shuffle(pool)
        selected.extend(pool[:per_slice])
    rng.shuffle(selected)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    key_json.parent.mkdir(parents=True, exist_ok=True)
    answer_key: dict[str, dict[str, str]] = {}

    with output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["blind_id", "text", "reannotated_intent", "reannotated_representation"],
        )
        writer.writeheader()
        for idx, r in enumerate(selected, start=1):
            bid = f"BLIND_{idx:02d}"
            answer_key[bid] = {
                "sample_id": r["sample_id"],
                "orig_intent": r["intent"],
                "orig_representation": r["linguistic_representation"],
            }
            writer.writerow(
                {
                    "blind_id": bid,
                    "text": r["text"],
                    "reannotated_intent": "",
                    "reannotated_representation": "",
                }
            )

    key_json.write_text(json.dumps(answer_key, indent=2), encoding="utf-8")
    return len(selected)


def _cohen_kappa(y_true: list[str], y_pred: list[str]) -> float:
    """Compute Cohen's Kappa using Python stdlib only."""
    n = len(y_true)
    if n == 0:
        return 0.0
    p_o = sum(a == b for a, b in zip(y_true, y_pred)) / n
    c_true = Counter(y_true)
    c_pred = Counter(y_pred)
    labels = set(c_true) | set(c_pred)
    p_e = sum((c_true[lbl] / n) * (c_pred[lbl] / n) for lbl in labels)
    if p_e >= 1.0:
        return 1.0 if p_o == 1.0 else 0.0
    return (p_o - p_e) / (1.0 - p_e)


def score_blind_subset(key_json: Path, blind_csv: Path, cooling_off_hours: float) -> dict:
    """Compute intra-annotator observed agreement and Cohen's Kappa using separate answer key."""
    answer_key = json.loads(key_json.read_text(encoding="utf-8"))
    with blind_csv.open("r", encoding="utf-8", newline="") as f:
        blind_rows = list(csv.DictReader(f))

    y_int_true, y_int_pred = [], []
    y_rep_true, y_rep_pred = [], []
    disagreements = []

    for b in blind_rows:
        bid = b["blind_id"]
        o = answer_key[bid]
        ri = b["reannotated_intent"].strip()
        rr = b["reannotated_representation"].strip()
        if not ri or not rr:
            raise ValueError(f"Missing re-annotation for {bid}")
        y_int_true.append(o["orig_intent"])
        y_int_pred.append(ri)
        y_rep_true.append(o["orig_representation"])
        y_rep_pred.append(rr)
        if o["orig_intent"] != ri or o["orig_representation"] != rr:
            disagreements.append(
                {
                    "blind_id": bid,
                    "sample_id": o["sample_id"],
                    "orig_intent": o["orig_intent"],
                    "re_intent": ri,
                    "orig_rep": o["orig_representation"],
                    "re_rep": rr,
                }
            )

    n = len(blind_rows)
    int_agree = sum(a == b for a, b in zip(y_int_true, y_int_pred)) / max(n, 1)
    rep_agree = sum(a == b for a, b in zip(y_rep_true, y_rep_pred)) / max(n, 1)
    int_kappa = _cohen_kappa(y_int_true, y_int_pred)
    rep_kappa = _cohen_kappa(y_rep_true, y_rep_pred)

    return {
        "assessment_type": "intra_annotator_consistency",
        "cooling_off_hours": cooling_off_hours,
        "sample_count": n,
        "intent_observed_agreement": round(int_agree, 4),
        "intent_cohens_kappa": round(int_kappa, 4),
        "representation_observed_agreement": round(rep_agree, 4),
        "representation_cohens_kappa": round(rep_kappa, 4),
        "disagreements": disagreements,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="P1 Pilot QA screening and blind re-annotation.")
    parser.add_argument("--input", type=Path, help="Pilot CSV path (for QA or --prepare-blind).")
    parser.add_argument("--report-json", type=Path, help="Optional JSON report output path.")
    parser.add_argument("--prepare-blind", type=Path, help="Write opaque blind re-annotation CSV.")
    parser.add_argument("--blind-key", type=Path, help="Separate answer key JSON path.")
    parser.add_argument("--score-blind", type=Path, help="Score completed blind re-annotation CSV.")
    parser.add_argument("--cooling-off-hours", type=float, default=24.0, help="Actual cooling-off hours.")
    args = parser.parse_args()

    if args.prepare_blind:
        if not args.input or not args.blind_key:
            raise SystemExit("--prepare-blind requires both --input and --blind-key")
        cnt = prepare_blind_subset(args.input, args.prepare_blind, args.blind_key)
        print(f"Prepared {cnt} blind rows at {args.prepare_blind} (key stored separately at {args.blind_key})")
        return

    if args.score_blind:
        if not args.blind_key:
            raise SystemExit("--score-blind requires --blind-key")
        res = score_blind_subset(args.blind_key, args.score_blind, args.cooling_off_hours)
        print(json.dumps(res, indent=2))
        return

    if not args.input:
        raise SystemExit("--input is required for QA screening")
    report = run_qa_screening(args.input)
    if args.report_json:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
