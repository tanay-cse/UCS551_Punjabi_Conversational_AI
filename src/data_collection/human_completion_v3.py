"""Versioned 100% human-authored completion worksheet & validation pathway (v3).

Preserves hybrid_worksheet_tools.py, hybrid_review_v2.py, validate_hybrid_pilot.py,
and validate_pilot.py unmodified while supporting the approved human-authored fallback
under the 27-column provenance schema v2.0.
"""

import argparse
import csv
import datetime as dt
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from hybrid_provenance import load_schema_v2
from representation_qa_v2 import screen_representation_v2

COMPLETION_V3_COLUMNS = [
    "group_id",
    "scenario_family_id",
    "intent",
    "scenario_topic",
    "speech_act",
    "scenario_description",
    "prompt_origin",
    "historical_collection_mode",
    "effective_collection_mode",
    "original_prefilled_representation",
    "authoring_status",
    "fields_requiring_human_authoring",
    "gurmukhi_text",
    "romanized_text",
    "code_mixed_text",
    "source_reference",
]

REP_TO_COL = [
    ("gurmukhi", "gurmukhi_text"),
    ("romanized", "romanized_text"),
    ("code_mixed", "code_mixed_text"),
]


def _extract_original_70(base_csv: Path) -> dict[tuple[str, str], str]:
    """Return {(group_id, representation): verbatim_text} for the 70 original human utterances."""
    with base_csv.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    orig: dict[tuple[str, str], str] = {}
    for r in rows:
        gid = r["group_id"].strip()
        mode = r["collection_mode"].strip()
        if mode == "hybrid":
            rep = r["human_base_representation"].strip()
            txt = r["human_base_text"]
            if txt.strip():
                orig[(gid, rep)] = txt
        else:
            for rep, col in REP_TO_COL:
                txt = r[col]
                if txt.strip():
                    orig[(gid, rep)] = txt
    return orig


def generate_completion_worksheet_v3(base_csv: Path, output_csv: Path) -> dict:
    """Create the 50-row human completion worksheet preserving all 70 original utterances verbatim."""
    with base_csv.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    out_rows: list[dict[str, str]] = []
    prefilled_count = 0
    blank_by_rep: Counter[str] = Counter()
    blank_by_intent_rep: dict[str, dict[str, int]] = defaultdict(lambda: {"gurmukhi": 0, "romanized": 0, "code_mixed": 0})

    for r in rows:
        gid = r["group_id"].strip()
        fam = r["scenario_family_id"].strip()
        intent = r["intent"].strip()
        mode = r["collection_mode"].strip()
        texts = {"gurmukhi": "", "romanized": "", "code_mixed": ""}

        if mode == "hybrid":
            base_rep = r["human_base_representation"].strip()
            base_txt = r["human_base_text"]
            texts[base_rep] = base_txt
            if base_txt.strip():
                prefilled_count += 1
            missing = [rep for rep, _ in REP_TO_COL if rep != base_rep]
            for m in missing:
                blank_by_rep[m] += 1
                blank_by_intent_rep[intent][m] += 1
            orig_prefilled_rep = base_rep
            status = "NEEDS_2_HUMAN_UTTERANCES"
            fields_req = ";".join(f"{m}_text" for m in missing)
        else:
            for rep, col in REP_TO_COL:
                texts[rep] = r[col]
                if r[col].strip():
                    prefilled_count += 1
            orig_prefilled_rep = "all_three"
            status = "COMPLETE_PREFILLED"
            fields_req = "NONE"

        out_rows.append(
            {
                "group_id": gid,
                "scenario_family_id": fam,
                "intent": intent,
                "scenario_topic": r["scenario_topic"].strip(),
                "speech_act": r["speech_act"].strip(),
                "scenario_description": r["scenario_description"],
                "prompt_origin": r["prompt_origin"].strip(),
                "historical_collection_mode": mode,
                "effective_collection_mode": "fully_human_authored",
                "original_prefilled_representation": orig_prefilled_rep,
                "authoring_status": status,
                "fields_requiring_human_authoring": fields_req,
                "gurmukhi_text": texts["gurmukhi"],
                "romanized_text": texts["romanized"],
                "code_mixed_text": texts["code_mixed"],
                "source_reference": r["source_reference"].strip(),
            }
        )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COMPLETION_V3_COLUMNS)
        w.writeheader()
        w.writerows(out_rows)

    return {
        "total_groups": len(out_rows),
        "total_representation_fields": len(out_rows) * 3,
        "prefilled_utterances": prefilled_count,
        "remaining_blank_fields": sum(blank_by_rep.values()),
        "remaining_by_representation": dict(blank_by_rep),
        "remaining_by_intent_and_representation": dict(blank_by_intent_rep),
    }


def assemble_human_v2_dataset(
    completed_v3_csv: Path,
    original_base_csv: Path,
    output_csv: Path,
    author_id: str = "researcher_01",
    created_at: str | None = None,
    allow_documented_edits: bool = False,
) -> int:
    """Assemble a completed 50-group human worksheet into the approved 27-column schema v2.0.

    Raises ValueError if any utterance is blank or if any of the original 70 utterances changed
    (unless allow_documented_edits=True for a versioned derivative dataset).
    """
    schema = load_schema_v2()
    req_cols = schema["required_columns"]
    date_str = created_at or dt.date.today().isoformat()
    orig_70 = _extract_original_70(original_base_csv)

    with completed_v3_csv.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    missing: list[str] = []
    modified_orig: list[str] = []
    for r in rows:
        gid = r["group_id"].strip()
        for rep, col in REP_TO_COL:
            txt = r.get(col, "")
            if not txt.strip():
                missing.append(f"{gid}:{rep}")
            elif (gid, rep) in orig_70 and txt != orig_70[(gid, rep)]:
                modified_orig.append(f"{gid}:{rep}")

    if missing:
        raise ValueError(f"Incomplete worksheet: {len(missing)} blank fields remain (e.g., {missing[:5]})")
    if modified_orig and not allow_documented_edits:
        raise ValueError(f"Original human utterances altered without authorization: {modified_orig[:5]}")

    out_rows: list[dict[str, str]] = []
    sample_idx = 1
    for r in rows:
        gid = r["group_id"].strip()
        for rep, col in REP_TO_COL:
            out_rows.append(
                {
                    "sample_id": f"S{sample_idx:04d}",
                    "group_id": gid,
                    "scenario_family_id": r["scenario_family_id"].strip(),
                    "text": r[col],
                    "intent": r["intent"].strip(),
                    "linguistic_representation": rep,
                    "author_id": author_id,
                    "source_type": "human_self_authored_elicited",
                    "source_reference": r["source_reference"].strip(),
                    "is_self_authored": "True",
                    "annotation_status": "pilot_authored",
                    "review_status": "pending",
                    "scenario_topic": r["scenario_topic"].strip(),
                    "speech_act": r["speech_act"].strip(),
                    "annotation_method": "guideline_authored",
                    "annotator_id": author_id,
                    "created_at": date_str,
                    "generation_method": "human_independent",
                    "ai_assisted": "False",
                    "original_base_sample_id": "",
                    "generation_model": "none",
                    "generation_run_id": "none",
                    "generation_prompt_version": "none",
                    "human_review_status": "not_applicable",
                    "human_reviewer_id": "",
                    "review_timestamp": "",
                    "review_notes": "",
                }
            )
            sample_idx += 1

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=req_cols)
        w.writeheader()
        w.writerows(out_rows)
    return len(out_rows)


def validate_human_v2_dataset(
    dataset_v2_csv: Path,
    original_base_csv: Path | None = None,
    near_dup_threshold: float = 0.85,
) -> dict:
    """Validate a 100% human-authored 27-column v2.0 pilot dataset (read-only)."""
    schema = load_schema_v2()
    req_cols = schema["required_columns"]
    valid_intents = set(schema["intents"])
    valid_reps = set(schema["linguistic_representations"])

    with dataset_v2_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        rows = list(reader)

    schema_errors: list[str] = []
    missing_cols = [c for c in req_cols if c not in fieldnames]
    if missing_cols:
        schema_errors.append(f"Missing v2.0 columns: {missing_cols}")

    provenance_errors: list[str] = []
    orig_drift: list[str] = []
    orig_70 = _extract_original_70(original_base_csv) if original_base_csv else {}

    group_reps: dict[str, set[str]] = defaultdict(set)
    group_intents: dict[str, set[str]] = defaultdict(set)
    group_human_counts: Counter[str] = Counter()
    intent_dist: Counter[str] = Counter()
    rep_dist: Counter[str] = Counter()
    rep_flags: list[dict[str, str]] = []
    norm_text_map: dict[str, list[str]] = defaultdict(list)

    for idx, row in enumerate(rows, start=2):
        sid = row.get("sample_id", "").strip()
        gid = row.get("group_id", "").strip()
        fam = row.get("scenario_family_id", "").strip()
        text = row.get("text", "")
        intent = row.get("intent", "").strip()
        rep = row.get("linguistic_representation", "").strip()

        for col in ("sample_id", "group_id", "scenario_family_id", "intent", "linguistic_representation"):
            if not row.get(col, "").strip():
                schema_errors.append(f"Row {idx} ({sid}): empty required field '{col}'")
        if not text.strip():
            schema_errors.append(f"Row {idx} ({sid}): empty text")
        if not fam.startswith("FAM_"):
            schema_errors.append(f"Row {idx} ({sid}): invalid scenario_family_id '{fam}'")
        if intent not in valid_intents:
            schema_errors.append(f"Row {idx} ({sid}): invalid intent '{intent}'")
        if rep not in valid_reps:
            schema_errors.append(f"Row {idx} ({sid}): invalid linguistic_representation '{rep}'")

        # Strict 100% human-authored provenance invariants
        if row.get("source_type", "").strip() != "human_self_authored_elicited":
            provenance_errors.append(f"{sid}: invalid source_type '{row.get('source_type')}'")
        if row.get("generation_method", "").strip() != "human_independent":
            provenance_errors.append(f"{sid}: invalid generation_method '{row.get('generation_method')}'")
        if row.get("ai_assisted", "").strip() != "False":
            provenance_errors.append(f"{sid}: ai_assisted must be 'False'")
        if row.get("is_self_authored", "").strip() != "True":
            provenance_errors.append(f"{sid}: is_self_authored must be 'True'")
        if row.get("generation_model", "").strip() not in ("", "none"):
            provenance_errors.append(f"{sid}: unexpected generation_model '{row.get('generation_model')}'")
        if row.get("generation_run_id", "").strip() not in ("", "none"):
            provenance_errors.append(f"{sid}: unexpected generation_run_id '{row.get('generation_run_id')}'")
        if row.get("generation_prompt_version", "").strip() not in ("", "none"):
            provenance_errors.append(f"{sid}: unexpected generation_prompt_version '{row.get('generation_prompt_version')}'")

        if (gid, rep) in orig_70 and text != orig_70[(gid, rep)]:
            orig_drift.append(f"{gid}:{rep}")

        group_reps[gid].add(rep)
        group_intents[gid].add(intent)
        if row.get("ai_assisted", "").strip() == "False":
            group_human_counts[gid] += 1
        intent_dist[intent] += 1
        rep_dist[rep] += 1

        if text.strip() and rep in valid_reps:
            flags = screen_representation_v2(text, rep)
            if flags:
                rep_flags.append({"sample_id": sid, "group_id": gid, "representation": rep, "flags": "; ".join(flags)})
            norm_key = re.sub(r"\s+", " ", re.sub(r"[^\w\s\u0A00-\u0A7F]", "", text.lower())).strip()
            if norm_key:
                norm_text_map[norm_key].append(sid)

    incomplete_groups = [g for g, reps in group_reps.items() if reps != valid_reps]
    group_count_errors = [f"{g}: human_count={c}" for g, c in group_human_counts.items() if c != 3]
    mixed_intent_groups = [g for g, ints in group_intents.items() if len(ints) > 1]
    exact_duplicates = [sids for sids in norm_text_map.values() if len(sids) > 1]
    sid_to_intent = {r.get("sample_id", "").strip(): r.get("intent", "").strip() for r in rows}
    exact_dup_conflicts = [
        {"sample_ids": sids, "intents": sorted({sid_to_intent.get(s, "") for s in sids})}
        for sids in exact_duplicates
        if len({sid_to_intent.get(s, "") for s in sids}) > 1
    ]

    near_duplicates: list[dict] = []
    rep_map: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if r.get("text", "").strip():
            rep_map[r.get("linguistic_representation", "")].append(r)
    for rep, srows in rep_map.items():
        if len(srows) < 2:
            continue
        texts = [r["text"] for r in srows]
        doc_tf, df = [], Counter()
        for txt in texts:
            ng = Counter(txt[k : k + n] for n in (3, 4, 5) if len(txt) >= n for k in range(len(txt) - n + 1))
            doc_tf.append(ng)
            for g in ng:
                df[g] += 1
        n_docs = len(texts)
        vecs, norms = [], []
        for tf in doc_tf:
            v = {g: c * (math.log((1 + n_docs) / (1 + df[g])) + 1.0) for g, c in tf.items()}
            vecs.append(v)
            norms.append(math.sqrt(sum(val * val for val in v.values())))
        for i in range(len(srows)):
            for j in range(i + 1, len(srows)):
                if srows[i]["group_id"] == srows[j]["group_id"]:
                    continue
                denom = norms[i] * norms[j]
                if denom == 0.0:
                    continue
                sim = sum(val * vecs[j].get(g, 0.0) for g, val in vecs[i].items()) / denom
                if sim > near_dup_threshold:
                    fa, fb = srows[i]["scenario_family_id"], srows[j]["scenario_family_id"]
                    near_duplicates.append({
                        "representation": rep,
                        "sample_a": srows[i]["sample_id"],
                        "sample_b": srows[j]["sample_id"],
                        "group_a": srows[i]["group_id"],
                        "group_b": srows[j]["group_id"],
                        "cross_family_leakage_risk": fa != fb,
                        "cosine_similarity": round(float(sim), 4),
                    })

    valid = not (
        schema_errors
        or provenance_errors
        or orig_drift
        or incomplete_groups
        or group_count_errors
        or mixed_intent_groups
        or exact_dup_conflicts
    )
    return {
        "schema_version": "2.0.0",
        "effective_collection_mode": "fully_human_authored",
        "total_rows": len(rows),
        "total_groups": len(group_reps),
        "intent_distribution": dict(intent_dist),
        "representation_distribution": dict(rep_dist),
        "schema_errors": schema_errors,
        "provenance_errors": provenance_errors,
        "original_70_drift": orig_drift,
        "incomplete_groups": incomplete_groups,
        "group_count_errors": group_count_errors,
        "mixed_intent_groups": mixed_intent_groups,
        "exact_duplicates": exact_duplicates,
        "exact_duplicate_intent_conflicts": exact_dup_conflicts,
        "near_duplicates": near_duplicates,
        "representation_flags": rep_flags,
        "meaning_equivalence_status": "REQUIRES_HUMAN_REVIEW",
        "valid": valid,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="100% human-authored completion worksheet & validator (v3).")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_gen = sub.add_parser("generate")
    p_gen.add_argument("--input", type=Path, required=True)
    p_gen.add_argument("--output", type=Path, required=True)

    p_asm = sub.add_parser("assemble")
    p_asm.add_argument("--worksheet", type=Path, required=True)
    p_asm.add_argument("--original-base", type=Path, required=True)
    p_asm.add_argument("--output", type=Path, required=True)

    p_val = sub.add_parser("validate")
    p_val.add_argument("--input", type=Path, required=True)
    p_val.add_argument("--original-base", type=Path)
    p_val.add_argument("--report-json", type=Path)

    args = parser.parse_args()
    if args.cmd == "generate":
        stats = generate_completion_worksheet_v3(args.input, args.output)
        print(json.dumps(stats, indent=2))
    elif args.cmd == "assemble":
        n = assemble_human_v2_dataset(args.worksheet, args.original_base, args.output)
        print(f"Assembled {n} fully human-authored v2.0 rows at {args.output}")
    elif args.cmd == "validate":
        rep = validate_human_v2_dataset(args.input, original_base_csv=args.original_base)
        if args.report_json:
            args.report_json.parent.mkdir(parents=True, exist_ok=True)
            args.report_json.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(json.dumps(rep, indent=2))
        if not rep["valid"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
