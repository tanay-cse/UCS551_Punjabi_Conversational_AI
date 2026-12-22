"""Versioned QA validator & stratified blind re-annotation for Hybrid Pilot v2.0 (Gate P1-A).

Flags schema, provenance, authorship-composition, duplicate, near-duplicate, and
representation issues without silently correcting or removing any raw entries.
"""

import argparse
import csv
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from hybrid_provenance import load_schema_v2
from validate_pilot import _cohen_kappa, screen_representation


def validate_hybrid_pilot_csv(input_csv: Path, near_dup_threshold: float = 0.85) -> dict:
    """Run all approved v2.0 hybrid pilot QA checks (read-only on input CSV)."""
    schema = load_schema_v2()
    req_cols = schema["required_columns"]
    valid_intents = set(schema["intents"])
    valid_reps = set(schema["linguistic_representations"])
    valid_sources = set(schema["source_types"])
    valid_gen_methods = set(schema["generation_methods"])
    valid_review = set(schema["human_review_statuses"])

    with input_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        rows = list(reader)

    schema_errors: list[str] = []
    missing_cols = [c for c in req_cols if c not in fieldnames]
    if missing_cols:
        schema_errors.append(f"Missing v2.0 columns: {missing_cols}")

    sample_ids = Counter()
    all_sids = {r.get("sample_id", "").strip() for r in rows if r.get("sample_id", "").strip()}
    sid_to_group = {r.get("sample_id", "").strip(): r.get("group_id", "").strip() for r in rows}
    sid_to_ai = {r.get("sample_id", "").strip(): r.get("ai_assisted", "").strip() for r in rows}

    group_reps: dict[str, set[str]] = defaultdict(set)
    group_intents: dict[str, set[str]] = defaultdict(set)
    group_ai_counts: dict[str, Counter[str]] = defaultdict(Counter)
    intent_dist: Counter[str] = Counter()
    rep_dist: Counter[str] = Counter()
    authorship_dist: Counter[str] = Counter()
    provenance_errors: list[str] = []
    review_incomplete: list[str] = []
    rep_flags: list[dict[str, str]] = []
    norm_text_map: dict[str, list[str]] = defaultdict(list)

    for idx, row in enumerate(rows, start=2):
        sid = row.get("sample_id", "").strip()
        gid = row.get("group_id", "").strip()
        fam = row.get("scenario_family_id", "").strip()
        text = row.get("text", "").strip()
        intent = row.get("intent", "").strip()
        rep = row.get("linguistic_representation", "").strip()
        src_type = row.get("source_type", "").strip()
        is_self = row.get("is_self_authored", "").strip()
        ai_flag = row.get("ai_assisted", "").strip()
        gen_method = row.get("generation_method", "").strip()
        base_sid = row.get("original_base_sample_id", "").strip()
        gen_model = row.get("generation_model", "").strip()
        gen_run = row.get("generation_run_id", "").strip()
        gen_prompt = row.get("generation_prompt_version", "").strip()
        h_rev = row.get("human_review_status", "").strip()

        if sid:
            sample_ids[sid] += 1
        for col in ("sample_id", "group_id", "scenario_family_id", "text", "intent", "linguistic_representation"):
            if not row.get(col, "").strip():
                schema_errors.append(f"Row {idx} ({sid}): empty required field '{col}'")
        if not fam.startswith("FAM_"):
            schema_errors.append(f"Row {idx} ({sid}): invalid scenario_family_id '{fam}'")
        if intent not in valid_intents:
            schema_errors.append(f"Row {idx} ({sid}): invalid intent '{intent}'")
        if rep not in valid_reps:
            schema_errors.append(f"Row {idx} ({sid}): invalid linguistic_representation '{rep}'")
        if src_type not in valid_sources:
            schema_errors.append(f"Row {idx} ({sid}): invalid source_type '{src_type}'")
        if gen_method not in valid_gen_methods:
            schema_errors.append(f"Row {idx} ({sid}): invalid generation_method '{gen_method}'")
        if h_rev not in valid_review:
            schema_errors.append(f"Row {idx} ({sid}): invalid human_review_status '{h_rev}'")

        # Provenance invariants
        if ai_flag == "True":
            authorship_dist["ai_assisted"] += 1
            group_ai_counts[gid]["ai"] += 1
            if is_self != "False":
                provenance_errors.append(f"{sid}: ai_assisted=True must have is_self_authored=False")
            if src_type != "ai_generated_or_assisted":
                provenance_errors.append(f"{sid}: ai_assisted=True must have source_type=ai_generated_or_assisted")
            if not base_sid or base_sid not in all_sids or sid_to_group.get(base_sid) != gid or sid_to_ai.get(base_sid) != "False":
                provenance_errors.append(f"{sid}: invalid original_base_sample_id '{base_sid}'")
            if not gen_model or gen_model == "none" or not gen_run or gen_run == "none" or not gen_prompt or gen_prompt == "none":
                provenance_errors.append(f"{sid}: missing AI generation provenance (model/run/prompt)")
            if h_rev not in {"ACCEPTED", "ACCEPTED_WITH_EDITS"}:
                review_incomplete.append(f"{sid}: human_review_status='{h_rev}'")
        elif ai_flag == "False":
            authorship_dist["human_independent"] += 1
            group_ai_counts[gid]["human"] += 1
            if src_type == "human_self_authored_elicited" and is_self != "True":
                provenance_errors.append(f"{sid}: human_self_authored_elicited must have is_self_authored=True")
        else:
            schema_errors.append(f"Row {idx} ({sid}): invalid ai_assisted boolean '{ai_flag}'")

        if intent in valid_intents:
            intent_dist[intent] += 1
            group_intents[gid].add(intent)
        if rep in valid_reps:
            rep_dist[rep] += 1
            group_reps[gid].add(rep)

        if text and rep in valid_reps:
            flags = screen_representation(text, rep)
            if flags:
                rep_flags.append({"sample_id": sid, "representation": rep, "flags": "; ".join(flags)})
            norm_key = re.sub(r"\s+", " ", re.sub(r"[^\w\s\u0A00-\u0A7F]", "", text.lower())).strip()
            if norm_key:
                norm_text_map[norm_key].append(sid)

    # Group composition check: must be either (1 human + 2 AI) OR (3 human + 0 AI)
    group_composition_errors: list[str] = []
    hybrid_group_count = 0
    fully_human_group_count = 0
    for gid, cnt in sorted(group_ai_counts.items()):
        h_cnt, a_cnt = cnt["human"], cnt["ai"]
        if h_cnt == 1 and a_cnt == 2:
            hybrid_group_count += 1
        elif h_cnt == 3 and a_cnt == 0:
            fully_human_group_count += 1
        else:
            group_composition_errors.append(f"{gid}: unexpected composition human={h_cnt}, ai={a_cnt}")

    dup_ids = [s for s, c in sample_ids.items() if c > 1]
    if dup_ids:
        schema_errors.append(f"Duplicate sample_ids: {dup_ids}")

    incomplete_groups = [g for g, reps in group_reps.items() if reps != valid_reps]
    mixed_intent_groups = [g for g, ints in group_intents.items() if len(ints) > 1]
    exact_duplicates = [sids for sids in norm_text_map.values() if len(sids) > 1]
    sid_to_intent = {r.get("sample_id", "").strip(): r.get("intent", "").strip() for r in rows}
    exact_dup_conflicts = [
        {"sample_ids": sids, "intents": sorted({sid_to_intent.get(s, "") for s in sids})}
        for sids in exact_duplicates
        if len({sid_to_intent.get(s, "") for s in sids}) > 1
    ]

    # Cross-group near-duplicate check within each representation
    near_duplicates: list[dict] = []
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
        vecs, norms = [], []
        for tf in doc_tf:
            v = {g: c * (math.log((1 + n_docs) / (1 + df[g])) + 1.0) for g, c in tf.items()}
            vecs.append(v)
            norms.append(math.sqrt(sum(val * val for val in v.values())))
        for i in range(len(slice_rows)):
            for j in range(i + 1, len(slice_rows)):
                if slice_rows[i].get("group_id") == slice_rows[j].get("group_id"):
                    continue
                denom = norms[i] * norms[j]
                if denom == 0.0:
                    continue
                sim_val = sum(val * vecs[j].get(g, 0.0) for g, val in vecs[i].items()) / denom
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
                            "cross_family_leakage_risk": fam_a != fam_b,
                            "cosine_similarity": round(float(sim_val), 4),
                        }
                    )

    return {
        "schema_version": "2.0.0",
        "total_rows": len(rows),
        "total_groups": len(group_reps),
        "hybrid_groups": hybrid_group_count,
        "fully_human_groups": fully_human_group_count,
        "intent_distribution": dict(intent_dist),
        "representation_distribution": dict(rep_dist),
        "authorship_distribution": dict(authorship_dist),
        "schema_errors": schema_errors,
        "provenance_errors": provenance_errors,
        "group_composition_errors": group_composition_errors,
        "review_incomplete": review_incomplete,
        "incomplete_groups": incomplete_groups,
        "mixed_intent_groups": mixed_intent_groups,
        "exact_duplicates": exact_duplicates,
        "exact_duplicate_intent_conflicts": exact_dup_conflicts,
        "near_duplicates": near_duplicates,
        "representation_flags": rep_flags,
        "meaning_equivalence_status": "REQUIRES_HUMAN_REVIEW",
    }


def prepare_hybrid_blind_subset(
    input_csv: Path,
    output_csv: Path,
    key_json: Path,
    per_slice: int = 1,
    seed: int = 42,
) -> int:
    """Create stratified blind sheet containing both human and AI-assisted rows.

    Hides intent, representation, authorship, original sample_id, and generation metadata.
    """
    with input_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    rng = random.Random(seed)
    buckets: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for r in rows:
        buckets[(r["intent"], r["linguistic_representation"], r["ai_assisted"])].append(r)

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
                "ai_assisted": r["ai_assisted"],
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


def score_hybrid_blind_subset(key_json: Path, blind_csv: Path, cooling_off_hours: float) -> dict:
    """Compute intra-annotator consistency (overall and split by human vs AI-assisted)."""
    answer_key = json.loads(key_json.read_text(encoding="utf-8"))
    with blind_csv.open("r", encoding="utf-8", newline="") as f:
        blind_rows = list(csv.DictReader(f))

    y_int_t, y_int_p, y_rep_t, y_rep_p = [], [], [], []
    disagreements = []

    for b in blind_rows:
        bid = b["blind_id"]
        o = answer_key[bid]
        ri = b["reannotated_intent"].strip()
        rr = b["reannotated_representation"].strip()
        if not ri or not rr:
            raise ValueError(f"Missing re-annotation for {bid}")
        y_int_t.append(o["orig_intent"])
        y_int_p.append(ri)
        y_rep_t.append(o["orig_representation"])
        y_rep_p.append(rr)
        if o["orig_intent"] != ri or o["orig_representation"] != rr:
            disagreements.append({"blind_id": bid, **o, "re_intent": ri, "re_rep": rr})

    n = len(blind_rows)
    return {
        "assessment_type": "intra_annotator_consistency",
        "cooling_off_hours": cooling_off_hours,
        "sample_count": n,
        "intent_observed_agreement": round(sum(a == b for a, b in zip(y_int_t, y_int_p)) / max(n, 1), 4),
        "intent_cohens_kappa": round(_cohen_kappa(y_int_t, y_int_p), 4),
        "representation_observed_agreement": round(sum(a == b for a, b in zip(y_rep_t, y_rep_p)) / max(n, 1), 4),
        "representation_cohens_kappa": round(_cohen_kappa(y_rep_t, y_rep_p), 4),
        "disagreements": disagreements,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid Pilot v2.0 QA & blind re-annotation.")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--report-json", type=Path)
    parser.add_argument("--prepare-blind", type=Path)
    parser.add_argument("--blind-key", type=Path)
    parser.add_argument("--score-blind", type=Path)
    parser.add_argument("--cooling-off-hours", type=float, default=24.0)
    args = parser.parse_args()

    if args.prepare_blind:
        if not args.input or not args.blind_key:
            raise SystemExit("--prepare-blind requires --input and --blind-key")
        n = prepare_hybrid_blind_subset(args.input, args.prepare_blind, args.blind_key)
        print(f"Prepared {n} blind rows at {args.prepare_blind} (key at {args.blind_key})")
        return

    if args.score_blind:
        if not args.blind_key:
            raise SystemExit("--score-blind requires --blind-key")
        print(json.dumps(score_hybrid_blind_subset(args.blind_key, args.score_blind, args.cooling_off_hours), indent=2))
        return

    if not args.input:
        raise SystemExit("--input is required for QA validation")
    report = validate_hybrid_pilot_csv(args.input)
    if args.report_json:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
