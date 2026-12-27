"""Read-only QA audit & 7-criterion review worksheet builder for P1-D expansion (100 groups / 300 utt.).

Does NOT modify any raw text, create splits, train models, or fabricate human review decisions.
"""

import csv
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "data_collection"))

from representation_qa_v3 import screen_representation_v3  # noqa: E402

EXP_CSV = ROOT / "data/raw/expansion_100_human_completed_v1.csv"
PILOT_CSV = ROOT / "data/processed/pilot_review_candidate_v5.csv"
OUT_JSON = ROOT / "results/p1d/p1d_expansion_qa_report.json"
OUT_REVIEW = ROOT / "data/processed/expansion_100_human_review_worksheet_v1.csv"

EXPECTED_INTENTS = {"Admission", "Fees", "Examination", "Hostel", "Placement"}
REP_TO_COL = [("gurmukhi", "gurmukhi_text"), ("romanized", "romanized_text"), ("code_mixed", "code_mixed_text")]

# Screening-only keywords for potential intent mix-ups (never relabels)
INTENT_KEYWORDS = {
    "Fees": ["fee", "fees", "ਫੀਸ", "ਫ਼ੀਸ", "fine", "ਜੁਰਮਾਨਾ", "refund", "scholarship", "ਵਜ਼ੀਫ਼ਾ", "ਵਜ਼ੀਫਾ", "concession", "receipt", "ਰਸੀਦ", "bhugtaan", "kharcha", "rupaye", "tuition"],
    "Hostel": ["hostel", "ਹੋਸਟਲ", "mess", "ਮੈੱਸ", "ਮੈਸ", "warden", "ਵਾਰਡਨ", "curfew", "out-pass", "outpass", "kamra", "ਕਮਰਾ", "roommate", "allot"],
    "Placement": ["placement", "ਪਲੇਸਮੈਂਟ", "tpo", "ਟੀ.ਪੀ.ਓ", "internship", "ਇੰਟਰਨਸ਼ਿਪ", "offer letter", "campus drive", "package", "recruiter", "resume", "interview"],
    "Examination": ["reappear", "ਰੀਅਪੀਅਰ", "date sheet", "datesheet", "ਸਮਾਂ-ਸਾਰਣੀ", "dmc", "ਡੀ.ਐਮ.ਸੀ", "revaluation", "rechecking", "admit card", "roll number slip", "cgpa", "sgpa", "backlog"],
    "Admission": ["admission", "ਦਾਖ਼ਲਾ", "ਦਾਖਲਾ", "counseling", "counselling", "ਕਾਊਂਸਲਿੰਗ", "lateral entry", "migration", "seat allotment", "entrance"],
}


def norm(t: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s\u0A00-\u0A7F]", "", t.lower())).strip()


def ng_vec(t: str) -> Counter:
    t = norm(t)
    return Counter(t[k : k + n] for n in (3, 4, 5) if len(t) >= n for k in range(len(t) - n + 1))


def cos(a: Counter, b: Counter) -> float:
    d = sum(v * b.get(k, 0) for k, v in a.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return d / (na * nb) if na and nb else 0.0


def main() -> None:
    if not EXP_CSV.exists():
        raise SystemExit(f"MISSING: {EXP_CSV}")
    raw_bytes = EXP_CSV.read_bytes()
    exp_sha = hashlib.sha256(raw_bytes).hexdigest()

    with EXP_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        rows = list(reader)

    with PILOT_CSV.open("r", encoding="utf-8", newline="") as f:
        pilot_rows = list(csv.DictReader(f))

    expected_cols = [
        "group_id", "scenario_family_id", "intent", "split_pool_reservation",
        "scenario_topic", "speech_act", "gurmukhi_text", "romanized_text",
        "code_mixed_text", "source_type", "source_reference", "generation_method",
        "ai_assisted", "is_self_authored", "author_id", "notes",
    ]
    missing_cols = [c for c in expected_cols if c not in cols]

    schema_errors = []
    prov_errors = []
    blank_fields = []
    intent_dist = Counter()
    pool_dist = Counter()
    intent_pool = defaultdict(Counter)
    speech_act_dist = Counter()
    qa_flags = []
    intent_mixup_flags = []
    group_ids = set()
    fam_ids = set()
    pilot_fams = {p["scenario_family_id"].strip() for p in pilot_rows}

    for idx, r in enumerate(rows, start=2):
        gid = (r.get("group_id") or "").strip()
        fam = (r.get("scenario_family_id") or "").strip()
        intent = (r.get("intent") or "").strip()
        pool = (r.get("split_pool_reservation") or "").strip()

        if gid in group_ids:
            schema_errors.append(f"Row {idx}: duplicate group_id {gid}")
        group_ids.add(gid)
        fam_ids.add(fam)
        if not fam.startswith("FAM_"):
            schema_errors.append(f"Row {idx} ({gid}): invalid scenario_family_id '{fam}'")
        if fam in pilot_fams:
            schema_errors.append(f"Row {idx} ({gid}): scenario_family_id '{fam}' collides with pilot")
        if intent not in EXPECTED_INTENTS:
            schema_errors.append(f"Row {idx} ({gid}): invalid intent '{intent}'")
        if pool not in {"val_or_test_reserved", "train_pool"}:
            schema_errors.append(f"Row {idx} ({gid}): invalid split_pool_reservation '{pool}'")
        for req_f in ("scenario_topic", "speech_act", "source_reference", "author_id"):
            if not (r.get(req_f) or "").strip():
                schema_errors.append(f"Row {idx} ({gid}): empty '{req_f}'")

        if (r.get("source_type") or "").strip() != "human_self_authored_elicited":
            prov_errors.append(f"{gid}: unexpected source_type '{r.get('source_type')}'")
        if (r.get("generation_method") or "").strip() != "human_independent":
            prov_errors.append(f"{gid}: unexpected generation_method '{r.get('generation_method')}'")
        if (r.get("ai_assisted") or "").strip().lower() != "false":
            prov_errors.append(f"{gid}: ai_assisted='{r.get('ai_assisted')}'")
        if (r.get("is_self_authored") or "").strip().lower() != "true":
            prov_errors.append(f"{gid}: is_self_authored='{r.get('is_self_authored')}'")

        intent_dist[intent] += 1
        pool_dist[pool] += 1
        intent_pool[intent][pool] += 1
        speech_act_dist[(r.get("speech_act") or "").strip()] += 1

        for rep, col in REP_TO_COL:
            txt = (r.get(col) or "")
            if not txt.strip():
                blank_fields.append(f"{gid}:{rep}")
                continue
            fl = screen_representation_v3(txt, rep)
            if fl:
                qa_flags.append({"group_id": gid, "intent": intent, "rep": rep, "flags": fl, "text": txt})

        # Potential intent mix-up check (across combined triplet text)
        combined = " ".join((r.get(c) or "").lower() for _, c in REP_TO_COL)
        hit_intents = {}
        for k_int, kws in INTENT_KEYWORDS.items():
            matched = [kw for kw in kws if kw in combined]
            if matched:
                hit_intents[k_int] = matched
        other_hits = {k: v for k, v in hit_intents.items() if k != intent}
        if other_hits:
            intent_mixup_flags.append({
                "group_id": gid,
                "declared_intent": intent,
                "pool": pool,
                "other_intent_keywords": other_hits,
                "own_intent_keywords": hit_intents.get(intent, []),
                "gurmukhi_text": r.get("gurmukhi_text", ""),
                "code_mixed_text": r.get("code_mixed_text", ""),
            })

    # Duplicate & near-duplicate checks (within expansion + vs pilot)
    norm_exp = defaultdict(list)
    exp_vecs = []
    for r in rows:
        for rep, col in REP_TO_COL:
            txt = (r.get(col) or "").strip()
            if not txt:
                continue
            nk = norm(txt)
            norm_exp[nk].append(f"{r['group_id']}:{rep}:{r['intent']}")
            exp_vecs.append((r["group_id"], r["scenario_family_id"], r["intent"], r["split_pool_reservation"], rep, txt, ng_vec(txt)))
    exact_dups_exp = [v for v in norm_exp.values() if len(v) > 1]

    within_near_dups = []
    for i in range(len(exp_vecs)):
        for j in range(i + 1, len(exp_vecs)):
            a, b = exp_vecs[i], exp_vecs[j]
            if a[0] == b[0] or a[4] != b[4]:
                continue
            s = cos(a[6], b[6])
            if s > 0.85:
                within_near_dups.append({
                    "rep": a[4],
                    "a": f"{a[0]}({a[2]},{a[3]})",
                    "b": f"{b[0]}({b[2]},{b[3]})",
                    "cross_family": a[1] != b[1],
                    "cross_pool": a[3] != b[3],
                    "intent_conflict": a[2] != b[2],
                    "cosine": round(s, 4),
                    "text_a": a[5],
                    "text_b": b[5],
                })

    # Pilot overlap checks (exact + near-dup > 0.85 + topic check)
    pilot_norm = defaultdict(list)
    pilot_vecs = []
    pilot_topics = {(p["intent"], p["scenario_topic"].strip().lower()): p["group_id"] for p in pilot_rows}
    for p in pilot_rows:
        nk = norm(p["text"])
        pilot_norm[nk].append(f"{p['group_id']}:{p['linguistic_representation']}:{p['intent']}")
        pilot_vecs.append((p["group_id"], p["scenario_family_id"], p["intent"], p["linguistic_representation"], p["text"], ng_vec(p["text"])))

    pilot_exact_overlap = []
    for gid, fam, intent, pool, rep, txt, vec in exp_vecs:
        nk = norm(txt)
        if nk in pilot_norm:
            pilot_exact_overlap.append({"exp": f"{gid}:{rep}:{intent}", "pilot": pilot_norm[nk], "text": txt})

    pilot_near_overlap = []
    for gid, fam, intent, pool, rep, txt, vec in exp_vecs:
        for pgid, pfam, pint, prep, ptxt, pvec in pilot_vecs:
            if rep != prep:
                continue
            s = cos(vec, pvec)
            if s > 0.85:
                pilot_near_overlap.append({
                    "rep": rep,
                    "exp": f"{gid}({intent},{pool})",
                    "pilot": f"{pgid}({pint})",
                    "cosine": round(s, 4),
                    "exp_text": txt,
                    "pilot_text": ptxt,
                })

    topic_overlap = []
    for r in rows:
        t = (r.get("scenario_topic") or "").strip().lower()
        if t and (r["intent"], t) in pilot_topics:
            topic_overlap.append({"exp_group": r["group_id"], "intent": r["intent"], "topic": t, "pilot_group": pilot_topics[(r["intent"], t)]})

    # Build 7-criterion human review worksheet (all PENDING; zero text changed)
    mixup_by_gid = {m["group_id"]: m for m in intent_mixup_flags}
    qa_by_gid = defaultdict(list)
    for q in qa_flags:
        qa_by_gid[q["group_id"]].append(f"{q['rep']}:{','.join(q['flags'])}")

    review_cols = [
        "group_id", "scenario_family_id", "intent", "split_pool_reservation",
        "scenario_topic", "speech_act",
        "gurmukhi_text", "romanized_text", "code_mixed_text",
        "provenance_note", "qa_v3_flags", "intent_mixup_flag", "training_eligibility",
        "meaning_equivalence_ok", "intent_preservation_ok", "representation_correctness_ok",
        "naturalness_ok", "grammatical_acceptability_ok", "no_new_facts_ok", "no_pii_ok",
        "human_decision", "reviewer_id", "review_timestamp", "reviewer_notes",
    ]
    OUT_REVIEW.parent.mkdir(parents=True, exist_ok=True)
    with OUT_REVIEW.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=review_cols)
        w.writeheader()
        for r in rows:
            gid = r["group_id"].strip()
            mix = mixup_by_gid.get(gid)
            mix_str = "; ".join(f"{k}:{','.join(v)}" for k, v in mix["other_intent_keywords"].items()) if mix else "NONE"
            w.writerow({
                "group_id": gid,
                "scenario_family_id": r["scenario_family_id"].strip(),
                "intent": r["intent"].strip(),
                "split_pool_reservation": r["split_pool_reservation"].strip(),
                "scenario_topic": r.get("scenario_topic", "").strip(),
                "speech_act": r.get("speech_act", "").strip(),
                "gurmukhi_text": r.get("gurmukhi_text", ""),
                "romanized_text": r.get("romanized_text", ""),
                "code_mixed_text": r.get("code_mixed_text", ""),
                "provenance_note": "human_independent; AI topic-idea assistance disclosed where applicable; zero AI text writing/rewriting",
                "qa_v3_flags": "; ".join(qa_by_gid[gid]) if qa_by_gid[gid] else "PASS",
                "intent_mixup_flag": mix_str,
                "training_eligibility": "NOT_APPROVED_FOR_TRAINING",
                "meaning_equivalence_ok": "",
                "intent_preservation_ok": "",
                "representation_correctness_ok": "",
                "naturalness_ok": "",
                "grammatical_acceptability_ok": "",
                "no_new_facts_ok": "",
                "no_pii_ok": "",
                "human_decision": "PENDING",
                "reviewer_id": "",
                "review_timestamp": "",
                "reviewer_notes": "",
            })

    report = {
        "file": str(EXP_CSV),
        "bytes": len(raw_bytes),
        "sha256": exp_sha,
        "total_groups": len(rows),
        "unique_groups": len(group_ids),
        "unique_families": len(fam_ids),
        "filled_utterances": len(rows) * 3 - len(blank_fields),
        "blank_fields": blank_fields,
        "missing_columns": missing_cols,
        "intent_distribution": dict(intent_dist),
        "pool_distribution": dict(pool_dist),
        "intent_and_pool": {k: dict(v) for k, v in intent_pool.items()},
        "speech_act_distribution": dict(speech_act_dist),
        "schema_errors": schema_errors,
        "provenance_errors": prov_errors,
        "qa_v3_flags": qa_flags,
        "exact_or_norm_duplicates_within_expansion": exact_dups_exp,
        "within_expansion_near_dups_gt_0.85": within_near_dups,
        "pilot_exact_overlap": pilot_exact_overlap,
        "pilot_near_overlap_gt_0.85": pilot_near_overlap,
        "pilot_topic_overlap": topic_overlap,
        "intent_mixup_flags": intent_mixup_flags,
        "review_worksheet_path": str(OUT_REVIEW),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Compact console summary
    print(json.dumps({
        "bytes": len(raw_bytes),
        "sha256": exp_sha,
        "total_groups": len(rows),
        "filled_utterances": report["filled_utterances"],
        "blank_count": len(blank_fields),
        "missing_cols": missing_cols,
        "intent_dist": dict(intent_dist),
        "pool_dist": dict(pool_dist),
        "schema_error_count": len(schema_errors),
        "prov_error_count": len(prov_errors),
        "qa_v3_flag_count": len(qa_flags),
        "exact_dup_count": len(exact_dups_exp),
        "within_near_dup_count": len(within_near_dups),
        "pilot_exact_overlap_count": len(pilot_exact_overlap),
        "pilot_near_overlap_count": len(pilot_near_overlap),
        "pilot_topic_overlap_count": len(topic_overlap),
        "intent_mixup_flag_count": len(intent_mixup_flags),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
