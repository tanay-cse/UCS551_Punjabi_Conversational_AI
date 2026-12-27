"""Build P1-C v5 artifacts after approved G004:gurmukhi revision (preserving all v4 files).

Outputs:
  - data/processed/pilot_review_candidate_v5.csv (27-col v2.0 schema, NOT_APPROVED_FOR_TRAINING)
  - data/processed/pilot_human_review_log_v5.csv (50 triplets; G004 PENDING re-check, reviewer_id=001)
  - data/processed/pilot_blind_reannotation_v5.csv (30 stratified rows, seed=20261225, BLV5_01..30)
  - data/processed/pilot_blind_key_v5_DO_NOT_OPEN.json (separate sealed key)
"""

import csv
import datetime as dt
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "data_collection"))

from representation_qa_v3 import screen_representation_v3  # noqa: E402

CAND_V4 = ROOT / "data/processed/pilot_review_candidate_v4.csv"
REVIEW_COMP_V4 = ROOT / "data/processed/pilot_human_review_completed_v4.csv"

OUT_CAND_V5 = ROOT / "data/processed/pilot_review_candidate_v5.csv"
OUT_LOG_V5 = ROOT / "data/processed/pilot_human_review_log_v5.csv"
OUT_BLIND_V5 = ROOT / "data/processed/pilot_blind_reannotation_v5.csv"
OUT_KEY_V5 = ROOT / "data/processed/pilot_blind_key_v5_DO_NOT_OPEN.json"

NEW_G004_GURMUKHI = "ਆਨਲਾਈਨ ਪੋਰਟਲ 'ਤੇ ਰਜਿਸਟਰ ਕਰਕੇ ਦਾਖ਼ਲਾ ਫਾਰਮ ਕਿਵੇਂ ਭਰਨਾ ਹੈ?"
REVIEWER_ID = "001"
V4_FILE_LAST_WRITE_IST = "2026-12-25T01:56:17+05:30"
BLIND_SEED_V5 = 20261225


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s\u0A00-\u0A7F]", "", text.lower())).strip()


def main() -> None:
    now_ist = dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30))).isoformat(timespec="seconds")

    with CAND_V4.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        cand_rows = list(reader)

    with REVIEW_COMP_V4.open("r", encoding="utf-8-sig", newline="") as f:
        rev_v4_rows = list(csv.DictReader(f))
    rev_v4_map = {r["group_id"].strip(): r for r in rev_v4_rows}

    out_rows: list[dict[str, str]] = []
    prov_counts: Counter[str] = Counter()
    qa_flags: list[tuple[str, str, list[str]]] = []
    changed_count = 0

    for r in cand_rows:
        row = dict(r)
        gid = row["group_id"].strip()
        rep = row["linguistic_representation"].strip()

        if gid == "G004" and rep == "gurmukhi":
            prev_txt = row["text"]
            row["text"] = NEW_G004_GURMUKHI
            row["source_type"] = "ai_generated_or_assisted"
            row["generation_method"] = "ai_rewrite_human_edited"
            row["ai_assisted"] = "True"
            row["is_self_authored"] = "False"
            row["generation_model"] = "assistant_suggestion_v5_g004"
            row["generation_run_id"] = "P1C_G004_REVISION_V5"
            row["generation_prompt_version"] = "manual_review_v5"
            row["human_review_status"] = "PENDING"
            row["human_reviewer_id"] = REVIEWER_ID
            row["review_timestamp"] = ""
            row["review_notes"] = (
                f"v5_edit_applied_at={now_ist}; prev={prev_txt}; "
                "user_stated_ai_suggestion; awaiting_human_recheck"
            )
            changed_count += 1
        else:
            row["human_reviewer_id"] = REVIEWER_ID
            if rev_v4_map[gid]["human_decision"].strip() == "ACCEPTED":
                row["review_timestamp"] = V4_FILE_LAST_WRITE_IST
                row["human_review_status"] = "ACCEPTED"

        if row["ai_assisted"] == "False":
            prov_counts["independently_human_authored"] += 1
        elif row["generation_method"] == "ai_rewrite_human_edited":
            prov_counts["human_authored_with_ai_editing"] += 1
        else:
            prov_counts["ai_generated"] += 1

        fl = screen_representation_v3(row["text"], rep)
        if fl:
            qa_flags.append((gid, rep, fl))
        out_rows.append(row)

    assert changed_count == 1, f"Expected exactly 1 changed row (G004:gurmukhi), got {changed_count}"

    # Normalized duplicate check
    norm_seen: dict[str, list[str]] = defaultdict(list)
    for row in out_rows:
        norm_seen[_norm(row["text"])].append(f"{row['group_id']}:{row['linguistic_representation']}")
    dups = [v for v in norm_seen.values() if len(v) > 1]

    # Write v5 review candidate (NOT_APPROVED_FOR_TRAINING until G004 re-check + blind pass)
    with OUT_CAND_V5.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(out_rows)

    # Write v5 human review log (50 triplets; G004 PENDING re-check)
    by_group: dict[str, dict[str, dict]] = defaultdict(dict)
    for row in out_rows:
        by_group[row["group_id"]][row["linguistic_representation"]] = row

    log_cols = list(rev_v4_rows[0].keys())
    with OUT_LOG_V5.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=log_cols)
        w.writeheader()
        for gid in sorted(by_group.keys()):
            g = by_group[gid]
            orig = rev_v4_map[gid]
            p_sum = "; ".join(f"{rp}:{g[rp]['generation_method']}" for rp in ["gurmukhi", "romanized", "code_mixed"])
            g_flags = []
            for rp in ["gurmukhi", "romanized", "code_mixed"]:
                fl = screen_representation_v3(g[rp]["text"], rp)
                if fl:
                    g_flags.append(f"{rp}:{','.join(fl)}")
            row_log = dict(orig)
            row_log["gurmukhi_text"] = g["gurmukhi"]["text"]
            row_log["romanized_text"] = g["romanized"]["text"]
            row_log["code_mixed_text"] = g["code_mixed"]["text"]
            row_log["provenance_summary"] = p_sum
            row_log["qa_v3_flags"] = "; ".join(g_flags) if g_flags else "PASS"
            row_log["training_eligibility"] = "NOT_APPROVED_FOR_TRAINING"
            row_log["reviewer_id"] = REVIEWER_ID

            if gid == "G004":
                row_log["representation_correctness_ok"] = ""
                row_log["human_decision"] = "PENDING"
                row_log["review_timestamp"] = ""
                row_log["reviewer_notes"] = (
                    f"v5 updated G004:gurmukhi at {now_ist} (AI suggestion); awaiting human re-check. "
                    f"Prev v4 note: {orig['reviewer_notes']}"
                )
            else:
                row_log["review_timestamp"] = V4_FILE_LAST_WRITE_IST
                row_log["reviewer_notes"] = (
                    f"Carried from pilot_human_review_completed_v4.csv "
                    f"(timestamp={V4_FILE_LAST_WRITE_IST} from file LastWriteTime)."
                )
            w.writerow(row_log)

    # Write v5 stratified 30-utterance blind sheet (new seed=20261225, new opaque IDs BLV5_01..30)
    rng = random.Random(BLIND_SEED_V5)
    intents = ["Admission", "Fees", "Examination", "Hostel", "Placement"]
    reps = ["gurmukhi", "romanized", "code_mixed"]
    buckets: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in out_rows:
        buckets[(row["intent"], row["linguistic_representation"])].append(row)
    selected = []
    for intent in intents:
        for rp in reps:
            pool = list(buckets[(intent, rp)])
            rng.shuffle(pool)
            selected.extend(pool[:2])
    rng.shuffle(selected)

    key_items = {}
    with OUT_BLIND_V5.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["blind_id", "text", "reannotated_intent", "reannotated_representation"])
        w.writeheader()
        for i, item in enumerate(selected, start=1):
            bid = f"BLV5_{i:02d}"
            key_items[bid] = {
                "sample_id": item["sample_id"],
                "group_id": item["group_id"],
                "orig_intent": item["intent"],
                "orig_representation": item["linguistic_representation"],
                "ai_assisted": item["ai_assisted"],
                "generation_method": item["generation_method"],
            }
            w.writerow({"blind_id": bid, "text": item["text"], "reannotated_intent": "", "reannotated_representation": ""})

    OUT_KEY_V5.write_text(
        json.dumps(
            {
                "assessment_type": "intra_annotator_consistency",
                "source_candidate": OUT_CAND_V5.name,
                "sampling_seed": BLIND_SEED_V5,
                "opaque_id_prefix": "BLV5_",
                "cooling_off_target_hours": 24,
                "generated_at_ist": now_ist,
                "status": "PREPARED_AWAITING_24H_COOLING_OFF_AND_HUMAN_REANNOTATION",
                "items": key_items,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            {
                "generated_at_ist": now_ist,
                "total_rows": len(out_rows),
                "changed_rows": changed_count,
                "provenance_counts_v5": dict(prov_counts),
                "qa_v3_flag_count": len(qa_flags),
                "qa_v3_flags": qa_flags,
                "normalized_duplicates": dups,
                "blind_rows": len(selected),
                "blind_seed": BLIND_SEED_V5,
                "cand_v5_sha256": hashlib.sha256(OUT_CAND_V5.read_bytes()).hexdigest(),
                "log_v5_sha256": hashlib.sha256(OUT_LOG_V5.read_bytes()).hexdigest(),
                "blind_v5_sha256": hashlib.sha256(OUT_BLIND_V5.read_bytes()).hexdigest(),
                "key_v5_sha256": hashlib.sha256(OUT_KEY_V5.read_bytes()).hexdigest(),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
