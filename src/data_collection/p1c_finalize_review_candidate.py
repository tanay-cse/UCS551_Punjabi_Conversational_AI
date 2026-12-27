"""Build finalized P1-C review candidate v4, 7-criteria human review worksheet v4,
and blind re-annotation v4 sheet + separate key (NO training approval, NO splits).

Preserves all raw datasets, previous worksheets, provenance records, and frozen artifacts.
"""

import csv
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "data_collection"))

from hybrid_provenance import load_schema_v2  # noqa: E402
from human_completion_v3 import REP_TO_COL  # noqa: E402
from representation_qa_v3 import screen_representation_v3  # noqa: E402

COMPLETED_CSV = ROOT / "data/raw/pilot_human_completed_v3.csv"
AUDIT_CSV = ROOT / "results/p1c/p1c_field_level_provenance_audit.csv"
DECISIONS_CSV = ROOT / "data/processed/pilot_flagged_revisions_proposed_v4.csv"  # newer user-edited copy (04:18:56)

OUT_CAND_V4 = ROOT / "data/processed/pilot_review_candidate_v4.csv"
OUT_REVIEW_V4 = ROOT / "data/processed/pilot_human_review_worksheet_v4.csv"
OUT_BLIND_V4 = ROOT / "data/processed/pilot_blind_reannotation_v4.csv"
OUT_KEY_V4 = ROOT / "data/processed/pilot_blind_key_v4_DO_NOT_OPEN.json"


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s\u0A00-\u0A7F]", "", text.lower())).strip()


def main() -> None:
    schema = load_schema_v2()
    req_cols = schema["required_columns"]

    with COMPLETED_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        comp_rows = list(csv.DictReader(f))
    with AUDIT_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        audit_map = {(r["group_id"], r["representation"]): r for r in csv.DictReader(f)}
    with DECISIONS_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        rev_decisions = {(r["group_id"].strip(), r["representation"].strip()): r for r in csv.DictReader(f)}

    out_rows: list[dict[str, str]] = []
    prov_counts: Counter[str] = Counter()
    qa_flags_all: list[tuple[str, str, list[str]]] = []
    sample_idx = 1
    human_only_groups: list[str] = []

    for r in comp_rows:
        gid = r["group_id"].strip()
        fam = r["scenario_family_id"].strip()
        intent = r["intent"].strip()
        all_human = True

        for rep, col in REP_TO_COL:
            text = r[col]
            aud = audit_map[(gid, rep)]
            res_status = aud["resolution_status"]
            rev = rev_decisions.get((gid, rep))

            # Apply user's confirmed G001 provenance & accepted flagged revisions
            accepted_ai_rev = False
            notes = ""
            if rev and rev["human_decision"].strip().upper() == "ACCEPT REVISION":
                if rev["proposed_text"] != text:
                    notes = f"accepted_ai_proposed_revision; prev={text}"
                    text = rev["proposed_text"]
                    accepted_ai_rev = True
                else:
                    notes = "accepted_existing_v4_ai_revision"

            # Determine exact provenance category (never relabel AI as human)
            if (gid, rep) in {("G001", "romanized"), ("G001", "code_mixed")}:
                cat = "ai_generated"
                src_type = "ai_generated_or_assisted"
                gen_method = "ai_rewrite_unedited"
                ai_flag = "True"
                is_self = "False"
                gen_model = "in_session_ai_trial_confirmed_by_user"
                gen_run = "TRIAL_P1B_20261222_01_OR_USER_CONFIRMED"
                gen_prompt = "prompt_rewrite_v1.0"
                all_human = False
                notes = (notes + "; user_confirmed_ai_generated").strip("; ")
            elif accepted_ai_rev:
                cat = "human_authored_with_ai_editing"
                src_type = "ai_generated_or_assisted"
                gen_method = "ai_rewrite_human_edited"
                ai_flag = "True"
                is_self = "False"
                gen_model = "assistant_proposed_v4_revision"
                gen_run = "P1C_FLAGGED_REVISIONS_V4"
                gen_prompt = "manual_adjudication_v4"
                all_human = False
            elif res_status == "ORIGINAL_MODIFIED_BY_V4_AI_REVISION":
                cat = "human_authored_with_ai_editing"
                src_type = "ai_generated_or_assisted"
                gen_method = "ai_rewrite_human_edited"
                ai_flag = "True"
                is_self = "False"
                gen_model = "openai_chatgpt_plus_v4_revision"
                gen_run = "EXTERNAL_V4_AI_REVISION"
                gen_prompt = "external_v4_unspecified"
                all_human = False
            elif res_status in {"EXACT_MATCH_V3_AI_DRAFT", "EXACT_MATCH_V4_AI_REVISED_DRAFT"}:
                cat = "ai_generated"
                src_type = "ai_generated_or_assisted"
                gen_method = "ai_rewrite_unedited" if res_status == "EXACT_MATCH_V3_AI_DRAFT" else "ai_rewrite_human_edited"
                ai_flag = "True"
                is_self = "False"
                gen_model = "openai_chatgpt_plus_external"
                gen_run = "EXTERNAL_V3_AI_DRAFT" if res_status == "EXACT_MATCH_V3_AI_DRAFT" else "EXTERNAL_V4_AI_REVISION"
                gen_prompt = "external_unspecified"
                all_human = False
            else:
                cat = "independently_human_authored"
                src_type = "human_self_authored_elicited"
                gen_method = "human_independent"
                ai_flag = "False"
                is_self = "True"
                gen_model = "none"
                gen_run = "none"
                gen_prompt = "none"

            prov_counts[cat] += 1
            fl = screen_representation_v3(text, rep)
            if fl:
                qa_flags_all.append((gid, rep, fl))

            out_rows.append(
                {
                    "sample_id": f"S{sample_idx:04d}",
                    "group_id": gid,
                    "scenario_family_id": fam,
                    "text": text,
                    "intent": intent,
                    "linguistic_representation": rep,
                    "author_id": "researcher_01",
                    "source_type": src_type,
                    "source_reference": r["source_reference"].strip(),
                    "is_self_authored": is_self,
                    "annotation_status": "pilot_authored",
                    "review_status": "pending",
                    "scenario_topic": r["scenario_topic"].strip(),
                    "speech_act": r["speech_act"].strip(),
                    "annotation_method": "guideline_authored",
                    "annotator_id": "researcher_01",
                    "created_at": "2026-12-24",
                    "generation_method": gen_method,
                    "ai_assisted": ai_flag,
                    "original_base_sample_id": "",
                    "generation_model": gen_model,
                    "generation_run_id": gen_run,
                    "generation_prompt_version": gen_prompt,
                    "human_review_status": "PENDING",
                    "human_reviewer_id": "",
                    "review_timestamp": "",
                    "review_notes": notes,
                }
            )
            sample_idx += 1

        if all_human:
            human_only_groups.append(gid)

    # Check normalized duplicates across the finalized candidate (especially G021!)
    norm_seen: dict[str, list[str]] = defaultdict(list)
    for row in out_rows:
        norm_seen[_norm(row["text"])].append(f"{row['group_id']}:{row['linguistic_representation']}")
    dups = [v for v in norm_seen.values() if len(v) > 1]

    # Write 27-col long-format review candidate (NOT_APPROVED_FOR_TRAINING)
    OUT_CAND_V4.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CAND_V4.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=req_cols)
        w.writeheader()
        w.writerows(out_rows)

    # Write 50-triplet human review worksheet v4 (all 7 criteria PENDING)
    by_group: dict[str, dict[str, dict]] = defaultdict(dict)
    for row in out_rows:
        by_group[row["group_id"]][row["linguistic_representation"]] = row

    review_cols = [
        "group_id", "scenario_family_id", "intent",
        "gurmukhi_text", "romanized_text", "code_mixed_text",
        "provenance_summary", "qa_v3_flags", "training_eligibility",
        "meaning_equivalence_ok", "intent_preservation_ok", "representation_correctness_ok",
        "naturalness_ok", "grammatical_acceptability_ok", "no_new_facts_ok", "no_pii_ok",
        "human_decision", "reviewer_id", "review_timestamp", "reviewer_notes",
    ]
    with OUT_REVIEW_V4.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=review_cols)
        w.writeheader()
        for gid in sorted(by_group.keys()):
            g = by_group[gid]
            p_sum = "; ".join(f"{rp}:{g[rp]['generation_method']}" for rp in ["gurmukhi", "romanized", "code_mixed"])
            g_flags = []
            for rp in ["gurmukhi", "romanized", "code_mixed"]:
                fl = screen_representation_v3(g[rp]["text"], rp)
                if fl:
                    g_flags.append(f"{rp}:{','.join(fl)}")
            w.writerow({
                "group_id": gid,
                "scenario_family_id": g["gurmukhi"]["scenario_family_id"],
                "intent": g["gurmukhi"]["intent"],
                "gurmukhi_text": g["gurmukhi"]["text"],
                "romanized_text": g["romanized"]["text"],
                "code_mixed_text": g["code_mixed"]["text"],
                "provenance_summary": p_sum,
                "qa_v3_flags": "; ".join(g_flags) if g_flags else "PASS",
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

    # Write stratified 30-utterance blind sheet v4 (6/intent, 10/rep, seed=42)
    rng = random.Random(42)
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

    key = {}
    with OUT_BLIND_V4.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["blind_id", "text", "reannotated_intent", "reannotated_representation"])
        w.writeheader()
        for i, item in enumerate(selected, start=1):
            bid = f"BLIND_{i:02d}"
            key[bid] = {
                "sample_id": item["sample_id"],
                "group_id": item["group_id"],
                "orig_intent": item["intent"],
                "orig_representation": item["linguistic_representation"],
                "ai_assisted": item["ai_assisted"],
                "generation_method": item["generation_method"],
            }
            w.writerow({"blind_id": bid, "text": item["text"], "reannotated_intent": "", "reannotated_representation": ""})
    OUT_KEY_V4.write_text(json.dumps({
        "assessment_type": "intra_annotator_consistency",
        "source_candidate": str(OUT_CAND_V4.name),
        "sampling_seed": 42,
        "cooling_off_target_hours": 24,
        "status": "PREPARED_AWAITING_24H_COOLING_OFF_AND_HUMAN_REANNOTATION",
        "items": key,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = {
        "candidate_rows": len(out_rows),
        "provenance_counts_in_v4_candidate": dict(prov_counts),
        "human_only_3rep_groups_in_v4": human_only_groups,
        "human_only_3rep_group_count": len(human_only_groups),
        "qa_v3_flag_count": len(qa_flags_all),
        "qa_v3_flags": qa_flags_all,
        "normalized_duplicates": dups,
        "candidate_sha256": hashlib.sha256(OUT_CAND_V4.read_bytes()).hexdigest(),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
