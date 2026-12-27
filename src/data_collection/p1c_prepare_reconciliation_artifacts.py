"""Generate P1-C reconciliation artifacts without modifying any raw or frozen files:

- T4: data/processed/pilot_flagged_revisions_proposed_v4.csv
- T6: data/templates/pilot_human_completion_v3_blank.csv (clean regenerated blank template)
- T7: data/processed/pilot_human_review_worksheet_v3.csv (all 7 criteria, PENDING, NOT_APPROVED_FOR_TRAINING)
- T8: data/processed/pilot_blind_reannotation_v3.csv + data/processed/pilot_blind_key_v3_DO_NOT_OPEN.json
"""

import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "data_collection"))

from human_completion_v3 import REP_TO_COL, generate_completion_worksheet_v3  # noqa: E402
from representation_qa_v3 import screen_representation_v3  # noqa: E402

BASE_CSV = ROOT / "data/raw/pilot_hybrid_human_base_v1.csv"
COMPLETED_CSV = ROOT / "data/raw/pilot_human_completed_v3.csv"
AUDIT_CSV = ROOT / "results/p1c/p1c_field_level_provenance_audit.csv"

OUT_BLANK_TPL = ROOT / "data/templates/pilot_human_completion_v3_blank.csv"
OUT_FLAGGED_REV = ROOT / "data/processed/pilot_flagged_revisions_proposed_v4.csv"
OUT_REVIEW_V3 = ROOT / "data/processed/pilot_human_review_worksheet_v3.csv"
OUT_BLIND_CSV = ROOT / "data/processed/pilot_blind_reannotation_v3.csv"
OUT_BLIND_KEY = ROOT / "data/processed/pilot_blind_key_v3_DO_NOT_OPEN.json"


def main() -> None:
    # T6: Separately versioned blank completion template (does NOT overwrite pilot_human_completion_v3.csv)
    tpl_stats = generate_completion_worksheet_v3(BASE_CSV, OUT_BLANK_TPL)
    print("T6_BLANK_TEMPLATE:", tpl_stats["remaining_blank_fields"], "blank fields at", OUT_BLANK_TPL)

    with COMPLETED_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        comp_rows = list(csv.DictReader(f))
    comp_map = {r["group_id"].strip(): r for r in comp_rows}

    with AUDIT_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        audit_map = {(r["group_id"], r["representation"]): r for r in csv.DictReader(f)}

    # T4: Proposed revisions for flagged groups (all AI proposals marked ai_assisted=True, PENDING)
    proposals = [
        ("G002", "romanized", "Ki pravesh pariksha vich mere eh ank daakhle layi yog hon vaaste kafi han?",
         "Replaces English loanwords (entrance exam, score, admission, qualify) with Punjabi vocabulary while keeping the same eligibility ask.",
         "AI_PROPOSED_CORRECTION_PENDING_HUMAN_DECISION"),
        ("G013", "romanized", "Bhugtaan portal raahi vishavvidyala ya pariksha fees online kiwen jama karwayiye?",
         "Reduces English density (payment, university, exam) while retaining acceptable Romanization variant 'kiwen' and natural phrasing.",
         "AI_PROPOSED_CORRECTION_PENDING_HUMAN_DECISION"),
        ("G005", "romanized", comp_map["G005"]["romanized_text"],
         "Previously modified from original ('Admission verification layi kehde original documents...') to v4 AI revision; preserve original in audit log and confirm decision.",
         "ORIGINAL_MODIFIED_BY_V4_AI_REVISION_NEEDS_DECISION"),
        ("G007", "gurmukhi", comp_map["G007"]["gurmukhi_text"],
         "Previously modified from original ('ਐਡਮਿਸ਼ਨ ਕਾਊਂਸਲਿੰਗ ਦਾ ਅਗਲਾ ਰਾਊਂਡ ਕਦੋਂ ਹੋਵੇਗਾ?') to v4 AI revision; preserve original and confirm decision.",
         "ORIGINAL_MODIFIED_BY_V4_AI_REVISION_NEEDS_DECISION"),
        ("G008", "romanized", comp_map["G008"]["romanized_text"],
         "Previously modified from original ('Counseling ton baad ih kiwen check kariye...') to v4 AI revision; preserve original and confirm decision.",
         "ORIGINAL_MODIFIED_BY_V4_AI_REVISION_NEEDS_DECISION"),
        ("G021", "romanized", "Aakhri samastar diyan parikhyaawan di samaan-saarni kadon jaari hovegi?",
         "Resolves normalized duplicate with G021:code_mixed by restoring Punjabi lexicon in Latin script while keeping G021:code_mixed genuinely code-mixed.",
         "AI_PROPOSED_CORRECTION_PENDING_HUMAN_DECISION"),
        ("G014", "code_mixed", comp_map["G014"]["code_mixed_text"],
         "No change needed: prior QA v1 flag was a false positive; valid Punjabi-English code-mixed.",
         "NO_CHANGE_KEEP_EXISTING"),
        ("G017", "code_mixed", comp_map["G017"]["code_mixed_text"],
         "No change needed: prior QA v1 flag was a false positive; valid Punjabi-English code-mixed.",
         "NO_CHANGE_KEEP_EXISTING"),
        ("G020", "gurmukhi", comp_map["G020"]["gurmukhi_text"],
         "No change needed: danda '।' is valid shared Indic punctuation (cleared by representation_qa_v3.py).",
         "NO_CHANGE_KEEP_EXISTING"),
        ("G049", "gurmukhi", comp_map["G049"]["gurmukhi_text"],
         "No change needed: 'NOC' is an approved protected academic acronym.",
         "NO_CHANGE_KEEP_EXISTING"),
    ]
    rev_cols = [
        "group_id", "representation", "previous_text", "proposed_text",
        "reason", "provenance", "ai_assisted", "semantic_equivalence_impact", "human_decision",
    ]
    OUT_FLAGGED_REV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_FLAGGED_REV.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rev_cols)
        w.writeheader()
        for gid, rep, prop_txt, reason, prov in proposals:
            curr_txt = comp_map[gid][f"{rep}_text"]
            is_ai = "True" if prov.startswith("AI_PROPOSED") or "V4_AI" in prov else "False"
            impact = "None — preserves same primary actionable need" if "NO_CHANGE" in prov else "Verify exact intent/meaning equivalence before accepting"
            w.writerow({
                "group_id": gid,
                "representation": rep,
                "previous_text": curr_txt,
                "proposed_text": prop_txt,
                "reason": reason,
                "provenance": prov,
                "ai_assisted": is_ai,
                "semantic_equivalence_impact": impact,
                "human_decision": "PENDING",
            })
    print("T4_FLAGGED_REVISIONS:", len(proposals), "rows at", OUT_FLAGGED_REV)

    # T7: 7-criterion human review worksheet (all 50 triplets, PENDING, NOT_APPROVED_FOR_TRAINING)
    review_cols = [
        "group_id", "scenario_family_id", "intent",
        "gurmukhi_text", "romanized_text", "code_mixed_text",
        "provenance_summary", "qa_v3_flags", "training_eligibility",
        "meaning_equivalence_ok", "intent_preservation_ok", "representation_correctness_ok",
        "naturalness_ok", "grammatical_acceptability_ok", "no_new_facts_ok", "no_pii_ok",
        "human_decision", "reviewer_id", "review_timestamp", "reviewer_notes",
    ]
    with OUT_REVIEW_V3.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=review_cols)
        w.writeheader()
        for r in comp_rows:
            gid = r["group_id"].strip()
            p_sum = "; ".join(f"{rp}:{audit_map[(gid, rp)]['proposed_provenance']}" for rp, _ in REP_TO_COL)
            all_flags = []
            for rp, col in REP_TO_COL:
                fl = screen_representation_v3(r[col], rp)
                if fl:
                    all_flags.append(f"{rp}:{','.join(fl)}")
            # Mark NOT_APPROVED_FOR_TRAINING until provenance & human review are finalized
            w.writerow({
                "group_id": gid,
                "scenario_family_id": r["scenario_family_id"].strip(),
                "intent": r["intent"].strip(),
                "gurmukhi_text": r["gurmukhi_text"],
                "romanized_text": r["romanized_text"],
                "code_mixed_text": r["code_mixed_text"],
                "provenance_summary": p_sum,
                "qa_v3_flags": "; ".join(all_flags) if all_flags else "PASS",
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
    print("T7_REVIEW_WORKSHEET:", len(comp_rows), "triplets at", OUT_REVIEW_V3)

    # T8: Stratified 30-utterance blind re-annotation (6 per intent, 10 per representation, seed=42)
    rng = random.Random(42)
    intents = ["Admission", "Fees", "Examination", "Hostel", "Placement"]
    reps = ["gurmukhi", "romanized", "code_mixed"]
    # Exact 2 per (intent, rep) cell => 5*2=10 per rep, 3*2=6 per intent => 30 total
    buckets: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in comp_rows:
        gid = r["group_id"].strip()
        for rp, col in REP_TO_COL:
            buckets[(r["intent"].strip(), rp)].append({
                "group_id": gid,
                "intent": r["intent"].strip(),
                "representation": rp,
                "text": r[col],
                "proposed_provenance": audit_map[(gid, rp)]["proposed_provenance"],
            })
    selected = []
    for intent in intents:
        for rp in reps:
            pool = list(buckets[(intent, rp)])
            rng.shuffle(pool)
            selected.extend(pool[:2])
    rng.shuffle(selected)

    key = {}
    with OUT_BLIND_CSV.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["blind_id", "text", "reannotated_intent", "reannotated_representation"])
        w.writeheader()
        for i, item in enumerate(selected, start=1):
            bid = f"BLIND_{i:02d}"
            key[bid] = {
                "group_id": item["group_id"],
                "orig_intent": item["intent"],
                "orig_representation": item["representation"],
                "proposed_provenance": item["proposed_provenance"],
            }
            w.writerow({
                "blind_id": bid,
                "text": item["text"],
                "reannotated_intent": "",
                "reannotated_representation": "",
            })
    OUT_BLIND_KEY.write_text(json.dumps({
        "assessment_type": "intra_annotator_consistency",
        "sampling_seed": 42,
        "cooling_off_target_hours": 24,
        "status": "PREPARED_AWAITING_24H_COOLING_OFF_AND_HUMAN_REANNOTATION",
        "items": key,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("T8_BLIND_SHEET:", len(selected), "rows at", OUT_BLIND_CSV, "| key at", OUT_BLIND_KEY)


if __name__ == "__main__":
    main()
