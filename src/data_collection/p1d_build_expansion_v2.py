"""Build P1-D expansion_100_human_v2.csv & G062/G126 re-review sheet (preserving all v1 originals)."""

import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "data_collection"))

from p1d_validate_expansion import INTENT_KEYWORDS, cos, ng_vec, norm  # noqa: E402
from representation_qa_v4 import screen_representation_v4  # noqa: E402

EXP_V1 = ROOT / "data/raw/expansion_100_human_completed_v1.csv"
REV_V1 = ROOT / "data/processed/expansion_100_human_review_completed_v1.csv"
PILOT_V5 = ROOT / "data/processed/pilot_review_candidate_v5.csv"

OUT_V2 = ROOT / "data/processed/expansion_100_human_v2.csv"
OUT_REREV = ROOT / "data/processed/expansion_100_rereview_G062_G126_v2.csv"
OUT_QA = ROOT / "results/p1d/p1d_expansion_v2_qa_report.json"

REP_TO_COL = [("gurmukhi", "gurmukhi_text"), ("romanized", "romanized_text"), ("code_mixed", "code_mixed_text")]

# User's approved human-authored replacements (verbatim, zero AI writing/rewriting)
APPROVED_UPDATES = {
    "G062": {
        "gurmukhi_text": "ਮੈਂ 12ਵੀਂ ਦੀ ਪੜ੍ਹਾਈ ਕਿਸੇ ਹੋਰ ਸੂਬੇ ਤੋਂ ਕੀਤੀ ਹੈ, ਪਰ ਮੇਰੇ ਕੋਲ ਪੰਜਾਬ ਦਾ ਡੋਮੀਸਾਈਲ ਹੈ; ਕੀ ਮੈਂ ਪੰਜਾਬ ਕੋਟੇ ਤਹਿਤ ਦਾਖ਼ਲਾ ਲੈ ਸਕਦਾ ਹਾਂ?",
        "romanized_text": "Main 12vi di padhaai kise hor soobe ton keeti hai, par mere kol Punjab da domicile hai; ki main Punjab kote tehat daakhla lai sakda haan?",
        "code_mixed_text": "Main 12th kisi hor state ton kiti hai, par mere kol Punjab domicile hai; ki main Punjab quota vich admission lai sakda haan?",
    },
    "G126": {
        "gurmukhi_text": "ਮੈਂ ਸਿੰਗਲ ਕਮਰੇ ਲਈ ਅਰਜ਼ੀ ਕਿਵੇਂ ਦੇ ਸਕਦਾ ਹਾਂ?",
        "romanized_text": "Main single kamre layi arzi kiwen de sakda haan?",
        "code_mixed_text": "Main single room layi request kiwen kar sakda haan?",
    },
}

# AI-assisted proposed metadata (scenario_topic, speech_act) — PENDING user approval
PROPOSED_META = {
    "G051": ("branch_change_process", "procedural"), "G052": ("late_migration_certificate", "yes_no"),
    "G053": ("category_certificate_validity", "wh_question"), "G054": ("sports_quota_documents", "wh_question"),
    "G055": ("nri_quota_eligibility", "wh_question"), "G056": ("waiting_list_movement", "wh_question"),
    "G057": ("seat_freeze_or_upgrade", "procedural"), "G058": ("medical_fitness_certificate", "yes_no"),
    "G059": ("orientation_day_date", "wh_question"), "G060": ("student_id_card_issuance", "procedural"),
    "G061": ("inter_university_transfer", "yes_no"), "G062": ("punjab_domicile_quota_eligibility", "yes_no"),
    "G063": ("photo_signature_upload_error", "problem_report"), "G064": ("missed_entrance_12th_basis", "yes_no"),
    "G065": ("multiple_branches_one_form", "yes_no"), "G066": ("reporting_day_documents", "wh_question"),
    "G067": ("gap_antiragging_affidavit", "procedural"), "G068": ("pg_direct_admission_rules", "wh_question"),
    "G069": ("medical_late_reporting", "problem_report"), "G070": ("temporary_original_docs_passport", "procedural"),
    "G071": ("convocation_fee_payment", "wh_question"), "G072": ("duplicate_fee_receipt", "procedural"),
    "G073": ("library_fine_payment", "procedural"), "G074": ("scholarship_renewal_cgpa", "wh_question"),
    "G075": ("scholarship_credit_delay", "problem_report"), "G076": ("portal_wrong_fee_amount", "problem_report"),
    "G077": ("fee_deadline_extension", "yes_no"), "G078": ("branchwise_fee_structure", "wh_question"),
    "G079": ("education_loan_estimate_letter", "procedural"), "G080": ("demand_draft_fee_payment", "procedural"),
    "G081": ("international_fee_payment", "procedural"), "G082": ("ews_fee_concession", "procedural"),
    "G083": ("hostel_vacate_fee_refund", "procedural"), "G084": ("reevaluation_fee_amount", "wh_question"),
    "G085": ("branch_change_fee_impact", "yes_no"), "G086": ("tax_sponsor_fee_certificate", "procedural"),
    "G087": ("seat_upgrade_fee_adjustment", "procedural"), "G088": ("nodues_pending_payment", "procedural"),
    "G089": ("internship_semester_fees", "yes_no"), "G090": ("post_payment_scholarship_refund", "wh_question"),
    "G091": ("exam_scribe_extra_time", "procedural"), "G092": ("grace_marks_rules", "wh_question"),
    "G093": ("semester_result_date", "wh_question"), "G094": ("practical_exam_schedule", "wh_question"),
    "G095": ("internal_marks_dispute", "problem_report"), "G096": ("calculator_exam_rules", "wh_question"),
    "G097": ("exam_centre_location", "wh_question"), "G098": ("datesheet_postponement_notice", "wh_question"),
    "G099": ("mst_syllabus_coverage", "wh_question"), "G100": ("internal_external_weightage", "wh_question"),
    "G101": ("smartwatch_mobile_ban", "yes_no"), "G102": ("forgot_id_card_exam_day", "problem_report"),
    "G103": ("extra_answer_sheet_process", "yes_no"), "G104": ("umc_case_appeal", "problem_report"),
    "G105": ("late_exam_entry_rule", "yes_no"), "G106": ("backlog_with_next_semester", "yes_no"),
    "G107": ("project_viva_date", "wh_question"), "G108": ("lost_duplicate_marksheet", "problem_report"),
    "G109": ("cgpa_to_percentage_conversion", "procedural"), "G110": ("missed_lab_reattempt", "problem_report"),
    "G111": ("night_medical_help", "wh_question"), "G112": ("parcel_collection_timings", "wh_question"),
    "G113": ("bicycle_vehicle_parking", "wh_question"), "G114": ("room_pest_complaint", "problem_report"),
    "G115": ("water_cooler_repair", "problem_report"), "G116": ("room_cleaning_schedule", "wh_question"),
    "G117": ("vacation_hostel_stay", "yes_no"), "G118": ("lost_room_key", "problem_report"),
    "G119": ("hot_water_complaint", "problem_report"), "G120": ("fan_repair_timeline", "problem_report"),
    "G121": ("parent_visitor_rules", "wh_question"), "G122": ("roommate_issue_complaint", "problem_report"),
    "G123": ("preferred_roommate_choice", "yes_no"), "G124": ("block_wifi_complaint", "problem_report"),
    "G125": ("power_backup_availability", "yes_no"), "G126": ("single_room_request", "procedural"),
    "G127": ("theft_room_report", "problem_report"), "G128": ("furniture_replacement_request", "problem_report"),
    "G129": ("night_food_delivery_rules", "yes_no"), "G130": ("common_room_gym_timings", "wh_question"),
    "G131": ("second_offer_reapply_rule", "yes_no"), "G132": ("offer_decline_process", "procedural"),
    "G133": ("placement_cell_contact", "wh_question"), "G134": ("resume_update_after_submit", "yes_no"),
    "G135": ("aptitude_test_schedule", "wh_question"), "G136": ("mock_interview_sessions", "yes_no"),
    "G137": ("placement_dress_code", "wh_question"), "G138": ("package_stipend_info", "wh_question"),
    "G139": ("company_branch_eligibility", "wh_question"), "G140": ("missed_ppt_sit_drive", "yes_no"),
    "G141": ("online_test_tech_failure", "problem_report"), "G142": ("placement_season_registration", "procedural"),
    "G143": ("active_backlog_placement", "yes_no"), "G144": ("portal_cgpa_update", "procedural"),
    "G145": ("joining_offer_delay", "problem_report"), "G146": ("internship_ppo_drive_impact", "yes_no"),
    "G147": ("gd_interview_prep_training", "yes_no"), "G148": ("interview_exam_clash", "problem_report"),
    "G149": ("drive_skip_penalty", "wh_question"), "G150": ("post_graduation_placement_support", "yes_no"),
}


def main() -> None:
    with EXP_V1.open("r", encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f)
        base_cols = r.fieldnames or []
        rows = list(r)
    with REV_V1.open("r", encoding="utf-8-sig", newline="") as f:
        rev_map = {x["group_id"].strip(): x for x in csv.DictReader(f)}
    with PILOT_V5.open("r", encoding="utf-8", newline="") as f:
        pilot_rows = list(csv.DictReader(f))

    extra_cols = ["metadata_origin", "metadata_approval_status", "review_status_v2", "limitation_note"]
    out_cols = base_cols + extra_cols

    out_rows = []
    qa_flags = []
    mixup_flags = []
    for r in rows:
        row = dict(r)
        gid = row["group_id"].strip()
        if gid in APPROVED_UPDATES:
            row.update(APPROVED_UPDATES[gid])
            row["notes"] = "Updated 2026-12-27 with researcher-authored replacement (zero AI writing/rewriting); awaiting re-review."
            row["review_status_v2"] = "PENDING_REREVIEW"
        else:
            row["review_status_v2"] = rev_map[gid]["human_decision"].strip()
        topic, act = PROPOSED_META[gid]
        row["scenario_topic"] = topic
        row["speech_act"] = act
        row["metadata_origin"] = "ai_assisted_proposed_metadata"
        row["metadata_approval_status"] = "PENDING"
        row["limitation_note"] = (
            "Kept unchanged per researcher decision; English loanwords (Company, package, stipend) in romanized row recorded as boundary limitation."
            if gid == "G138" else
            ("Kept unchanged; PPO added to PROTECTED_ACRONYMS_V4." if gid == "G146" else "")
        )
        for rep, col in REP_TO_COL:
            fl = screen_representation_v4(row[col], rep)
            if fl:
                qa_flags.append({"group_id": gid, "rep": rep, "flags": fl, "text": row[col]})
        combined = " ".join(row[c].lower() for _, c in REP_TO_COL)
        other = {k: [kw for kw in kws if kw in combined] for k, kws in INTENT_KEYWORDS.items() if k != row["intent"]}
        other = {k: v for k, v in other.items() if v}
        if other:
            mixup_flags.append({"group_id": gid, "intent": row["intent"], "other": other})
        out_rows.append(row)

    # Duplicate & pilot overlap checks
    exp_vecs = [(r["group_id"], r["scenario_family_id"], r["intent"], rep, r[col], ng_vec(r[col])) for r in out_rows for rep, col in REP_TO_COL]
    norm_seen = {}
    exact_dups = []
    for g, f_, i, rp, txt, _ in exp_vecs:
        nk = norm(txt)
        if nk in norm_seen:
            exact_dups.append((norm_seen[nk], f"{g}:{rp}"))
        else:
            norm_seen[nk] = f"{g}:{rp}"

    near_dups = []
    for i in range(len(exp_vecs)):
        for j in range(i + 1, len(exp_vecs)):
            a, b = exp_vecs[i], exp_vecs[j]
            if a[0] == b[0] or a[3] != b[3]:
                continue
            s = cos(a[5], b[5])
            if s > 0.85:
                near_dups.append({"a": f"{a[0]}:{a[3]}", "b": f"{b[0]}:{b[3]}", "cos": round(s, 4)})

    pilot_vecs = [(p["group_id"], p["linguistic_representation"], p["text"], ng_vec(p["text"])) for p in pilot_rows]
    pilot_overlap = []
    for g, f_, i, rp, txt, vec in exp_vecs:
        for pg, prp, ptxt, pvec in pilot_vecs:
            if rp == prp and cos(vec, pvec) > 0.85:
                pilot_overlap.append({"exp": f"{g}:{rp}", "pilot": f"{pg}:{prp}", "cos": round(cos(vec, pvec), 4)})

    with OUT_V2.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=out_cols)
        w.writeheader()
        w.writerows(out_rows)

    # Short re-review sheet for G062 and G126
    rerev_cols = [
        "group_id", "scenario_family_id", "intent", "split_pool_reservation",
        "scenario_topic", "speech_act",
        "gurmukhi_text", "romanized_text", "code_mixed_text",
        "qa_v4_flags", "meaning_equivalence_ok", "intent_preservation_ok",
        "representation_correctness_ok", "naturalness_ok", "grammatical_acceptability_ok",
        "no_new_facts_ok", "no_pii_ok", "human_decision", "reviewer_id",
        "review_timestamp", "reviewer_notes",
    ]
    with OUT_REREV.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rerev_cols)
        w.writeheader()
        for r in out_rows:
            if r["group_id"] not in {"G062", "G126"}:
                continue
            gf = [f"{rp}:{','.join(screen_representation_v4(r[col], rp))}" for rp, col in REP_TO_COL if screen_representation_v4(r[col], rp)]
            w.writerow({
                "group_id": r["group_id"], "scenario_family_id": r["scenario_family_id"],
                "intent": r["intent"], "split_pool_reservation": r["split_pool_reservation"],
                "scenario_topic": r["scenario_topic"], "speech_act": r["speech_act"],
                "gurmukhi_text": r["gurmukhi_text"], "romanized_text": r["romanized_text"],
                "code_mixed_text": r["code_mixed_text"], "qa_v4_flags": "; ".join(gf) if gf else "PASS",
                "meaning_equivalence_ok": "", "intent_preservation_ok": "",
                "representation_correctness_ok": "", "naturalness_ok": "",
                "grammatical_acceptability_ok": "", "no_new_facts_ok": "", "no_pii_ok": "",
                "human_decision": "PENDING", "reviewer_id": "", "review_timestamp": "", "reviewer_notes": "",
            })

    report = {
        "v2_rows": len(out_rows),
        "v2_sha256": hashlib.sha256(OUT_V2.read_bytes()).hexdigest(),
        "speech_act_dist": dict(Counter(r["speech_act"] for r in out_rows)),
        "qa_v4_flag_count": len(qa_flags),
        "qa_v4_flags": qa_flags,
        "exact_dups": exact_dups,
        "near_dups_gt_0.85": near_dups,
        "pilot_overlap_gt_0.85": pilot_overlap,
        "g062_g126_in_mixup_flags": [m for m in mixup_flags if m["group_id"] in {"G062", "G126"}],
        "total_keyword_hits": len(mixup_flags),
    }
    OUT_QA.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
