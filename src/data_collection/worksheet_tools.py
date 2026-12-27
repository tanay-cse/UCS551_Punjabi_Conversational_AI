"""Generate the 50-row human authoring worksheet and convert it to the 17-column schema.

AI-assisted scenario prompts are strictly separated from human-authored utterance
fields (gurmukhi_text, romanized_text, code_mixed_text), which remain blank until
authored by the human researcher.
"""

import argparse
import csv
import datetime as dt
from pathlib import Path

from generate_pilot_template import PILOT_SCENARIO_PLAN
from schema import REQUIRED_COLUMNS

WORKSHEET_COLUMNS = [
    "group_id",
    "intent",
    "scenario_family_id",
    "scenario_topic",
    "speech_act",
    "scenario_prompt_ai_assisted",
    "prompt_origin",
    "gurmukhi_text",
    "romanized_text",
    "code_mixed_text",
    "source_basis",
    "source_reference",
]

# AI-assisted scenario design prompts (NOT dataset utterances)
AI_SCENARIO_PROMPTS = {
    "eligibility_criteria": "Ask about minimum academic qualification or marks required to apply for a university degree.",
    "entrance_score_cutoff": "Ask whether a specific entrance exam score is sufficient to qualify for admission.",
    "application_deadline": "Ask for the last date to submit a new student admission application.",
    "online_portal_steps": "Ask how to register and fill out the admission form on the online portal.",
    "document_verification_list": "Ask which original documents must be brought during admission verification.",
    "original_certificate_issue": "Report that an original certificate is pending/delayed and ask what to do for admission.",
    "counseling_schedule": "Ask when the next round of admission counseling will take place.",
    "seat_allotment_status": "Ask how to check whether a seat has been allotted after counseling.",
    "lateral_entry_rules": "Ask if lateral entry admission directly into the second year is allowed.",
    "admission_cancellation_steps": "Ask how to withdraw or cancel an admission before classes begin.",
    "semester_tuition_amount": "Ask how much the tuition fee is for the upcoming semester.",
    "fee_payment_deadline": "Ask for the due date to pay semester fees without penalty.",
    "online_payment_portal": "Ask how to pay university or exam fees online via the payment portal.",
    "fee_receipt_download": "Report that the fee payment receipt did not generate after online payment.",
    "late_fee_fine_per_day": "Ask how much late-fee fine is charged per day after the due date.",
    "late_fee_waiver_request": "Ask whether a late-fee fine can be waived for a valid reason.",
    "scholarship_fee_concession": "Ask what scholarships or fee concessions are available for eligible students.",
    "post_matric_scholarship_docs": "Ask how to submit documents for a post-matric scholarship fee concession.",
    "admission_fee_refund_rules": "Ask about the refund rules if a student withdraws admission after paying fees.",
    "hostel_mess_fee_refund": "Report an issue requesting a refund of unused hostel or mess fees.",
    "semester_datesheet_release": "Ask when the final semester examination date sheet will be released.",
    "exam_timing_clash": "Report that two scheduled exams fall on the same date and time.",
    "admit_card_download": "Ask how to download the admit card or roll number slip before exams.",
    "roll_number_slip_error": "Report a spelling or subject error on the exam roll number slip.",
    "reappear_form_deadline": "Ask for the last date to submit a reappear or supplementary exam form.",
    "supplementary_exam_eligibility": "Ask whether a student can sit for a supplementary exam for a failed subject.",
    "cgpa_sgpa_conversion": "Ask how CGPA/SGPA is calculated or converted to percentage.",
    "revaluation_rechecking_steps": "Ask how to apply for revaluation or rechecking of an answer sheet.",
    "provisional_degree_apply": "Ask how to apply for a provisional degree certificate after passing.",
    "dmc_transcript_correction": "Report a mistake on the Detailed Marks Card (DMC) or transcript.",
    "hostel_room_allotment_basis": "Ask what criteria (merit, distance, etc.) are used for hostel room allotment.",
    "hostel_application_steps": "Ask how to apply online for a hostel room after admission.",
    "mess_timings_rules": "Ask about hostel mess breakfast/lunch/dinner timings or rules.",
    "mess_rebate_leave_rule": "Ask whether a mess bill rebate is available during long leave.",
    "hostel_gate_curfew_timings": "Ask about the hostel gate closing or curfew timings in the evening.",
    "night_out_pass_procedure": "Ask how to get permission or an out-pass to stay outside the hostel overnight.",
    "hostel_wifi_complaint": "Report that Wi-Fi is not working in the hostel block and ask how to fix it.",
    "room_maintenance_warden": "Report a maintenance issue (electricity/water/furniture) in the hostel room.",
    "hostel_room_change_request": "Ask whether it is possible to request a transfer to a different hostel room.",
    "hostel_vacating_clearance": "Ask about the clearance procedure for vacating a hostel room at year end.",
    "tpo_registration_steps": "Ask how to register with the Training and Placement Office (TPO).",
    "resume_format_verification": "Ask whether the resume format needs approval before campus drives.",
    "company_cgpa_cutoff": "Ask what minimum CGPA cutoff companies require for campus placement.",
    "active_backlog_eligibility": "Ask whether students with active backlogs can sit for placement drives.",
    "campus_drive_schedule": "Ask when upcoming campus placement drives are scheduled.",
    "interview_round_details": "Ask how many interview or assessment rounds a placement drive includes.",
    "summer_internship_training": "Ask how to apply or register for mandatory summer internship training.",
    "industrial_training_letter": "Ask where to obtain an official letter for external industrial training.",
    "off_campus_noc_request": "Ask how to get a No Objection Certificate (NOC) for an off-campus offer or internship.",
    "offer_letter_delay_issue": "Report that a company placement offer letter is delayed and ask for TPO help.",
}

SOURCE_BASIS_TO_TYPE = {
    "self_authored_scenario": "human_self_authored_elicited",
    "official_source_inspiration": "human_self_authored_elicited",
    "directly_sourced": "publicly_sourced",
}


def build_worksheet_rows() -> list[dict[str, str]]:
    """Build 50 empty worksheet rows (1 row per base-query group, grouped by intent)."""
    rows: list[dict[str, str]] = []
    group_idx = 1
    for intent, topics in PILOT_SCENARIO_PLAN.items():
        for fam_idx, (topic, speech_act) in enumerate(topics, start=1):
            rows.append(
                {
                    "group_id": f"G{group_idx:03d}",
                    "intent": intent,
                    "scenario_family_id": f"FAM_{intent.upper()[:3]}_{fam_idx:02d}",
                    "scenario_topic": topic,
                    "speech_act": speech_act,
                    "scenario_prompt_ai_assisted": AI_SCENARIO_PROMPTS[topic],
                    "prompt_origin": "ai_assisted_scenario_design",
                    "gurmukhi_text": "",
                    "romanized_text": "",
                    "code_mixed_text": "",
                    "source_basis": "self_authored_scenario",
                    "source_reference": "self_authored_scenario",
                }
            )
            group_idx += 1
    return rows


def generate_worksheet(output_csv: Path) -> int:
    """Write the 50-row UTF-8-BOM worksheet CSV for Excel/LibreOffice/VS Code friendliness."""
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    rows = build_worksheet_rows()
    with output_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=WORKSHEET_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def convert_worksheet_to_schema(
    worksheet_csv: Path,
    output_csv: Path,
    author_id: str = "researcher_01",
    created_at: str | None = None,
) -> int:
    """Convert a completed 50-row worksheet into the approved 17-column dataset CSV."""
    date_str = created_at or dt.date.today().isoformat()
    with worksheet_csv.open("r", encoding="utf-8-sig", newline="") as f:
        w_rows = list(csv.DictReader(f))

    out_rows: list[dict[str, str]] = []
    sample_idx = 1
    rep_fields = [
        ("gurmukhi", "gurmukhi_text"),
        ("romanized", "romanized_text"),
        ("code_mixed", "code_mixed_text"),
    ]

    for row in w_rows:
        basis = (row.get("source_basis") or "self_authored_scenario").strip()
        if basis not in SOURCE_BASIS_TO_TYPE:
            raise ValueError(
                f"Invalid source_basis '{basis}' in {row.get('group_id')}; "
                f"expected one of {sorted(SOURCE_BASIS_TO_TYPE)}"
            )
        source_type = SOURCE_BASIS_TO_TYPE[basis]
        source_ref = (row.get("source_reference") or "").strip() or basis
        is_self = "False" if source_type == "publicly_sourced" else "True"

        for rep_name, col_name in rep_fields:
            txt = (row.get(col_name) or "").strip()
            status = "pilot_authored" if txt else "draft"
            out_rows.append(
                {
                    "sample_id": f"S{sample_idx:04d}",
                    "group_id": row["group_id"].strip(),
                    "scenario_family_id": row["scenario_family_id"].strip(),
                    "text": txt,
                    "intent": row["intent"].strip(),
                    "linguistic_representation": rep_name,
                    "author_id": author_id,
                    "source_type": source_type,
                    "source_reference": source_ref,
                    "is_self_authored": is_self,
                    "annotation_status": status,
                    "review_status": "pending",
                    "scenario_topic": row["scenario_topic"].strip(),
                    "speech_act": row["speech_act"].strip(),
                    "annotation_method": "guideline_authored",
                    "annotator_id": author_id,
                    "created_at": date_str,
                }
            )
            sample_idx += 1

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=REQUIRED_COLUMNS)
        writer.writeheader()
        writer.writerows(out_rows)
    return len(out_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="P1 collection worksheet generator and CSV converter.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_gen = sub.add_parser("generate", help="Generate empty 50-row authoring worksheet.")
    p_gen.add_argument("--output", type=Path, default=Path("data/raw/pilot_collection_worksheet_v1.csv"))

    p_conv = sub.add_parser("convert", help="Convert completed worksheet to 17-column schema CSV.")
    p_conv.add_argument("--input", type=Path, required=True)
    p_conv.add_argument("--output", type=Path, required=True)
    p_conv.add_argument("--author-id", default="researcher_01")

    args = parser.parse_args()
    if args.cmd == "generate":
        n = generate_worksheet(args.output)
        print(f"Generated {n}-row worksheet at {args.output}")
    elif args.cmd == "convert":
        n = convert_worksheet_to_schema(args.input, args.output, author_id=args.author_id)
        print(f"Converted worksheet into {n} 17-column rows at {args.output}")


if __name__ == "__main__":
    main()
