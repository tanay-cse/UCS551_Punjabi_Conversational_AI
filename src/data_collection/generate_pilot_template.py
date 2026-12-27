"""Generate the empty 50-base-query (150-utterance) human authoring template."""

import argparse
import csv
import datetime as dt
from pathlib import Path

from schema import REQUIRED_COLUMNS, REPRESENTATIONS

PILOT_SCENARIO_PLAN = {
    "Admission": [
        ("eligibility_criteria", "wh_question"),
        ("entrance_score_cutoff", "yes_no"),
        ("application_deadline", "wh_question"),
        ("online_portal_steps", "procedural"),
        ("document_verification_list", "wh_question"),
        ("original_certificate_issue", "problem_report"),
        ("counseling_schedule", "wh_question"),
        ("seat_allotment_status", "procedural"),
        ("lateral_entry_rules", "yes_no"),
        ("admission_cancellation_steps", "procedural"),
    ],
    "Fees": [
        ("semester_tuition_amount", "wh_question"),
        ("fee_payment_deadline", "wh_question"),
        ("online_payment_portal", "procedural"),
        ("fee_receipt_download", "problem_report"),
        ("late_fee_fine_per_day", "wh_question"),
        ("late_fee_waiver_request", "yes_no"),
        ("scholarship_fee_concession", "wh_question"),
        ("post_matric_scholarship_docs", "procedural"),
        ("admission_fee_refund_rules", "wh_question"),
        ("hostel_mess_fee_refund", "problem_report"),
    ],
    "Examination": [
        ("semester_datesheet_release", "wh_question"),
        ("exam_timing_clash", "problem_report"),
        ("admit_card_download", "procedural"),
        ("roll_number_slip_error", "problem_report"),
        ("reappear_form_deadline", "wh_question"),
        ("supplementary_exam_eligibility", "yes_no"),
        ("cgpa_sgpa_conversion", "wh_question"),
        ("revaluation_rechecking_steps", "procedural"),
        ("provisional_degree_apply", "procedural"),
        ("dmc_transcript_correction", "problem_report"),
    ],
    "Hostel": [
        ("hostel_room_allotment_basis", "wh_question"),
        ("hostel_application_steps", "procedural"),
        ("mess_timings_rules", "wh_question"),
        ("mess_rebate_leave_rule", "yes_no"),
        ("hostel_gate_curfew_timings", "wh_question"),
        ("night_out_pass_procedure", "procedural"),
        ("hostel_wifi_complaint", "problem_report"),
        ("room_maintenance_warden", "problem_report"),
        ("hostel_room_change_request", "yes_no"),
        ("hostel_vacating_clearance", "procedural"),
    ],
    "Placement": [
        ("tpo_registration_steps", "procedural"),
        ("resume_format_verification", "yes_no"),
        ("company_cgpa_cutoff", "wh_question"),
        ("active_backlog_eligibility", "yes_no"),
        ("campus_drive_schedule", "wh_question"),
        ("interview_round_details", "wh_question"),
        ("summer_internship_training", "procedural"),
        ("industrial_training_letter", "wh_question"),
        ("off_campus_noc_request", "procedural"),
        ("offer_letter_delay_issue", "problem_report"),
    ],
}


def build_pilot_rows(author_id: str = "researcher_01", created_at: str | None = None) -> list[dict[str, str]]:
    """Build 150 pre-structured empty template rows (5 intents x 10 scenarios x 3 representations)."""
    date_str = created_at or dt.date.today().isoformat()
    rows: list[dict[str, str]] = []
    sample_idx = 1
    group_idx = 1

    for intent, topics in PILOT_SCENARIO_PLAN.items():
        for fam_idx, (topic, speech_act) in enumerate(topics, start=1):
            group_id = f"G{group_idx:03d}"
            family_id = f"FAM_{intent.upper()[:3]}_{fam_idx:02d}"
            for rep in REPRESENTATIONS:
                rows.append(
                    {
                        "sample_id": f"S{sample_idx:04d}",
                        "group_id": group_id,
                        "scenario_family_id": family_id,
                        "text": "",
                        "intent": intent,
                        "linguistic_representation": rep,
                        "author_id": author_id,
                        "source_type": "human_self_authored_elicited",
                        "source_reference": "self_authored_scenario",
                        "is_self_authored": "True",
                        "annotation_status": "draft",
                        "review_status": "pending",
                        "scenario_topic": topic,
                        "speech_act": speech_act,
                        "annotation_method": "guideline_authored",
                        "annotator_id": author_id,
                        "created_at": date_str,
                    }
                )
                sample_idx += 1
            group_idx += 1
    return rows


def write_template(output_csv: Path, author_id: str = "researcher_01") -> int:
    """Write the empty pilot collection template CSV."""
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    rows = build_pilot_rows(author_id=author_id)
    with output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=REQUIRED_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate empty 150-row pilot authoring template.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/raw/pilot_collection_template.csv"),
        help="Output CSV path.",
    )
    parser.add_argument("--author-id", default="researcher_01", help="Author identifier.")
    args = parser.parse_args()
    count = write_template(args.output, author_id=args.author_id)
    print(f"Generated {count} empty pilot template rows at {args.output}")


if __name__ == "__main__":
    main()
