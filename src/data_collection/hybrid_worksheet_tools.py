"""Versioned P1 hybrid collection worksheet, review worksheet, and v2.0 assembler (Gate P1-A)."""

import argparse
import csv
import datetime as dt
from pathlib import Path

from generate_pilot_template import PILOT_SCENARIO_PLAN
from hybrid_provenance import load_schema_v2
from worksheet_tools import AI_SCENARIO_PROMPTS

HYBRID_WORKSHEET_COLUMNS = [
    "group_id",
    "scenario_family_id",
    "intent",
    "scenario_topic",
    "speech_act",
    "scenario_description",
    "prompt_origin",
    "collection_mode",
    "author_action_required",
    "human_base_representation",
    "human_base_text",
    "gurmukhi_text",
    "romanized_text",
    "code_mixed_text",
    "source_reference",
    "review_status",
]

REVIEW_WORKSHEET_COLUMNS = [
    "candidate_id",
    "group_id",
    "scenario_family_id",
    "intent",
    "source_representation",
    "human_base_text",
    "generated_representation",
    "generated_candidate_text",
    "generation_model",
    "generation_run_id",
    "generation_prompt_version",
    "generated_at_utc",
    "meaning_preservation_ok",
    "intent_preservation_ok",
    "representation_ok",
    "naturalness_ok",
    "human_corrected_text",
    "review_decision",
    "rejection_reason",
    "reviewer_id",
    "review_timestamp",
    "review_notes",
]

# Balanced 14/13/13 originating representations across 40 hybrid groups (8 per intent)
HYBRID_REP_PATTERNS = {
    "Admission": ["gurmukhi", "romanized", "code_mixed", "gurmukhi", "romanized", "code_mixed", "gurmukhi", "romanized"],
    "Fees": ["code_mixed", "gurmukhi", "romanized", "code_mixed", "gurmukhi", "romanized", "code_mixed", "gurmukhi"],
    "Examination": ["romanized", "code_mixed", "gurmukhi", "romanized", "code_mixed", "gurmukhi", "romanized", "code_mixed"],
    "Hostel": ["gurmukhi", "romanized", "code_mixed", "gurmukhi", "romanized", "code_mixed", "gurmukhi", "romanized"],
    "Placement": ["code_mixed", "gurmukhi", "romanized", "code_mixed", "gurmukhi", "romanized", "gurmukhi", "code_mixed"],
}


def build_hybrid_worksheet_rows() -> list[dict[str, str]]:
    """Build 50 preconfigured pilot rows: 8 hybrid + 2 fully_human per intent."""
    rows: list[dict[str, str]] = []
    group_idx = 1

    for intent, topics in PILOT_SCENARIO_PLAN.items():
        rep_pattern = HYBRID_REP_PATTERNS[intent]
        for fam_idx, (topic, speech_act) in enumerate(topics, start=1):
            is_hybrid = fam_idx <= 8
            mode = "hybrid" if is_hybrid else "fully_human"
            base_rep = rep_pattern[fam_idx - 1] if is_hybrid else "all_three"
            action = (
                f"FILL human_base_text ONLY ({base_rep}); leave 3 rep cols blank for Gate P1-B"
                if is_hybrid
                else "FILL ALL 3: gurmukhi_text, romanized_text, code_mixed_text"
            )
            rows.append(
                {
                    "group_id": f"G{group_idx:03d}",
                    "scenario_family_id": f"FAM_{intent.upper()[:3]}_{fam_idx:02d}",
                    "intent": intent,
                    "scenario_topic": topic,
                    "speech_act": speech_act,
                    "scenario_description": AI_SCENARIO_PROMPTS[topic],
                    "prompt_origin": "ai_assisted_scenario_design",
                    "collection_mode": mode,
                    "author_action_required": action,
                    "human_base_representation": base_rep,
                    "human_base_text": "",
                    "gurmukhi_text": "",
                    "romanized_text": "",
                    "code_mixed_text": "",
                    "source_reference": "self_authored_scenario",
                    "review_status": "pending",
                }
            )
            group_idx += 1
    return rows


def generate_hybrid_worksheet(output_csv: Path) -> int:
    """Write the 50-row hybrid collection worksheet (UTF-8-BOM for Excel/LibreOffice)."""
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    rows = build_hybrid_worksheet_rows()
    with output_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=HYBRID_WORKSHEET_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def generate_empty_review_worksheet(output_csv: Path) -> None:
    """Create the empty human review worksheet header template (UTF-8-BOM)."""
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=REVIEW_WORKSHEET_COLUMNS)
        writer.writeheader()


def assemble_v2_dataset(
    hybrid_worksheet_csv: Path,
    reviewed_candidates_csv: Path,
    output_csv: Path,
    author_id: str = "researcher_01",
    created_at: str | None = None,
) -> int:
    """Assemble completed human worksheet + reviewed AI candidates into 27-column v2.0 CSV."""
    schema = load_schema_v2()
    req_cols = schema["required_columns"]
    date_str = created_at or dt.date.today().isoformat()

    with hybrid_worksheet_csv.open("r", encoding="utf-8-sig", newline="") as f:
        ws_rows = list(csv.DictReader(f))
    with reviewed_candidates_csv.open("r", encoding="utf-8-sig", newline="") as f:
        cand_rows = list(csv.DictReader(f))

    cand_by_key = {
        (c["group_id"].strip(), c["generated_representation"].strip()): c for c in cand_rows
    }

    out_rows: list[dict[str, str]] = []
    sample_idx = 1

    for row in ws_rows:
        gid = row["group_id"].strip()
        mode = row["collection_mode"].strip()
        if mode == "fully_human":
            for rep, col in [
                ("gurmukhi", "gurmukhi_text"),
                ("romanized", "romanized_text"),
                ("code_mixed", "code_mixed_text"),
            ]:
                out_rows.append(
                    {
                        "sample_id": f"S{sample_idx:04d}",
                        "group_id": gid,
                        "scenario_family_id": row["scenario_family_id"].strip(),
                        "text": (row.get(col) or "").strip(),
                        "intent": row["intent"].strip(),
                        "linguistic_representation": rep,
                        "author_id": author_id,
                        "source_type": "human_self_authored_elicited",
                        "source_reference": row["source_reference"].strip(),
                        "is_self_authored": "True",
                        "annotation_status": "pilot_authored",
                        "review_status": "approved",
                        "scenario_topic": row["scenario_topic"].strip(),
                        "speech_act": row["speech_act"].strip(),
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
                        "human_reviewer_id": author_id,
                        "review_timestamp": "",
                        "review_notes": "",
                    }
                )
                sample_idx += 1
        elif mode == "hybrid":
            base_rep = row["human_base_representation"].strip()
            base_sid = f"S{sample_idx:04d}"
            out_rows.append(
                {
                    "sample_id": base_sid,
                    "group_id": gid,
                    "scenario_family_id": row["scenario_family_id"].strip(),
                    "text": (row.get("human_base_text") or "").strip(),
                    "intent": row["intent"].strip(),
                    "linguistic_representation": base_rep,
                    "author_id": author_id,
                    "source_type": "human_self_authored_elicited",
                    "source_reference": row["source_reference"].strip(),
                    "is_self_authored": "True",
                    "annotation_status": "pilot_authored",
                    "review_status": "approved",
                    "scenario_topic": row["scenario_topic"].strip(),
                    "speech_act": row["speech_act"].strip(),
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
                    "human_reviewer_id": author_id,
                    "review_timestamp": "",
                    "review_notes": "",
                }
            )
            sample_idx += 1

            for rep in ["gurmukhi", "romanized", "code_mixed"]:
                if rep == base_rep:
                    continue
                cand = cand_by_key.get((gid, rep))
                if cand is None:
                    raise ValueError(f"Missing reviewed AI candidate for ({gid}, {rep})")
                decision = (cand.get("review_decision") or "PENDING").strip()
                if decision == "ACCEPTED_WITH_EDITS":
                    final_text = (cand.get("human_corrected_text") or "").strip()
                    gen_method = "ai_rewrite_human_edited"
                else:
                    final_text = (cand.get("generated_candidate_text") or "").strip()
                    gen_method = "ai_rewrite_unedited"
                out_rows.append(
                    {
                        "sample_id": f"S{sample_idx:04d}",
                        "group_id": gid,
                        "scenario_family_id": row["scenario_family_id"].strip(),
                        "text": final_text,
                        "intent": row["intent"].strip(),
                        "linguistic_representation": rep,
                        "author_id": author_id,
                        "source_type": "ai_generated_or_assisted",
                        "source_reference": row["source_reference"].strip(),
                        "is_self_authored": "False",
                        "annotation_status": "pilot_authored",
                        "review_status": "approved" if decision in {"ACCEPTED", "ACCEPTED_WITH_EDITS"} else "flagged_for_review",
                        "scenario_topic": row["scenario_topic"].strip(),
                        "speech_act": row["speech_act"].strip(),
                        "annotation_method": "guideline_authored",
                        "annotator_id": author_id,
                        "created_at": date_str,
                        "generation_method": gen_method,
                        "ai_assisted": "True",
                        "original_base_sample_id": base_sid,
                        "generation_model": cand["generation_model"].strip(),
                        "generation_run_id": cand["generation_run_id"].strip(),
                        "generation_prompt_version": cand["generation_prompt_version"].strip(),
                        "human_review_status": decision,
                        "human_reviewer_id": cand.get("reviewer_id", author_id).strip(),
                        "review_timestamp": cand.get("review_timestamp", "").strip(),
                        "review_notes": cand.get("review_notes", "").strip(),
                    }
                )
                sample_idx += 1

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=req_cols)
        writer.writeheader()
        writer.writerows(out_rows)
    return len(out_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="P1 hybrid worksheet and v2.0 dataset assembler.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_gen = sub.add_parser("generate-worksheet", help="Generate 50-row hybrid collection worksheet.")
    p_gen.add_argument("--output", type=Path, default=Path("data/templates/pilot_hybrid_worksheet_v2.csv"))

    p_rev = sub.add_parser("generate-review-template", help="Generate empty human review worksheet.")
    p_rev.add_argument("--output", type=Path, default=Path("data/templates/hybrid_review_worksheet_v1.csv"))

    p_asm = sub.add_parser("assemble", help="Assemble completed human + reviewed AI rows into v2.0 CSV.")
    p_asm.add_argument("--worksheet", type=Path, required=True)
    p_asm.add_argument("--reviewed", type=Path, required=True)
    p_asm.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()
    if args.cmd == "generate-worksheet":
        n = generate_hybrid_worksheet(args.output)
        print(f"Generated {n}-row hybrid worksheet at {args.output}")
    elif args.cmd == "generate-review-template":
        generate_empty_review_worksheet(args.output)
        print(f"Generated empty review worksheet at {args.output}")
    elif args.cmd == "assemble":
        n = assemble_v2_dataset(args.worksheet, args.reviewed, args.output)
        print(f"Assembled {n}-row v2.0 dataset at {args.output}")


if __name__ == "__main__":
    main()
