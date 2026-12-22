"""Versioned extension for 7-criterion human review worksheet (PEND-P1B-01).

Preserves data/templates/hybrid_review_worksheet_v1.csv and all approved P1-A
modules unmodified while adding explicit support for the three remaining
approved human review criteria from p0_hybrid_dataset_amendment_v1.md §2.3:
  5. grammatical_acceptability_ok
  6. no_new_facts_ok
  7. no_pii_ok
"""

import argparse
import csv
from pathlib import Path

from hybrid_worksheet_tools import assemble_v2_dataset

SEVEN_REVIEW_CRITERIA = [
    "meaning_preservation_ok",
    "intent_preservation_ok",
    "representation_ok",
    "naturalness_ok",
    "grammatical_acceptability_ok",
    "no_new_facts_ok",
    "no_pii_ok",
]

REVIEW_WORKSHEET_COLUMNS_V2 = [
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
    "grammatical_acceptability_ok",
    "no_new_facts_ok",
    "no_pii_ok",
    "human_corrected_text",
    "review_decision",
    "rejection_reason",
    "reviewer_id",
    "review_timestamp",
    "review_notes",
]

CONTROLLED_REVIEW_DECISIONS = {
    "PENDING",
    "ACCEPTED",
    "ACCEPTED_WITH_EDITS",
    "REJECTED",
    "REGENERATION_REQUIRED",
}

AFFIRMATIVE_VALUES = {"true", "yes", "pass", "1"}


def generate_empty_review_worksheet_v2(output_csv: Path) -> None:
    """Create the empty 25-column v2 human review worksheet template (UTF-8-BOM)."""
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=REVIEW_WORKSHEET_COLUMNS_V2)
        writer.writeheader()


def enrich_candidates_for_review_v2(candidates: list[dict[str, str]]) -> list[dict[str, str]]:
    """Upgrade v1 candidate dicts to v2 by inserting the 3 blank review criteria columns."""
    enriched: list[dict[str, str]] = []
    for c in candidates:
        row = {col: c.get(col, "") for col in REVIEW_WORKSHEET_COLUMNS_V2}
        enriched.append(row)
    return enriched


def validate_review_worksheet_v2(reviewed_csv: Path) -> dict:
    """Validate that a v2 review worksheet covers and enforces all 7 approved criteria."""
    with reviewed_csv.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        rows = list(reader)

    schema_errors: list[str] = []
    missing_cols = [c for c in REVIEW_WORKSHEET_COLUMNS_V2 if c not in fieldnames]
    if missing_cols:
        schema_errors.append(f"Missing review v2 columns: {missing_cols}")

    decision_errors: list[str] = []
    criteria_failures: list[str] = []
    edit_errors: list[str] = []

    for idx, row in enumerate(rows, start=2):
        cid = (row.get("candidate_id") or "").strip() or f"ROW_{idx}"
        decision = (row.get("review_decision") or "").strip()
        if decision not in CONTROLLED_REVIEW_DECISIONS:
            decision_errors.append(f"{cid}: invalid review_decision '{decision}'")
            continue

        if not (row.get("generated_candidate_text") or "").strip():
            schema_errors.append(f"{cid}: empty generated_candidate_text")

        if decision in {"ACCEPTED", "ACCEPTED_WITH_EDITS"}:
            for crit in SEVEN_REVIEW_CRITERIA:
                val = (row.get(crit) or "").strip().lower()
                if val not in AFFIRMATIVE_VALUES:
                    criteria_failures.append(
                        f"{cid}: decision='{decision}' but '{crit}'='{row.get(crit, '')}'"
                    )
            if decision == "ACCEPTED_WITH_EDITS" and not (row.get("human_corrected_text") or "").strip():
                edit_errors.append(f"{cid}: ACCEPTED_WITH_EDITS requires non-empty human_corrected_text")

    return {
        "review_worksheet_version": "2.0.0",
        "total_candidates": len(rows),
        "criteria_checked": SEVEN_REVIEW_CRITERIA,
        "schema_errors": schema_errors,
        "decision_errors": decision_errors,
        "criteria_failures": criteria_failures,
        "edit_errors": edit_errors,
        "valid": not (schema_errors or decision_errors or criteria_failures or edit_errors),
    }


def assemble_v2_dataset_strict(
    hybrid_worksheet_csv: Path,
    reviewed_v2_csv: Path,
    output_csv: Path,
    author_id: str = "researcher_01",
    created_at: str | None = None,
) -> tuple[int, dict]:
    """Validate all 7 human review criteria before assembling the 27-column v2.0 dataset."""
    review_report = validate_review_worksheet_v2(reviewed_v2_csv)
    if not review_report["valid"]:
        raise ValueError(f"Review v2 validation failed: {review_report}")
    count = assemble_v2_dataset(
        hybrid_worksheet_csv,
        reviewed_v2_csv,
        output_csv,
        author_id=author_id,
        created_at=created_at,
    )
    return count, review_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Versioned 7-criterion review worksheet v2 tools.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_gen = sub.add_parser("generate-template", help="Create empty 25-column review worksheet v2.")
    p_gen.add_argument(
        "--output",
        type=Path,
        default=Path("data/templates/hybrid_review_worksheet_v2.csv"),
    )

    p_val = sub.add_parser("validate", help="Validate all 7 review criteria on a completed v2 worksheet.")
    p_val.add_argument("--input", type=Path, required=True)

    args = parser.parse_args()
    if args.cmd == "generate-template":
        generate_empty_review_worksheet_v2(args.output)
        print(f"Generated empty 25-column review worksheet v2 at {args.output}")
    elif args.cmd == "validate":
        import json

        report = validate_review_worksheet_v2(args.input)
        print(json.dumps(report, indent=2))
        if not report["valid"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
