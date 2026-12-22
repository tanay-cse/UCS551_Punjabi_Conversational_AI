"""Model-independent provenance and rewrite request workflow for Schema v2.0 (Gate P1-A).

Processes ONLY explicitly authored human base queries from hybrid groups.
Never modifies human-authored text, never generates for fully_human groups,
never calls paid APIs or downloads models, and marks all generated outputs PENDING.
"""

import csv
import datetime as dt
import json
from pathlib import Path
from typing import Callable

SCHEMA_V2_PATH = Path(__file__).resolve().parents[2] / "configs" / "dataset_schema_v2.json"
PROMPT_V1_VERSION = "prompt_rewrite_v1.0"


def load_schema_v2(path: Path = SCHEMA_V2_PATH) -> dict:
    """Load the machine-readable v2.0 dataset schema configuration."""
    return json.loads(path.read_text(encoding="utf-8"))


def get_missing_representations(source_rep: str) -> list[str]:
    """Return the exact two target representations missing for a hybrid base query."""
    all_reps = ["gurmukhi", "romanized", "code_mixed"]
    if source_rep not in all_reps:
        raise ValueError(f"Invalid source representation: '{source_rep}'")
    return [r for r in all_reps if r != source_rep]


def build_rewrite_requests(hybrid_worksheet_csv: Path) -> list[dict[str, str]]:
    """Build deterministic rewrite request payloads for approved human-authored hybrid base queries."""
    with hybrid_worksheet_csv.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    requests: list[dict[str, str]] = []
    for row in rows:
        mode = (row.get("collection_mode") or "").strip()
        if mode != "hybrid":
            # Never generate AI rewrites for fully_human groups
            continue
        base_text = (row.get("human_base_text") or "").strip()
        if not base_text:
            raise ValueError(
                f"Hybrid group {row.get('group_id')} has empty human_base_text; "
                "all human base queries must be authored before Gate P1-B generation."
            )
        src_rep = (row.get("human_base_representation") or "").strip()
        for target_rep in get_missing_representations(src_rep):
            requests.append(
                {
                    "group_id": row["group_id"].strip(),
                    "scenario_family_id": row["scenario_family_id"].strip(),
                    "intent": row["intent"].strip(),
                    "scenario_topic": row["scenario_topic"].strip(),
                    "source_representation": src_rep,
                    "human_base_text": base_text,
                    "target_representation": target_rep,
                    "generation_prompt_version": PROMPT_V1_VERSION,
                }
            )
    return requests


def run_rewrite_backend(
    requests: list[dict[str, str]],
    backend_fn: Callable[[dict[str, str]], str],
    generation_model: str,
    generation_run_id: str,
) -> list[dict[str, str]]:
    """Execute a pluggable rewrite backend and emit review-ready PENDING candidate rows.

    Preserves original human_base_text and marks every candidate PENDING human review.
    """
    if not generation_model or not generation_run_id:
        raise ValueError("generation_model and generation_run_id are required for provenance.")

    ts = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    candidates: list[dict[str, str]] = []
    for idx, req in enumerate(requests, start=1):
        generated_text = backend_fn(req).strip()
        candidates.append(
            {
                "candidate_id": f"CAND_{idx:03d}",
                "group_id": req["group_id"],
                "scenario_family_id": req["scenario_family_id"],
                "intent": req["intent"],
                "source_representation": req["source_representation"],
                "human_base_text": req["human_base_text"],
                "generated_representation": req["target_representation"],
                "generated_candidate_text": generated_text,
                "generation_model": generation_model,
                "generation_run_id": generation_run_id,
                "generation_prompt_version": req["generation_prompt_version"],
                "generated_at_utc": ts,
                "meaning_preservation_ok": "",
                "intent_preservation_ok": "",
                "representation_ok": "",
                "naturalness_ok": "",
                "human_corrected_text": "",
                "review_decision": "PENDING",
                "rejection_reason": "",
                "reviewer_id": "researcher_01",
                "review_timestamp": "",
                "review_notes": "",
            }
        )
    return candidates


def migrate_v1_row_to_v2(v1_row: dict[str, str]) -> dict[str, str]:
    """Losslessly migrate an independently human-authored v1.0 row to v2.0 schema."""
    out = dict(v1_row)
    out.update(
        {
            "generation_method": "human_independent",
            "ai_assisted": "False",
            "original_base_sample_id": "",
            "generation_model": "none",
            "generation_run_id": "none",
            "generation_prompt_version": "none",
            "human_review_status": "not_applicable",
            "human_reviewer_id": v1_row.get("annotator_id", "researcher_01"),
            "review_timestamp": "",
            "review_notes": "",
        }
    )
    return out
