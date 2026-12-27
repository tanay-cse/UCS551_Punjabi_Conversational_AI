"""Generate the blank P1-D expansion template for 100 new human-authored groups (G051-G150).

- 100 groups total (20 per intent x 3 representations = 300 blank utterance fields)
- 35 groups flagged 'val_or_test_reserved' (7 per intent — strictly 100% human-authored)
- 65 groups flagged 'train_pool' (13 per intent — strictly 100% human-authored)
- Zero utterances generated; zero train/val/test splits created.
"""

import argparse
import csv
from collections import Counter
from pathlib import Path

INTENTS = ["Admission", "Fees", "Examination", "Hostel", "Placement"]

COLUMNS = [
    "group_id",
    "scenario_family_id",
    "intent",
    "split_pool_reservation",
    "scenario_topic",
    "speech_act",
    "gurmukhi_text",
    "romanized_text",
    "code_mixed_text",
    "source_type",
    "source_reference",
    "generation_method",
    "ai_assisted",
    "is_self_authored",
    "author_id",
    "notes",
]


def generate_template(output_csv: Path) -> dict:
    rows = []
    g_idx = 51
    for intent in INTENTS:
        prefix = intent.upper()[:3]
        for i in range(1, 21):
            # 1..7 reserved for val/test (7*5 = 35), 8..20 for train pool (13*5 = 65)
            pool = "val_or_test_reserved" if i <= 7 else "train_pool"
            fam_num = 10 + i  # FAM_<INT>_11 .. FAM_<INT>_30 (non-overlapping with pilot 01..10)
            rows.append({
                "group_id": f"G{g_idx:03d}",
                "scenario_family_id": f"FAM_{prefix}_{fam_num:02d}",
                "intent": intent,
                "split_pool_reservation": pool,
                "scenario_topic": "",
                "speech_act": "",
                "gurmukhi_text": "",
                "romanized_text": "",
                "code_mixed_text": "",
                "source_type": "human_self_authored_elicited",
                "source_reference": "self_authored_scenario",
                "generation_method": "human_independent",
                "ai_assisted": "False",
                "is_self_authored": "True",
                "author_id": "researcher_01",
                "notes": "",
            })
            g_idx += 1

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)

    return {
        "total_groups": len(rows),
        "total_blank_utterance_fields": len(rows) * 3,
        "by_intent": dict(Counter(r["intent"] for r in rows)),
        "by_pool": dict(Counter(r["split_pool_reservation"] for r in rows)),
        "by_intent_and_pool": {
            intent: dict(Counter(r["split_pool_reservation"] for r in rows if r["intent"] == intent))
            for intent in INTENTS
        },
    }


def main() -> None:
    import json

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/templates/expansion_100_human_template_v1.csv"))
    args = parser.parse_args()
    stats = generate_template(args.output)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
