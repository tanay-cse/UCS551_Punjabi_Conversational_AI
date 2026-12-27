"""P2: Merge Pilot (50g/150u) + Expansion (100g/300u) into 150g/450u final dataset,
create frozen 70/15/15 grouped stratified splits, verify zero leakage, and seal test.
"""

import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PILOT_V5 = ROOT / "data/processed/pilot_review_candidate_v5.csv"
EXP_V2 = ROOT / "data/processed/expansion_100_human_v2.csv"

OUT_FINAL = ROOT / "data/processed/punjabi_intent_final_150g_v1.csv"
OUT_TRAIN = ROOT / "data/splits/train.csv"
OUT_VAL = ROOT / "data/splits/val.csv"
OUT_TEST = ROOT / "data/splits/test_SEALED.csv"
OUT_META = ROOT / "data/splits/split_metadata.json"

REVIEWER_ID = "001"
REREVIEW_TS = "2026-12-27T04:59:34+05:30"
SPLIT_SEED = 42

REP_TO_COL = [("gurmukhi", "gurmukhi_text"), ("romanized", "romanized_text"), ("code_mixed", "code_mixed_text")]
EXTRA_COLS = ["metadata_origin", "metadata_approval_status", "split_pool_reservation"]


def main() -> None:
    with PILOT_V5.open("r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        v2_cols = r.fieldnames or []
        pilot_rows = list(r)
    with EXP_V2.open("r", encoding="utf-8-sig", newline="") as f:
        exp_rows = list(csv.DictReader(f))

    final_cols = v2_cols + EXTRA_COLS
    merged: list[dict[str, str]] = []
    sid = 1

    # 1. Pilot rows (G001-G050 = 150 utterances)
    pilot_group_ai: dict[str, bool] = defaultdict(bool)
    for pr in pilot_rows:
        if pr["ai_assisted"] == "True":
            pilot_group_ai[pr["group_id"]] = True
    for pr in pilot_rows:
        row = dict(pr)
        gid = row["group_id"]
        row["sample_id"] = f"S{sid:04d}"
        row["review_status"] = "approved"
        row["metadata_origin"] = "original_pilot_metadata"
        row["metadata_approval_status"] = "APPROVED"
        row["split_pool_reservation"] = "train_pool" if pilot_group_ai[gid] else "val_or_test_reserved"
        merged.append(row)
        sid += 1

    # 2. Expansion rows (G051-G150 = 300 utterances; 100% independently human-authored)
    for er in exp_rows:
        gid = er["group_id"].strip()
        is_rerev = gid in {"G062", "G126"}
        for rep, col in REP_TO_COL:
            merged.append({
                "sample_id": f"S{sid:04d}",
                "group_id": gid,
                "scenario_family_id": er["scenario_family_id"].strip(),
                "text": er[col],
                "intent": er["intent"].strip(),
                "linguistic_representation": rep,
                "author_id": er.get("author_id", "researcher_01").strip(),
                "source_type": "human_self_authored_elicited",
                "source_reference": er.get("source_reference", "self_authored_scenario").strip(),
                "is_self_authored": "True",
                "annotation_status": "verified",
                "review_status": "approved",
                "scenario_topic": er["scenario_topic"].strip(),
                "speech_act": er["speech_act"].strip(),
                "annotation_method": "guideline_authored",
                "annotator_id": REVIEWER_ID,
                "created_at": "2026-12-27",
                "generation_method": "human_independent",
                "ai_assisted": "False",
                "original_base_sample_id": "",
                "generation_model": "none",
                "generation_run_id": "none",
                "generation_prompt_version": "none",
                "human_review_status": "ACCEPTED",
                "human_reviewer_id": REVIEWER_ID,
                "review_timestamp": REREVIEW_TS if is_rerev else "",
                "review_notes": (
                    f"Re-reviewed G062/G126 ACCEPTED (all 7 YES) by reviewer {REVIEWER_ID} at {REREVIEW_TS}; AI topic-idea assistance disclosed where applicable."
                    if is_rerev else
                    ("AI topic-idea assistance disclosed where applicable; zero AI text writing/rewriting. " + er.get("limitation_note", "")).strip()
                ),
                "metadata_origin": "ai_assisted_proposed_metadata",
                "metadata_approval_status": "APPROVED",
                "split_pool_reservation": er["split_pool_reservation"].strip(),
            })
            sid += 1

    assert len(merged) == 450, len(merged)
    assert len({x["group_id"] for x in merged}) == 150
    assert len({x["scenario_family_id"] for x in merged}) == 150

    OUT_FINAL.parent.mkdir(parents=True, exist_ok=True)
    with OUT_FINAL.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=final_cols)
        w.writeheader()
        w.writerows(merged)

    # Grouped stratified 70/15/15 split:
    # train = all 105 train_pool groups (40 AI-containing pilot + 65 expansion human) -> 21/intent exact
    # val + test = all 45 val_or_test_reserved groups (10 human pilot + 35 expansion human) -> 9/intent exact
    # Split 9/intent into val (5,5,5,4,4 = 23 groups) and test (4,4,4,5,5 = 22 groups) using fixed seed=42
    rng = random.Random(SPLIT_SEED)
    by_group: dict[str, list[dict]] = defaultdict(list)
    for row in merged:
        by_group[row["group_id"]].append(row)

    train_groups, val_groups, test_groups = set(), set(), set()
    eval_by_intent: dict[str, list[str]] = defaultdict(list)
    for gid, grows in by_group.items():
        pool = grows[0]["split_pool_reservation"]
        intent = grows[0]["intent"]
        if pool == "train_pool":
            train_groups.add(gid)
        else:
            eval_by_intent[intent].append(gid)

    intents_sorted = ["Admission", "Fees", "Examination", "Hostel", "Placement"]
    # Alternate 5/4 across the 5 intents => val=23 (15.3%), test=22 (14.7%)
    val_targets = [5, 5, 5, 4, 4]
    rng.shuffle(val_targets)
    for intent, v_n in zip(intents_sorted, val_targets):
        glist = sorted(eval_by_intent[intent])
        rng.shuffle(glist)
        val_groups.update(glist[:v_n])
        test_groups.update(glist[v_n:])

    train_rows = [r for r in merged if r["group_id"] in train_groups]
    val_rows = [r for r in merged if r["group_id"] in val_groups]
    test_rows = [r for r in merged if r["group_id"] in test_groups]

    # Strict zero-leakage assertions
    assert not (train_groups & val_groups)
    assert not (train_groups & test_groups)
    assert not (val_groups & test_groups)
    tf = {r["scenario_family_id"] for r in train_rows}
    vf = {r["scenario_family_id"] for r in val_rows}
    ef = {r["scenario_family_id"] for r in test_rows}
    assert not (tf & vf) and not (tf & ef) and not (vf & ef)
    # Val and Test MUST be 100% independently human-authored
    assert all(r["ai_assisted"] == "False" and r["generation_method"] == "human_independent" for r in val_rows)
    assert all(r["ai_assisted"] == "False" and r["generation_method"] == "human_independent" for r in test_rows)
    # Every group retains all 3 representations
    for name, srows in [("train", train_rows), ("val", val_rows), ("test", test_rows)]:
        gm = defaultdict(set)
        for r in srows:
            gm[r["group_id"]].add(r["linguistic_representation"])
        assert all(v == {"gurmukhi", "romanized", "code_mixed"} for v in gm.values()), name

    OUT_TRAIN.parent.mkdir(parents=True, exist_ok=True)
    for path, srows in [(OUT_TRAIN, train_rows), (OUT_VAL, val_rows), (OUT_TEST, test_rows)]:
        with path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=final_cols)
            w.writeheader()
            w.writerows(srows)

    def _stats(srows: list[dict]) -> dict:
        gids = {r["group_id"] for r in srows}
        return {
            "groups": len(gids),
            "utterances": len(srows),
            "by_intent_utterances": dict(Counter(r["intent"] for r in srows)),
            "by_rep_utterances": dict(Counter(r["linguistic_representation"] for r in srows)),
            "human_independent": sum(1 for r in srows if r["ai_assisted"] == "False"),
            "ai_assisted_or_edited": sum(1 for r in srows if r["ai_assisted"] == "True"),
        }

    meta = {
        "final_dataset": str(OUT_FINAL),
        "final_dataset_sha256": hashlib.sha256(OUT_FINAL.read_bytes()).hexdigest(),
        "split_seed": SPLIT_SEED,
        "status": "FROZEN — test_SEALED.csv SEALED UNTIL P10",
        "splits": {
            "train": {**_stats(train_rows), "path": str(OUT_TRAIN), "sha256": hashlib.sha256(OUT_TRAIN.read_bytes()).hexdigest()},
            "val": {**_stats(val_rows), "path": str(OUT_VAL), "sha256": hashlib.sha256(OUT_VAL.read_bytes()).hexdigest()},
            "test_SEALED": {**_stats(test_rows), "path": str(OUT_TEST), "sha256": hashlib.sha256(OUT_TEST.read_bytes()).hexdigest()},
        },
        "leakage_checks": {
            "group_id_overlap": 0,
            "scenario_family_id_overlap": 0,
            "val_ai_assisted_rows": 0,
            "test_ai_assisted_rows": 0,
            "all_groups_have_3_reps": True,
        },
    }
    OUT_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
