"""P2 leakage-prevention & frozen-split integrity tests."""

import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(p: Path) -> list[dict]:
    with p.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_final_dataset_and_frozen_splits_zero_leakage() -> None:
    final_rows = _load(ROOT / "data/processed/punjabi_intent_final_150g_v1.csv")
    tr = _load(ROOT / "data/splits/train.csv")
    va = _load(ROOT / "data/splits/val.csv")
    te = _load(ROOT / "data/splits/test_SEALED.csv")

    assert len(final_rows) == 450
    assert len(tr) + len(va) + len(te) == 450
    assert len({r["group_id"] for r in tr}) == 105
    assert len({r["group_id"] for r in va}) == 23
    assert len({r["group_id"] for r in te}) == 22

    # Disjoint group_id and scenario_family_id
    tg, vg, eg = ({r["group_id"] for r in s} for s in (tr, va, te))
    tf, vf, ef = ({r["scenario_family_id"] for r in s} for s in (tr, va, te))
    assert not (tg & vg) and not (tg & eg) and not (vg & eg)
    assert not (tf & vf) and not (tf & ef) and not (vf & ef)

    # Val and Test 100% independently human-authored
    assert all(r["ai_assisted"] == "False" and r["generation_method"] == "human_independent" for r in va)
    assert all(r["ai_assisted"] == "False" and r["generation_method"] == "human_independent" for r in te)

    # Every group keeps all 3 representations together
    for split in (tr, va, te):
        m = defaultdict(set)
        for r in split:
            m[r["group_id"]].add(r["linguistic_representation"])
        assert all(v == {"gurmukhi", "romanized", "code_mixed"} for v in m.values())


def test_features_never_touched_test_and_shapes_match() -> None:
    eda = json.loads((ROOT / "results/tables/p2_eda_summary.json").read_text(encoding="utf-8"))
    assert eda["sealed_test_touched"] is False
    for name, info in eda["features_fit_on_train_only"].items():
        assert info["train_shape"][0] == 315, name
        assert info["val_shape"][0] == 69, name
        assert info["train_shape"][1] == info["val_shape"][1], name
