"""P1-C read-only audit of data/raw/pilot_human_completed_v3.csv (no source file is modified).

Checks structure, preservation of the original 70 utterances, similarity of the 80 newly
authored fields to preserved AI trial outputs (provenance signal only), QA v2 screening,
and duplicate / leakage screening. Writes a JSON report to results/p1c/.
"""
import csv
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from human_completion_v3 import REP_TO_COL, _extract_original_70  # noqa: E402
from representation_qa_v2 import screen_representation_v2  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
COMPLETED = ROOT / "data/raw/pilot_human_completed_v3.csv"
BASE = ROOT / "data/raw/pilot_hybrid_human_base_v1.csv"
TRIALS = ROOT / "results/trials"
OUT = ROOT / "results/p1c/p1c_readonly_audit_report.json"


def norm(t: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s\u0A00-\u0A7F]", "", t.lower())).strip()


def ngram_vec(t: str) -> Counter:
    t = norm(t)
    return Counter(t[k:k + n] for n in (3, 4, 5) for k in range(len(t) - n + 1))


def cos(a: Counter, b: Counter) -> float:
    d = sum(v * b.get(k, 0) for k, v in a.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return d / (na * nb) if na and nb else 0.0


def main() -> None:
    rows = list(csv.DictReader(COMPLETED.read_text(encoding="utf-8-sig").splitlines()))
    orig = _extract_original_70(BASE)
    rep = {}
    # structural
    rep["rows"] = len(rows)
    rep["groups"] = len({r["group_id"] for r in rows})
    rep["intent_groups"] = dict(Counter(r["intent"] for r in rows))
    rep["populated"] = {c: sum(1 for r in rows if r[c].strip()) for _, c in REP_TO_COL}
    rep["bad_family_ids"] = [r["group_id"] for r in rows if not r["scenario_family_id"].startswith("FAM_")]
    # preservation of original 70
    changed, kept = [], 0
    for r in rows:
        for rp, col in REP_TO_COL:
            k = (r["group_id"], rp)
            if k in orig:
                if r[col] == orig[k]:
                    kept += 1
                else:
                    changed.append({"group_id": k[0], "representation": rp, "original": orig[k], "revised": r[col]})
    rep["original70_preserved_exact"] = kept
    rep["original70_changed"] = changed
    # new 80 fields
    new_fields = []
    for r in rows:
        for rp, col in REP_TO_COL:
            if (r["group_id"], rp) not in orig:
                new_fields.append((r["group_id"], rp, r[col], r))
    rep["new_fields"] = len(new_fields)
    # similarity to preserved AI trial outputs (provenance signal, not proof)
    trials = []
    for f in sorted(TRIALS.glob("*.csv")):
        for t in csv.DictReader(f.read_text(encoding="utf-8-sig").splitlines()):
            trials.append((f.name, t["candidate_id"], t["group_id"], t["generated_representation"], t["generated_candidate_text"]))
    tv = [(n, c, g, rp, x, ngram_vec(x)) for n, c, g, rp, x in trials]
    hits = []
    for gid, rp, txt, _ in new_fields:
        v = ngram_vec(txt)
        best = max(((cos(v, t[5]), t) for t in tv if t[2] == gid and t[3] == rp), default=(0, None), key=lambda x: x[0])
        if best[1] is not None and best[0] >= 0.5:
            hits.append({"group_id": gid, "rep": rp, "text": txt, "trial_file": best[1][0], "trial_id": best[1][1],
                         "trial_text": best[1][4], "cosine": round(best[0], 3)})
    rep["new_fields_similar_to_ai_trials_gte_0.5"] = hits
    rep["trial_groups_covered"] = sorted({t[2] for t in tv})
    # unchanged-from-template check for new fields: all non-empty
    # QA v2 screening on all 150
    flags = []
    src_by_group = {}
    for r in rows:
        for rp, col in REP_TO_COL:
            fl = screen_representation_v2(r[col], rp)
            if fl:
                flags.append({"group_id": r["group_id"], "rep": rp, "text": r[col], "flags": fl,
                              "origin": "original70" if (r["group_id"], rp) in orig else "new80"})
    rep["qa_v2_flags"] = flags
    # duplicates
    seen = defaultdict(list)
    for r in rows:
        for rp, col in REP_TO_COL:
            seen[norm(r[col])].append((r["group_id"], rp))
    rep["exact_or_normalized_duplicates"] = [v for v in seen.values() if len(v) > 1]
    near = []
    vecs = [(r["group_id"], r["scenario_family_id"], r["intent"], rp, ngram_vec(r[col])) for r in rows for rp, col in REP_TO_COL]
    for i in range(len(vecs)):
        for j in range(i + 1, len(vecs)):
            a, b = vecs[i], vecs[j]
            if a[0] == b[0] or a[3] != b[3]:
                continue
            s = cos(a[4], b[4])
            if s > 0.85:
                near.append({"a": a[:4], "b": b[:4], "cos": round(s, 3), "cross_family": a[1] != b[1], "intent_conflict": a[2] != b[2]})
    rep["near_duplicates_gt_0.85_cross_group_same_rep"] = near
    # templates: shared openings
    starts = Counter(" ".join(norm(r[col]).split()[:3]) for r in rows for _, col in REP_TO_COL)
    rep["frequent_openings_ge_5"] = {k: v for k, v in starts.items() if v >= 5}
    # triplet length ratio outliers (meaning-drift screening only)
    out = []
    for r in rows:
        ls = [len(r[c].split()) for _, c in REP_TO_COL]
        if max(ls) > 1.8 * max(min(ls), 1):
            out.append({"group_id": r["group_id"], "word_counts": ls})
    rep["triplet_length_outliers"] = out
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: (v if not isinstance(v, list) else f"{len(v)} items") for k, v in rep.items()}, ensure_ascii=False, indent=1))
    print("CHANGED_ORIG70:", json.dumps(changed, ensure_ascii=False)[:1500])
    print("AI_TRIAL_SIMILAR:", json.dumps(hits, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
