"""Field-level provenance reconstruction across all 150 pilot utterances (P1-C T2, exact v3+v4).

Compares data/raw/pilot_human_completed_v3.csv read-only against:
  1. data/raw/pilot_hybrid_human_base_v1.csv (original 70 human-authored utterances)
  2. All preserved trial CSVs in results/trials/
  3. All 3 external AI provenance files in data/provenance/

Writes:
  - results/p1c/p1c_field_level_provenance_audit.csv
  - results/p1c/p1c_provenance_summary.json
"""

import csv
import json
import math
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE_CSV = ROOT / "data/raw/pilot_hybrid_human_base_v1.csv"
COMPLETED_CSV = ROOT / "data/raw/pilot_human_completed_v3.csv"
TRIALS_DIR = ROOT / "results/trials"
PROV_V3_AI = ROOT / "data/provenance/pilot_human_completion_v3_AI_DRAFT_NOT_APPROVED.csv"
PROV_V4_AI = ROOT / "data/provenance/pilot_linguistic_revision_v4_AI_DRAFT_NOT_APPROVED.csv"
PROV_V4_LOG = ROOT / "data/provenance/pilot_linguistic_revision_v4_change_log.csv"

OUT_CSV = ROOT / "results/p1c/p1c_field_level_provenance_audit.csv"
OUT_JSON = ROOT / "results/p1c/p1c_provenance_summary.json"

REP_TO_COL = [
    ("gurmukhi", "gurmukhi_text"),
    ("romanized", "romanized_text"),
    ("code_mixed", "code_mixed_text"),
]

AUDIT_COLUMNS = [
    "group_id",
    "scenario_family_id",
    "representation",
    "original_text",
    "current_text",
    "matched_source",
    "exact_match",
    "normalized_match",
    "similarity_score",
    "previous_provenance",
    "proposed_provenance",
    "human_confirmation_required",
    "resolution_status",
]


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s\u0A00-\u0A7F]", "", text.lower())).strip()


def _ngram_vec(text: str) -> Counter:
    t = _norm(text)
    return Counter(t[k : k + n] for n in (3, 4, 5) if len(t) >= n for k in range(len(t) - n + 1))


def _cosine(a: Counter, b: Counter) -> float:
    dot = sum(v * b.get(k, 0) for k, v in a.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


def main() -> None:
    with BASE_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        base_rows = list(csv.DictReader(f))
    orig_70: dict[tuple[str, str], str] = {}
    for r in base_rows:
        gid = r["group_id"].strip()
        if r["collection_mode"].strip() == "hybrid":
            rep = r["human_base_representation"].strip()
            if r["human_base_text"].strip():
                orig_70[(gid, rep)] = r["human_base_text"]
        else:
            for rep, col in REP_TO_COL:
                if r[col].strip():
                    orig_70[(gid, rep)] = r[col]

    with COMPLETED_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        completed_rows = list(csv.DictReader(f))

    v3_ai_map: dict[tuple[str, str], tuple[str, str]] = {}
    with PROV_V3_AI.open("r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            gid = r["group_id"].strip()
            for rep, col in REP_TO_COL:
                v3_ai_map[(gid, rep)] = (r[col], r.get(f"{col}_provenance", ""))

    v4_ai_map: dict[tuple[str, str], tuple[str, str]] = {}
    with PROV_V4_AI.open("r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            gid = r["group_id"].strip()
            for rep, col in REP_TO_COL:
                v4_ai_map[(gid, rep)] = (r[col], r.get(f"{col}_provenance", ""))

    trials: list[tuple[str, str, str, str, str, Counter]] = []
    for tf in sorted(TRIALS_DIR.glob("*.csv")):
        with tf.open("r", encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                txt = r.get("generated_candidate_text", "")
                trials.append((tf.name, r["candidate_id"], r["group_id"], r["generated_representation"], txt, _ngram_vec(txt)))

    audit_rows: list[dict[str, str]] = []
    prov_counts: Counter[str] = Counter()
    res_counts: Counter[str] = Counter()
    human_only_groups: list[str] = []

    for r in completed_rows:
        gid = r["group_id"].strip()
        fam = r["scenario_family_id"].strip()
        all_human = True
        for rep, col in REP_TO_COL:
            curr = r[col]
            orig = orig_70.get((gid, rep), "")
            curr_vec = _ngram_vec(curr)
            t3, p3 = v3_ai_map.get((gid, rep), ("", ""))
            t4, p4 = v4_ai_map.get((gid, rep), ("", ""))

            best_trial = (0.0, None)
            for t in trials:
                if t[2] == gid and t[3] == rep:
                    sc = _cosine(curr_vec, t[5])
                    if sc > best_trial[0]:
                        best_trial = (sc, t)

            if orig and curr == orig:
                matched_src = "pilot_hybrid_human_base_v1.csv (exact)"
                exact_m, norm_m, sim = "True", "True", 1.0
                prev_prov = "human_independent (original_70)"
                prop_prov = "independently_human_authored"
                confirm_req = "False"
                res_status = "VERIFIED_ORIGINAL_70_EXACT"
            elif orig and curr != orig:
                all_human = False
                matched_src = f"{PROV_V4_AI.name} ({p4})" if curr == t4 else "pilot_hybrid_human_base_v1.csv (MODIFIED)"
                exact_m = str(curr == t4)
                norm_m = str(_norm(curr) == _norm(t4))
                sim = round(_cosine(curr_vec, _ngram_vec(orig)), 4)
                prev_prov = "human_independent (original_70)"
                prop_prov = "human_authored_with_ai_editing" if curr == t4 else "unresolved_provenance"
                confirm_req = "True"
                res_status = "ORIGINAL_MODIFIED_BY_V4_AI_REVISION" if curr == t4 else "CHANGED_ORIGINAL_UNRESOLVED"
            elif p3 == "AI_GENERATED_CHATGPT_DRAFT" and curr == t3:
                all_human = False
                matched_src = f"{PROV_V3_AI.name} ({p3})"
                if best_trial[1] is not None and best_trial[0] >= 0.5:
                    matched_src += f"; {best_trial[1][0]}:{best_trial[1][1]}(cos={best_trial[0]:.3f})"
                exact_m, norm_m, sim = "True", "True", 1.0
                prev_prov = p3
                prop_prov = "ai_generated_draft"
                confirm_req = "True"
                res_status = "EXACT_MATCH_V3_AI_DRAFT"
            elif p4 == "AI_REVISED_PREVIOUS_AI_DRAFT" and curr == t4:
                all_human = False
                matched_src = f"{PROV_V4_AI.name} ({p4})"
                exact_m, norm_m, sim = "True", "True", 1.0
                prev_prov = f"{p3} -> {p4}"
                prop_prov = "ai_generated_draft"
                confirm_req = "True"
                res_status = "EXACT_MATCH_V4_AI_REVISED_DRAFT"
            else:
                all_human = False
                if best_trial[1] is not None and best_trial[0] >= 0.5:
                    matched_src = f"{best_trial[1][0]}:{best_trial[1][1]}; {PROV_V3_AI.name} ({p3})"
                    sim = round(best_trial[0], 4)
                    exact_m = str(curr == best_trial[1][4])
                    norm_m = str(_norm(curr) == _norm(best_trial[1][4]))
                    res_status = "TRIAL_SIMILARITY_UNRESOLVED"
                else:
                    matched_src = f"{PROV_V3_AI.name} ({p3})"
                    sim = 0.0
                    exact_m, norm_m = "False", "False"
                    res_status = "UNRESOLVED"
                prev_prov = p3 or "UNKNOWN"
                prop_prov = "unresolved_provenance"
                confirm_req = "True"

            prov_counts[prop_prov] += 1
            res_counts[res_status] += 1
            audit_rows.append(
                {
                    "group_id": gid,
                    "scenario_family_id": fam,
                    "representation": rep,
                    "original_text": orig,
                    "current_text": curr,
                    "matched_source": matched_src,
                    "exact_match": exact_m,
                    "normalized_match": norm_m,
                    "similarity_score": str(sim),
                    "previous_provenance": prev_prov,
                    "proposed_provenance": prop_prov,
                    "human_confirmation_required": confirm_req,
                    "resolution_status": res_status,
                }
            )
        if all_human:
            human_only_groups.append(gid)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=AUDIT_COLUMNS)
        w.writeheader()
        w.writerows(audit_rows)

    summary = {
        "total_utterances": len(audit_rows),
        "proposed_provenance_counts": dict(prov_counts),
        "resolution_status_counts": dict(res_counts),
        "complete_3rep_human_only_groups": human_only_groups,
        "complete_3rep_human_only_group_count": len(human_only_groups),
        "eligible_for_training_now": 0,
        "quarantined_pending_approval_and_tos": 150 - prov_counts["independently_human_authored"],
        "human_confirmation_required_count": sum(1 for a in audit_rows if a["human_confirmation_required"] == "True"),
    }
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
