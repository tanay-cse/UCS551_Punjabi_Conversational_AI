"""Model-independent local Ollama rewrite runner for Gate P1-B (stdlib only).

Calls local Ollama HTTP API (http://localhost:11434/api/chat) without external
Python dependencies, records full provenance, marks every candidate PENDING,
and runs automated representation QA screening without altering raw human data.
"""

import argparse
import csv
import datetime as dt
import json
import re
import time
from pathlib import Path
from urllib.request import Request, urlopen

from hybrid_review_v2 import REVIEW_WORKSHEET_COLUMNS_V2
from validate_pilot import screen_representation

OLLAMA_URL = "http://localhost:11434"
PROMPT_VERSION = "prompt_rewrite_v1.0"

SYSTEM_PROMPT = """ROLE:
You are a Punjabi linguistic rewriting assistant.

TASK:
Transform the supplied original human-authored university student query into the requested alternative linguistic representation.

GUARDRAILS:
- Preserve the exact underlying intent.
- Preserve the original meaning.
- Do not add factual information, entities, dates, fees, deadlines, or scenario details.
- Do not change the referenced university procedure.
- Do not introduce additional requests.
- Do not answer the query.
- Do not explain the query.
- Do not add classification labels inside the text.
- Do not include unnecessary preambles.
- Do not use personal information (PII).
- Follow the approved representation definitions:
  * gurmukhi: Strictly Gurmukhi Unicode (U+0A00-U+0A7F), natural conversational Punjabi grammar and vocabulary suitable for university students, zero Latin characters.
  * romanized: Strictly Latin script, natural conversational Punjabi grammar and Punjabi vocabulary (avoid English domain nouns where natural Punjabi exists). Protected acronyms (B.Tech, M.Tech, CGPA, SGPA, GPA, NOC, DMC, Wi-Fi, TPO, MST, EST, course codes) may be preserved.
  * code_mixed: Strictly Latin script, natural intra-sentential mixing of Punjabi matrix grammar (>=2 Punjabi tokens) with English academic/domain content words/phrases (>=1 English content word).
- Produce natural conversational Punjabi without redundant phrasing or artificial template standardization.
- If the source query is ambiguous, flag AMBIGUOUS:<reason> rather than inventing missing context.

OUTPUT FORMAT (strict JSON only, no markdown fences):
{"target_representation": "<gurmukhi|romanized|code_mixed>", "rewritten_text": "<utterance>", "ambiguity_flag": ""}"""


def get_model_digest(model: str) -> str:
    """Query Ollama /api/tags to record the exact local model digest."""
    try:
        with urlopen(f"{OLLAMA_URL}/api/tags", timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        for m in data.get("models", []):
            if m.get("name") == model:
                return m.get("digest", "unknown")[:16]
    except Exception:
        pass
    return "unknown"


def call_ollama(model: str, intent: str, src_rep: str, tgt_rep: str, base_text: str) -> tuple[str, str, float]:
    """Send a single rewrite request to local Ollama and return (rewritten_text, ambiguity_flag, elapsed_s)."""
    user_msg = (
        f"Intent (for disambiguation only — do not output inside text): {intent}\n"
        f"Source Representation: {src_rep}\n"
        f"Target Representation: {tgt_rep}\n"
        f"Original Human-Authored Query: {base_text}"
    )
    payload = {
        "model": model,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.2, "seed": 42},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
    }
    req = Request(
        f"{OLLAMA_URL}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urlopen(req, timeout=180) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    elapsed = time.perf_counter() - t0
    content = (raw.get("message", {}).get("content") or "").strip()
    content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.IGNORECASE | re.DOTALL).strip()
    try:
        parsed = json.loads(content)
        text = str(parsed.get("rewritten_text", "")).strip()
        amb = str(parsed.get("ambiguity_flag", "")).strip()
        return text, amb, elapsed
    except Exception:
        return content, "PARSE_FALLBACK", elapsed


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local Ollama Punjabi rewrite trial or batch.")
    parser.add_argument("--input", type=Path, required=True, help="Human-authored base CSV.")
    parser.add_argument("--model", required=True, help="Local Ollama model tag.")
    parser.add_argument("--run-id", required=True, help="Unique generation run ID.")
    parser.add_argument("--groups", help="Comma-separated group_ids (e.g. G001,G002,G003).")
    parser.add_argument("--output-csv", type=Path, required=True, help="Output 25-column review CSV.")
    parser.add_argument("--output-md", type=Path, help="Optional Markdown summary table.")
    parser.add_argument("--cand-prefix", default="CAND_T", help="Candidate ID prefix.")
    args = parser.parse_args()

    allowed_groups = {g.strip() for g in args.groups.split(",")} if args.groups else None
    digest = get_model_digest(args.model)
    model_id = f"ollama:{args.model}@{digest}"
    ts = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")

    with args.input.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    targets = [
        r for r in rows
        if r.get("collection_mode", "").strip() == "hybrid"
        and (allowed_groups is None or r["group_id"].strip() in allowed_groups)
    ]

    csv_rows: list[dict[str, str]] = []
    md_lines = [
        f"# Local Rewrite Run `{args.run_id}` (`PENDING` Human Review)",
        "",
        f"- **Model:** `{model_id}`",
        f"- **Prompt Version:** `{PROMPT_VERSION}`",
        f"- **Source Dataset:** `{args.input}`",
        f"- **Groups Selected:** `{len(targets)}` (Expected candidates: `{len(targets) * 2}`)",
        "",
        "| ID | Group | Intent | Src → Target | Generated Candidate | Auto QA | Time (s) |",
        "| :--- | :---: | :---: | :---: | :--- | :--- | :---: |",
    ]

    cand_idx = 1
    total_time = 0.0
    for r in targets:
        gid = r["group_id"].strip()
        fam = r["scenario_family_id"].strip()
        intent = r["intent"].strip()
        srep = r["human_base_representation"].strip()
        base = r["human_base_text"].strip()
        for trep in ["gurmukhi", "romanized", "code_mixed"]:
            if trep == srep:
                continue
            cid = f"{args.cand_prefix}{cand_idx:02d}"
            text, amb, elapsed = call_ollama(args.model, intent, srep, trep, base)
            total_time += elapsed
            flags = screen_representation(text, trep)
            if amb:
                flags.append(f"amb:{amb}")
            flag_str = "; ".join(flags) if flags else "PASS"
            print(f"{cid} ({gid} {srep}->{trep}) [{elapsed:.1f}s] {flag_str}: {text}")

            row = {c: "" for c in REVIEW_WORKSHEET_COLUMNS_V2}
            row.update(
                {
                    "candidate_id": cid,
                    "group_id": gid,
                    "scenario_family_id": fam,
                    "intent": intent,
                    "source_representation": srep,
                    "human_base_text": base,
                    "generated_representation": trep,
                    "generated_candidate_text": text,
                    "generation_model": model_id,
                    "generation_run_id": args.run_id,
                    "generation_prompt_version": PROMPT_VERSION,
                    "generated_at_utc": ts,
                    "review_decision": "PENDING",
                    "review_notes": f"elapsed_s={elapsed:.2f}; auto_qa={flag_str}",
                }
            )
            csv_rows.append(row)
            md_lines.append(
                f"| {cid} | {gid} | {intent} | `{srep} → {trep}` | {text} | `{flag_str}` | {elapsed:.1f} |"
            )
            cand_idx += 1

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=REVIEW_WORKSHEET_COLUMNS_V2)
        w.writeheader()
        w.writerows(csv_rows)

    md_lines.extend(["", f"- **Total Candidates:** `{len(csv_rows)}`", f"- **Total Inference Time:** `{total_time:.1f} s`"])
    if args.output_md:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(f"DONE: {len(csv_rows)} candidates written to {args.output_csv} in {total_time:.1f}s")


if __name__ == "__main__":
    main()
