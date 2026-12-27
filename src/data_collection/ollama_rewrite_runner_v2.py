"""Versioned local Ollama rewrite runner v2 (preserves ollama_rewrite_runner.py).

Reads prompts/linguistic_rewrite_v2.md (prompt_rewrite_v2.0), uses fixed
bounded inference parameters (num_ctx=2048, num_predict=160, temperature=0.2,
seed=42), records GPU/RAM snapshots, and runs screen_representation_v2().
"""

import argparse
import csv
import datetime as dt
import json
import re
import subprocess
import time
from pathlib import Path
from urllib.request import Request, urlopen

from hybrid_review_v2 import REVIEW_WORKSHEET_COLUMNS_V2
from representation_qa_v2 import screen_representation_v2

OLLAMA_URL = "http://localhost:11434"
PROMPT_FILE = Path(__file__).resolve().parents[2] / "prompts" / "linguistic_rewrite_v2.md"
PROMPT_VERSION = "prompt_rewrite_v2.0"

INFERENCE_OPTIONS = {
    "temperature": 0.2,
    "seed": 42,
    "num_ctx": 2048,
    "num_predict": 160,
}


def load_system_prompt(path: Path = PROMPT_FILE) -> str:
    """Extract the first fenced text block from prompts/linguistic_rewrite_v2.md."""
    raw = path.read_text(encoding="utf-8")
    m = re.search(r"```text\s*\n(.*?)\n```", raw, re.DOTALL)
    if not m:
        raise ValueError(f"Could not extract system prompt block from {path}")
    return m.group(1).strip()


def get_model_info(model: str) -> dict:
    """Query Ollama /api/tags for exact digest, size, parameter count, and quantization."""
    try:
        with urlopen(f"{OLLAMA_URL}/api/tags", timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        for m in data.get("models", []):
            if m.get("name") == model:
                det = m.get("details", {})
                return {
                    "digest": m.get("digest", "unknown")[:16],
                    "size_gb": round(m.get("size", 0) / (1024**3), 2),
                    "parameter_size": det.get("parameter_size", "unknown"),
                    "quantization_level": det.get("quantization_level", "unknown"),
                }
    except Exception:
        pass
    return {"digest": "unknown", "size_gb": 0.0, "parameter_size": "unknown", "quantization_level": "unknown"}


def get_gpu_mem_mib() -> str:
    """Return current GPU memory used/total via nvidia-smi."""
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
    except Exception:
        return "unavailable"


def get_system_ram_gb() -> str:
    """Return free/total system RAM in GB via Win32_OperatingSystem."""
    try:
        ps = (
            "$os = Get-CimInstance Win32_OperatingSystem; "
            "$f = [math]::Round($os.FreePhysicalMemory/1MB,2); "
            "$t = [math]::Round($os.TotalVisibleMemorySize/1MB,2); "
            "Write-Output \"$($t-$f)/$t GB used ($f GB free)\""
        )
        return subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", ps],
            text=True,
            timeout=10,
        ).strip()
    except Exception:
        return "unavailable"


def call_ollama_v2(
    model: str,
    system_prompt: str,
    intent: str,
    src_rep: str,
    tgt_rep: str,
    base_text: str,
) -> tuple[str, str, float]:
    user_msg = (
        f"Intent (disambiguation only — never output inside text): {intent}\n"
        f"Source Representation: {src_rep}\n"
        f"Target Representation: {tgt_rep}\n"
        f"Original Human-Authored Query: {base_text}"
    )
    payload = {
        "model": model,
        "stream": False,
        "format": "json",
        "options": INFERENCE_OPTIONS,
        "messages": [
            {"role": "system", "content": system_prompt},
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
        return str(parsed.get("rewritten_text", "")).strip(), str(parsed.get("ambiguity_flag", "")).strip(), elapsed
    except Exception:
        return content, "PARSE_FALLBACK", elapsed


def main() -> None:
    parser = argparse.ArgumentParser(description="Versioned local Ollama runner v2 (prompt_rewrite_v2.0).")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--groups", required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    parser.add_argument("--cand-prefix", default="CAND_V2_")
    args = parser.parse_args()

    system_prompt = load_system_prompt()
    info = get_model_info(args.model)
    model_id = f"ollama:{args.model}@{info['digest']}"
    allowed_groups = {g.strip() for g in args.groups.split(",")}
    ts = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")

    with args.input.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    targets = [r for r in rows if r["collection_mode"].strip() == "hybrid" and r["group_id"].strip() in allowed_groups]

    csv_rows: list[dict[str, str]] = []
    md_lines = [
        f"# Local Comparison Run `{args.run_id}` (`PENDING` Human Review)",
        "",
        f"- **Model:** `{model_id}` (params=`{info['parameter_size']}`, quant=`{info['quantization_level']}`, size=`{info['size_gb']} GB`)",
        f"- **Prompt Version:** `{PROMPT_VERSION}` (few-shot refs: `G010`, `G019`, `G039`)",
        f"- **Options:** `{json.dumps(INFERENCE_OPTIONS)}`",
        "",
        "| ID | Group | Src → Target | Generated Candidate | Auto QA v2 | Time (s) |",
        "| :--- | :---: | :---: | :--- | :--- | :---: |",
    ]

    cand_idx = 1
    total_time = 0.0
    gpu_peak = "unavailable"
    ram_snap = "unavailable"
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
            text, amb, elapsed = call_ollama_v2(args.model, system_prompt, intent, srep, trep, base)
            total_time += elapsed
            gpu_peak = get_gpu_mem_mib()
            ram_snap = get_system_ram_gb()
            flags = screen_representation_v2(text, trep, source_text=base)
            if amb:
                flags.append(f"amb:{amb}")
            flag_str = "; ".join(flags) if flags else "PASS"
            print(f"{cid} ({gid} {srep}->{trep}) [{elapsed:.1f}s] [GPU {gpu_peak}] [RAM {ram_snap}] {flag_str}: {text}")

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
                    "review_notes": f"elapsed_s={elapsed:.2f}; gpu={gpu_peak}; ram={ram_snap}; auto_qa_v2={flag_str}",
                }
            )
            csv_rows.append(row)
            md_lines.append(f"| {cid} | {gid} | `{srep} → {trep}` | {text} | `{flag_str}` | {elapsed:.1f} |")
            cand_idx += 1

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=REVIEW_WORKSHEET_COLUMNS_V2)
        w.writeheader()
        w.writerows(csv_rows)

    md_lines.extend([
        "",
        f"- **Total Inference Time:** `{total_time:.1f} s`",
        f"- **GPU Memory Snapshot:** `{gpu_peak}`",
        f"- **System RAM Snapshot:** `{ram_snap}`",
    ])
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"DONE: {len(csv_rows)} candidates in {total_time:.1f}s | GPU={gpu_peak} | RAM={ram_snap} | info={info}")


if __name__ == "__main__":
    main()
