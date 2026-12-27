"""Update manifests/artifact_manifest.json to v2.6.0 for Phase P11 completion.

Freezes all P10 artifacts, updates living governance doc hashes, registers all P11
artifacts, and verifies SHA-256 across every registered file.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = ROOT / "manifests/artifact_manifest.json"

P11_NEW_ARTIFACTS = [
    ("src/evaluation/p11_regenerate_p10_plots_v2.py", "source_code", "P11"),
    ("src/evaluation/p11_render_report_html.py", "source_code", "P11"),
    ("src/evaluation/p11_build_and_verify_notebooks.py", "source_code", "P11"),
    ("src/evaluation/p11_package_submission.py", "source_code", "P11"),
    ("results/figures/p10_test_confusion_matrices_v2.png", "figure", "P11"),
    ("results/figures/p10_test_roc_curves_v2.png", "figure", "P11"),
    ("results/figures/p10_test_bootstrap_and_efficiency_v2.png", "figure", "P11"),
    ("results/tables/p11_p10_reconciliation_audit.json", "table", "P11"),
    ("docs/p11_assignment_compliance_matrix.md", "documentation", "P11"),
    ("report/UCS551_Punjabi_Intent_Research_Report.md", "report", "P11"),
    ("report/UCS551_Punjabi_Intent_Research_Report.html", "report", "P11"),
    ("notebooks/01_preprocessing_eda.ipynb", "notebook", "P11"),
    ("notebooks/02_ml_baselines.ipynb", "notebook", "P11"),
    ("notebooks/03_dnn_experiments.ipynb", "notebook", "P11"),
    ("notebooks/04_final_evaluation_and_novelty.ipynb", "notebook", "P11"),
    ("requirements_p11_frozen.txt", "config", "P11"),
    ("docs/REPRODUCIBILITY_GUIDE.md", "documentation", "P11"),
    ("tests/test_p11_submission_integrity.py", "test", "P11"),
    ("docs/phase_reports/P11_submission_and_verification_report.md", "report", "P11"),
]

LIVING_DOCS = {
    "docs/requirement_traceability.md",
    "docs/decision_log.md",
    "docs/project_status.md",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    man = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    man["manifest_version"] = "2.6.0"

    by_path = {a["path"]: a for a in man["artifacts"]}

    # Freeze P10 artifacts & refresh living governance doc hashes
    for a in man["artifacts"]:
        p = a["path"]
        if str(a.get("originating_phase", "")).startswith("P10"):
            a["approval_freeze_status"] = "Frozen"
        if p in LIVING_DOCS:
            fp = ROOT / p
            a["size_bytes"] = fp.stat().st_size
            a["sha256"] = sha256_file(fp)
            a["creation_or_modification_status"] = "Updated (P11)"

    for rel, atype, phase in P11_NEW_ARTIFACTS:
        fp = ROOT / rel
        if not fp.exists():
            raise FileNotFoundError(f"Expected P11 artifact missing: {rel}")
        entry = {
            "path": rel,
            "originating_phase": phase,
            "artifact_type": atype,
            "version": "1.0.0",
            "size_bytes": fp.stat().st_size,
            "sha256": sha256_file(fp),
            "input_dependencies": [],
            "creation_or_modification_status": "Created (P11)",
            "approval_freeze_status": "Pending User Review",
        }
        if rel in by_path:
            by_path[rel].update(entry)
        else:
            man["artifacts"].append(entry)
            by_path[rel] = entry

    MANIFEST_PATH.write_text(json.dumps(man, indent=2), encoding="utf-8")

    # Verify every registered artifact with a sha256
    mismatches = []
    checked = 0
    for a in man["artifacts"]:
        if "sha256" not in a or not a["sha256"]:
            continue
        fp = ROOT / a["path"]
        if not fp.exists():
            mismatches.append((a["path"], "MISSING"))
            continue
        checked += 1
        actual = sha256_file(fp)
        if actual != a["sha256"]:
            mismatches.append((a["path"], f"HASH_MISMATCH expected={a['sha256'][:12]} actual={actual[:12]}"))

    print(f"Manifest v{man['manifest_version']}: checked={checked}, total_entries={len(man['artifacts'])}, MISMATCHES={len(mismatches)}")
    for mm in mismatches:
        print("  MISMATCH:", mm)
    if mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
