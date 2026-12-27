"""P11: Build and verify the clean UCS551 submission directory and ZIP archive.

Creates:
  - submission/UCS551_Punjabi_Conversational_AI_Submission/
  - submission/UCS551_Punjabi_Conversational_AI_Submission.zip
  - results/tables/p11_submission_verification.json

Preserves original repo structure and frozen P0 README.md untouched.
Copies docs/REPRODUCIBILITY_GUIDE.md -> submission root README.md
Copies requirements_p11_frozen.txt -> submission root requirements.txt
Excludes .venv/, .git/, __pycache__/, .pytest_cache/, *.pyc, submission/,
scratch/, and any *AI_DRAFT_NOT_APPROVED* files.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SUB_NAME = "UCS551_Punjabi_Conversational_AI_Submission"
SUB_DIR = ROOT / "submission" / SUB_NAME
ZIP_PATH = ROOT / "submission" / f"{SUB_NAME}.zip"
VERIFY_JSON = ROOT / "results/tables/p11_submission_verification.json"

INCLUDE_DIRS = [
    "data/raw",
    "data/processed",
    "data/splits",
    "configs",
    "src",
    "notebooks",
    "results/tables",
    "results/figures",
    "report",
    "tests",
    "docs",
    "manifests",
]

EXCLUDED_DIR_NAMES = {".venv", ".git", "__pycache__", ".pytest_cache", "submission", "scratch", ".ipynb_checkpoints"}
EXCLUDED_SUBSTRINGS = ["AI_DRAFT_NOT_APPROVED", ".pyc"]

REQUIRED_DELIVERABLE_DIRS = [
    "data/raw",
    "data/processed",
    "data/splits",
    "src/data_collection",
    "src/optimization",
    "notebooks",
    "results/tables",
    "results/figures",
    "report",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def is_excluded(rel_path: Path) -> bool:
    if any(part in EXCLUDED_DIR_NAMES for part in rel_path.parts):
        return True
    s = rel_path.as_posix()
    return any(tok in s for tok in EXCLUDED_SUBSTRINGS)


def main() -> None:
    if SUB_DIR.exists():
        shutil.rmtree(SUB_DIR)
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    SUB_DIR.mkdir(parents=True, exist_ok=True)

    copied = 0
    for d in INCLUDE_DIRS:
        src_root = ROOT / d
        if not src_root.exists():
            continue
        for item in sorted(src_root.rglob("*")):
            if not item.is_file():
                continue
            rel = item.relative_to(ROOT)
            if is_excluded(rel):
                continue
            dst = SUB_DIR / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, dst)
            copied += 1

    # Root README.md & requirements.txt inside clean submission folder
    shutil.copy2(ROOT / "docs/REPRODUCIBILITY_GUIDE.md", SUB_DIR / "README.md")
    shutil.copy2(ROOT / "requirements_p11_frozen.txt", SUB_DIR / "requirements.txt")
    copied += 2

    # Build ZIP archive
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for item in sorted(SUB_DIR.rglob("*")):
            if item.is_file():
                arcname = f"{SUB_NAME}/{item.relative_to(SUB_DIR).as_posix()}"
                zf.write(item, arcname)

    # Independent ZIP verification
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"ZIP integrity failure at member: {bad}")
        names = zf.namelist()

        forbidden_hits = [
            n for n in names
            if any(f"/{ex}/" in f"/{n}/" for ex in EXCLUDED_DIR_NAMES if ex != "submission")
            or any(tok in n for tok in EXCLUDED_SUBSTRINGS)
        ]
        if forbidden_hits:
            raise RuntimeError(f"Forbidden entries found in ZIP: {forbidden_hits[:10]}")

        deliv_counts = {}
        for d in REQUIRED_DELIVERABLE_DIRS:
            prefix = f"{SUB_NAME}/{d}/"
            cnt = sum(1 for n in names if n.startswith(prefix))
            if cnt == 0:
                raise RuntimeError(f"Missing required deliverable directory in ZIP: {d}")
            deliv_counts[d] = cnt

        nb_checked = 0
        for n in names:
            if n.endswith(".ipynb"):
                parsed = json.loads(zf.read(n).decode("utf-8"))
                assert parsed.get("nbformat") == 4, f"Invalid nbformat in {n}"
                nb_checked += 1

    zip_sha = sha256_file(ZIP_PATH)
    zip_size = ZIP_PATH.stat().st_size
    info = {
        "submission_dir": str(SUB_DIR.relative_to(ROOT).as_posix()),
        "zip_path": str(ZIP_PATH.relative_to(ROOT).as_posix()),
        "zip_size_bytes": zip_size,
        "zip_size_mb": round(zip_size / (1024 * 1024), 2),
        "zip_sha256": zip_sha,
        "total_files": len(names),
        "testzip_passed": True,
        "forbidden_entries_found": 0,
        "notebooks_validated_in_zip": nb_checked,
        "deliverable_file_counts": deliv_counts,
        "root_files_present": {
            "README.md": f"{SUB_NAME}/README.md" in names,
            "requirements.txt": f"{SUB_NAME}/requirements.txt" in names,
        },
    }
    VERIFY_JSON.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"Submission ZIP built & verified: {ZIP_PATH.name} | {len(names)} files | {info['zip_size_mb']} MB | SHA-256={zip_sha[:16]}...")


if __name__ == "__main__":
    main()
