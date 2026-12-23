"""Build both Double-Anonymous (Submission) and Preprint DOCX + TEX outputs via Pandoc.

Enforces submission gates before every build:
  1. scripts/verify_references.py (all BibTeX entries carry verified DOIs)
  2. manuscript/highlights.md (3-5 bullets, each <= 85 characters)
  3. scripts/audit_manuscript.py --blind (for anonymized build)
  4. scripts/audit_manuscript.py (for preprint build)
Restores manuscript/manuscript.qmd to blind mode upon exit for safe submission handling.

Usage:
    python3 scripts/build_submission.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
QMD_PATH = REPO_ROOT / "manuscript" / "manuscript.qmd"
BIB_PATH = REPO_ROOT / "manuscript" / "references.bib"
HIGHLIGHTS_PATH = REPO_ROOT / "manuscript" / "highlights.md"
OUT_DIR = REPO_ROOT / "manuscript" / "_output"


def _run(cmd: list[str], label: str) -> None:
    print(f"[build_submission] {label}: {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=REPO_ROOT, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Step failed ({label}) with exit code {proc.returncode}")


def check_highlights(path: Path, min_bullets: int = 3, max_bullets: int = 5, max_chars: int = 85) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing highlights file: {path}")
    bullets = [
        line.strip()[2:].strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip().startswith("- ")
    ]
    if not (min_bullets <= len(bullets) <= max_bullets):
        raise ValueError(f"Highlights must have {min_bullets}-{max_bullets} bullets; found {len(bullets)}")
    for i, b in enumerate(bullets, 1):
        if len(b) > max_chars:
            raise ValueError(f"Highlight {i} exceeds {max_chars} chars ({len(b)}): {b}")
        print(f"  Highlight {i} ({len(b)}/{max_chars} chars): OK")


def _pandoc_build(stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    common = [
        "pandoc",
        str(QMD_PATH),
        "--from=markdown+yaml_metadata_block+tex_math_dollars+pipe_tables+raw_tex",
        "--citeproc",
        f"--bibliography={BIB_PATH}",
        f"--resource-path={REPO_ROOT}:{REPO_ROOT / 'manuscript'}",
        "--number-sections",
    ]
    docx_out = OUT_DIR / f"{stem}.docx"
    tex_out = OUT_DIR / f"{stem}.tex"
    _run(common + [f"--output={docx_out}"], f"pandoc docx ({stem})")
    _run(common + ["--standalone", f"--output={tex_out}"], f"pandoc tex ({stem})")


def main() -> int:
    py = sys.executable
    try:
        _run([py, "scripts/verify_references.py"], "verify references")
        check_highlights(HIGHLIGHTS_PATH)

        # 1. Double-Anonymous Submission build
        _run([py, "scripts/apply_metadata.py", "--mode", "blind"], "apply blind metadata")
        _run([py, "scripts/audit_manuscript.py", "--blind"], "audit blind manuscript")
        _pandoc_build("CHB_Manuscript_Anonymized")

        # 2. Preprint build
        _run([py, "scripts/apply_metadata.py", "--mode", "preprint"], "apply preprint metadata")
        _run([py, "scripts/audit_manuscript.py"], "audit preprint manuscript")
        _pandoc_build("CHB_Manuscript_Preprint")

        # Restore safe default (blind) on master QMD
        _run([py, "scripts/apply_metadata.py", "--mode", "blind"], "restore blind default")
    except Exception as exc:
        print(f"[build_submission] FAIL: {exc}", file=sys.stderr)
        return 1

    print("[build_submission] SUCCESS: Built anonymized and preprint DOCX/TEX outputs in manuscript/_output/.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
