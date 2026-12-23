"""Toggle manuscript/manuscript.qmd YAML frontmatter between blind and preprint metadata.

Usage:
    python3 scripts/apply_metadata.py --mode blind
    python3 scripts/apply_metadata.py --mode preprint
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


def apply_metadata_to_qmd(qmd_text: str, meta_profile: dict) -> str:
    """Replace subtitle and author block inside YAML frontmatter safely."""
    if not qmd_text.startswith("---\n"):
        raise ValueError("Manuscript does not start with YAML frontmatter ('---').")
    end = qmd_text.find("\n---\n", 4)
    if end == -1:
        raise ValueError("Closing YAML frontmatter delimiter ('---') not found.")

    fm = yaml.safe_load(qmd_text[4:end]) or {}
    body = qmd_text[end + 5 :]

    fm["subtitle"] = meta_profile["subtitle"]
    authors = []
    for a in meta_profile["authors"]:
        entry = {"name": a["name"], "affiliation": a["affiliation"]}
        if a.get("orcid"):
            entry["orcid"] = a["orcid"]
        authors.append(entry)
    fm["author"] = authors

    new_fm = yaml.safe_dump(fm, sort_keys=False, allow_unicode=True).strip()
    return f"---\n{new_fm}\n---\n{body}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Apply blind or preprint author metadata to manuscript.qmd")
    parser.add_argument("--mode", choices=["blind", "preprint"], required=True)
    parser.add_argument("--qmd", type=Path, default=REPO_ROOT / "manuscript" / "manuscript.qmd")
    parser.add_argument("--author-config", type=Path, default=REPO_ROOT / "config" / "author_metadata.yaml")
    args = parser.parse_args()

    acfg = yaml.safe_load(args.author_config.read_text(encoding="utf-8"))
    if args.mode not in acfg:
        print(f"ERROR: Profile '{args.mode}' not found in {args.author_config}", file=sys.stderr)
        return 1

    updated = apply_metadata_to_qmd(args.qmd.read_text(encoding="utf-8"), acfg[args.mode])
    args.qmd.write_text(updated, encoding="utf-8")
    print(f"[apply_metadata] Applied mode='{args.mode}' to {args.qmd}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
