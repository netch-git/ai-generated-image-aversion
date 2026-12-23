"""Verify every entry in manuscript/references.bib has a DOI (and optionally verify live via Crossref).

Usage:
    python3 scripts/verify_references.py
    python3 scripts/verify_references.py --online
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def parse_bibtex_entries(bib_text: str) -> list[dict[str, str]]:
    """Extract citation keys and DOI fields from a BibTeX file."""
    entries: list[dict[str, str]] = []
    chunks = re.split(r"(?=@\w+\s*\{)", bib_text)
    for chunk in chunks:
        chunk = chunk.strip()
        if not chunk.startswith("@"):
            continue
        header_match = re.match(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", chunk)
        if not header_match:
            continue
        entry_type, cite_key = header_match.group(1), header_match.group(2)
        doi_match = re.search(r"\bdoi\s*=\s*\{([^}]+)\}", chunk, flags=re.IGNORECASE)
        if not doi_match:
            doi_match = re.search(r'\bdoi\s*=\s*"([^"]+)"', chunk, flags=re.IGNORECASE)
        doi = doi_match.group(1).strip() if doi_match else ""
        entries.append({"type": entry_type, "key": cite_key, "doi": doi})
    return entries


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify DOIs in manuscript/references.bib")
    parser.add_argument("--bib", type=Path, default=REPO_ROOT / "manuscript" / "references.bib")
    parser.add_argument("--online", action="store_true", help="Verify each DOI live via Crossref/OpenAlex")
    args = parser.parse_args()

    if not args.bib.exists():
        print(f"ERROR: BibTeX file not found: {args.bib}", file=sys.stderr)
        return 1

    entries = parse_bibtex_entries(args.bib.read_text(encoding="utf-8"))
    if not entries:
        print(f"ERROR: No BibTeX entries found in {args.bib}", file=sys.stderr)
        return 1

    missing_doi = [e["key"] for e in entries if not e["doi"]]
    if missing_doi:
        print(f"ERROR: Entries missing DOI: {missing_doi}", file=sys.stderr)
        return 1

    if args.online:
        import requests
        from src.utils import get_openalex_api_key, verify_doi_crossref, verify_doi_openalex

        sess = requests.Session()
        api_key = get_openalex_api_key()
        failed: list[tuple[str, str]] = []
        for e in entries:
            rec = None
            try:
                rec = verify_doi_crossref(e["doi"], session=sess)
            except Exception:
                rec = None
            if rec is None:
                try:
                    rec = verify_doi_openalex(e["doi"], api_key=api_key, session=sess)
                except Exception:
                    rec = None
            if rec is None:
                failed.append((e["key"], e["doi"]))
            else:
                print(f"  OK [{rec['source']}]: {e['key']} -> {e['doi']}")
        if failed:
            print(f"ERROR: Unverified DOIs: {failed}", file=sys.stderr)
            return 1

    print(f"[verify_references] PASS: {len(entries)} entries verified (online={args.online}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
