"""Audit manuscript/manuscript.qmd for placeholders, AI rhetoric, abstract word limit,
broken audited_outputs references, and optional double-blind identity leaks.

Usage:
    python3 scripts/audit_manuscript.py
    python3 scripts/audit_manuscript.py --blind
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent

PLACEHOLDER_PATTERNS = [
    r"\bTODO\b",
    r"\bTBD\b",
    r"\bXXX\b",
    r"Replace this paragraph",
]

AI_CLICHE_TERMS = [
    "delve",
    "delves",
    "delving",
    "tapestry",
    "groundbreaking",
    "paradigm shift",
    "testament to",
    "unprecedented",
    "game-changer",
    "game changer",
    "seamlessly",
    "multifaceted",
    "underscore the importance",
    "shed light on",
]


def split_frontmatter(text: str) -> tuple[dict, str]:
    """Parse YAML frontmatter and body from a Quarto Markdown file."""
    if not text.startswith("---\n"):
        return {}, text
    end = text.find("\n---\n", 4)
    if end == -1:
        return {}, text
    fm_raw = text[4:end]
    body = text[end + 5 :]
    meta = yaml.safe_load(fm_raw) or {}
    return meta, body


def count_words(text: str) -> int:
    return len(re.findall(r"\b[\w'-]+\b", text))


def audit_text(
    qmd_text: str,
    abstract_max_words: int = 250,
    blind: bool = False,
    sensitive_tokens: list[str] | None = None,
    repo_root: Path = REPO_ROOT,
) -> list[str]:
    """Return list of audit error messages (empty list means PASS)."""
    errors: list[str] = []
    meta, body = split_frontmatter(qmd_text)

    # 1. Placeholders
    for pat in PLACEHOLDER_PATTERNS:
        matches = re.findall(pat, qmd_text)
        if matches:
            errors.append(f"Unresolved placeholder matching /{pat}/ ({len(matches)}x)")

    # 2. AI cliches / hyperbolic phrasing (scan abstract + body)
    abstract = str(meta.get("abstract") or "").strip()
    low_text = (abstract + "\n" + body).lower()
    for term in AI_CLICHE_TERMS:
        if re.search(r"\b" + re.escape(term) + r"\b", low_text):
            errors.append(f"AI cliche / hyperbolic term detected: '{term}'")

    # 3. Abstract word limit
    abs_wc = count_words(abstract)
    if abs_wc > abstract_max_words:
        errors.append(f"Abstract exceeds word limit: {abs_wc} > {abstract_max_words}")

    # 4. Referenced audited_outputs paths exist
    refs = set(re.findall(r"audited_outputs/(?:tables|figures)/[A-Za-z0-9_.\-]+", qmd_text))
    for rel in sorted(refs):
        if not (repo_root / rel).exists():
            errors.append(f"Referenced audited output does not exist: {rel}")

    # 5. Double-blind leak check
    if blind and sensitive_tokens:
        for tok in sensitive_tokens:
            if tok and tok.lower() in qmd_text.lower():
                errors.append(f"Double-blind leak detected: '{tok}'")

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit Quarto manuscript before submission")
    parser.add_argument("--qmd", type=Path, default=REPO_ROOT / "manuscript" / "manuscript.qmd")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "config" / "search_config.yaml")
    parser.add_argument("--author-config", type=Path, default=REPO_ROOT / "config" / "author_metadata.yaml")
    parser.add_argument("--blind", action="store_true", help="Enforce double-anonymous leak checks")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    max_words = int(cfg.get("target_journal", {}).get("abstract_max_words", 250))

    sensitive: list[str] = []
    if args.author_config.exists():
        acfg = yaml.safe_load(args.author_config.read_text(encoding="utf-8")) or {}
        sensitive = list(acfg.get("sensitive_tokens", []))

    qmd_text = args.qmd.read_text(encoding="utf-8")
    errors = audit_text(
        qmd_text,
        abstract_max_words=max_words,
        blind=args.blind,
        sensitive_tokens=sensitive,
        repo_root=REPO_ROOT,
    )
    if errors:
        print(f"[audit_manuscript] FAIL ({len(errors)} issue(s)):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(f"[audit_manuscript] PASS (abstract<= {max_words} words, blind={args.blind}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
