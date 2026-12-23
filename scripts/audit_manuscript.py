"""Audit manuscript/manuscript.qmd for placeholders, empirical AI-writing markers (Yamane, 2026),
copula density floor, abstract word limit, broken audited_outputs references, and optional
double-blind identity leaks.

Usage:
    python3 scripts/audit_manuscript.py
    python3 scripts/audit_manuscript.py --blind
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from collections import Counter
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent

PLACEHOLDER_PATTERNS = [
    r"\bTODO\b",
    r"\bTBD\b",
    r"\bXXX\b",
    r"Replace this paragraph",
]

# 12 first-generation focal AI markers (with inflection stems) anchored in Kobak et al. (2025),
# Geng & Trotta (2025), and Yamane (2026).
GEN1_MARKER_RE = re.compile(
    r"\b(delv|underscor|meticul|intricat|pivotal|tapestr|realm|testament|showcas|commendabl|crucial|boast)[a-z]*\b",
    flags=re.IGNORECASE,
)

# 12 second-generation style markers tracked by Yamane (2026).
GEN2_TERMS = [
    "foster",
    "nuanced",
    "multifaceted",
    "illuminating",
    "imperative",
    "landscape",
    "interplay",
    "additionally",
    "significant",
    "effectively",
    "comprehensive",
    "robust",
]

BOILERPLATE_TERMS = [
    "theoretical and practical implications",
    "managerial implications",
    "practical implications",
    "bridges the gap",
    "sheds new light",
    "shed light on",
    "together, these findings",
    "address these gaps",
    "persistent paradox",
    "striking paradox",
    "striking",
    "groundbreaking",
    "paradigm shift",
    "unprecedented",
    "game-changer",
    "game changer",
    "seamlessly",
    "multifaceted",
    "underscore the importance",
]

COPULA_FLOOR_PER_100W = 1.40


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


def compute_style_metrics(text: str) -> dict[str, float | int | list[str]]:
    """Compute lexical and syntactic style metrics calibrated against Yamane (2026)."""
    toks = re.findall(r"[A-Za-z']+", text.lower())
    n = len(toks)
    if n == 0:
        return {
            "words": 0,
            "is_are_per_100w": 0.0,
            "long_word_pct": 0.0,
            "entropy_bits": 0.0,
            "gen1_matches": [],
            "gen2_matches": [],
            "bold_bullets": 0,
            "em_dashes": 0,
        }
    copula = sum(1 for t in toks if t in ("is", "are")) * 100.0 / n
    long_pct = sum(1 for t in toks if len(t) >= 9) * 100.0 / n
    cnt = Counter(toks)
    ent = -sum((c / n) * math.log2(c / n) for c in cnt.values())
    gen1_matches = sorted(set(m.group(0).lower() for m in GEN1_MARKER_RE.finditer(text)))
    gen2_matches: list[str] = []
    low = text.lower()
    for term in GEN2_TERMS:
        if re.search(r"\b" + re.escape(term) + r"\b", low):
            gen2_matches.append(term)
    bold_bullets = len(re.findall(r"^\s*[-*]\s+\*\*", text, flags=re.MULTILINE))
    em_dashes = text.count("—")
    return {
        "words": n,
        "is_are_per_100w": copula,
        "long_word_pct": long_pct,
        "entropy_bits": ent,
        "gen1_matches": gen1_matches,
        "gen2_matches": gen2_matches,
        "bold_bullets": bold_bullets,
        "em_dashes": em_dashes,
    }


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
    abstract = str(meta.get("abstract") or "").strip()
    combined = abstract + "\n" + body
    low_text = combined.lower()

    # 1. Placeholders
    for pat in PLACEHOLDER_PATTERNS:
        matches = re.findall(pat, qmd_text)
        if matches:
            errors.append(f"Unresolved placeholder matching /{pat}/ ({len(matches)}x)")

    # 2. First-generation focal AI markers (stem/inflection matching)
    gen1_hits = sorted(set(m.group(0).lower() for m in GEN1_MARKER_RE.finditer(combined)))
    for hit in gen1_hits:
        errors.append(f"Gen-1 AI marker detected: '{hit}'")

    # 3. Boilerplate / hyperbolic phrasing
    for term in BOILERPLATE_TERMS:
        if re.search(r"\b" + re.escape(term) + r"\b", low_text):
            errors.append(f"Boilerplate / AI cliche term detected: '{term}'")

    # 4. Abstract word limit
    abs_wc = count_words(abstract)
    if abs_wc > abstract_max_words:
        errors.append(f"Abstract exceeds word limit: {abs_wc} > {abstract_max_words}")

    # 5. Simple copula floor (is/are per 100 words; pre-2023 human baseline 1.42-2.04)
    abs_m = compute_style_metrics(abstract)
    body_m = compute_style_metrics(body)
    if int(abs_m["words"]) >= 80 and float(abs_m["is_are_per_100w"]) < COPULA_FLOOR_PER_100W:
        errors.append(
            f"Abstract simple copula density (is/are) below human floor: "
            f"{float(abs_m['is_are_per_100w']):.2f} < {COPULA_FLOOR_PER_100W:.2f} per 100w"
        )
    if int(body_m["words"]) >= 200 and float(body_m["is_are_per_100w"]) < COPULA_FLOOR_PER_100W:
        errors.append(
            f"Body simple copula density (is/are) below human floor: "
            f"{float(body_m['is_are_per_100w']):.2f} < {COPULA_FLOOR_PER_100W:.2f} per 100w"
        )

    # 6. Referenced audited_outputs paths exist
    refs = set(re.findall(r"audited_outputs/(?:tables|figures)/[A-Za-z0-9_.\-]+", qmd_text))
    for rel in sorted(refs):
        if not (repo_root / rel).exists():
            errors.append(f"Referenced audited output does not exist: {rel}")

    # 7. Double-blind leak check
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
    meta, body = split_frontmatter(qmd_text)
    abstract = str(meta.get("abstract") or "").strip()
    abs_m = compute_style_metrics(abstract)
    body_m = compute_style_metrics(body)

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

    all_gen2 = sorted(set(abs_m["gen2_matches"]) | set(body_m["gen2_matches"]))
    print(
        f"[audit_manuscript] PASS (abstract={count_words(abstract)}/{max_words} words, blind={args.blind}) | "
        f"abs_is_are={float(abs_m['is_are_per_100w']):.2f}/100w, "
        f"body_is_are={float(body_m['is_are_per_100w']):.2f}/100w, "
        f"abs_long_w={float(abs_m['long_word_pct']):.1f}%, "
        f"abs_entropy={float(abs_m['entropy_bits']):.2f}, "
        f"gen1=0, gen2={len(all_gen2)} ({all_gen2}), "
        f"bold_bullets={int(body_m['bold_bullets'])}, "
        f"em_dashes={int(body_m['em_dashes'])}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
