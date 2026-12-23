"""Step 01: Structured OpenAlex literature retrieval and verified BibTeX generation.

Usage:
    python3 src/01_fetch_openalex.py --mode pilot
    python3 src/01_fetch_openalex.py --mode full
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils import (
    HTTP_TIMEOUT,
    OPENALEX_WORKS_URL,
    ensure_dirs,
    format_bibtex_entry,
    get_openalex_api_key,
    load_config,
    make_bibtex_key,
    set_seed,
    verify_doi_crossref,
    verify_doi_openalex,
)

SELECT_FIELDS = "id,doi,title,publication_year,authorships,primary_location,cited_by_count,open_access,type"


def build_openalex_filter(config: dict[str, Any]) -> str:
    """Build structured OpenAlex filter string from YAML config (no broad search=)."""
    lit = config["literature_search"]
    yr_min = int(lit["publication_year_min"])
    yr_max = int(lit["publication_year_max"])
    parts = [
        f"publication_year:{yr_min}-{yr_max}",
        "type:article|preprint",
    ]
    filter_terms = lit.get("openalex_filter_terms", [])
    if filter_terms:
        combined = " AND ".join(filter_terms)
        parts.append(f"title_and_abstract.search:{combined}")
    return ",".join(parts)


def fetch_openalex_works(
    config: dict[str, Any],
    mode: str,
    api_key: str | None = None,
    session: requests.Session | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fetch OpenAlex records using cursor pagination, filter=, and minimal select=."""
    sess = session or requests.Session()
    max_records = int(config["execution_limits"][mode]["openalex_max_records"])
    per_page = min(200, max_records)
    filter_str = build_openalex_filter(config)

    headers: dict[str, str] = {"User-Agent": "ai-generated-image-aversion-pipeline/1.0"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    records: list[dict[str, Any]] = []
    cursor = "*"
    total_available: int | None = None
    pages_fetched = 0
    last_status = None

    while len(records) < max_records and cursor:
        params: dict[str, Any] = {
            "filter": filter_str,
            "select": SELECT_FIELDS,
            "per-page": min(per_page, max_records - len(records)),
            "cursor": cursor,
        }
        if api_key:
            params["api_key"] = api_key

        resp = sess.get(OPENALEX_WORKS_URL, params=params, headers=headers, timeout=HTTP_TIMEOUT)
        last_status = resp.status_code
        if resp.status_code != 200:
            raise RuntimeError(
                f"OpenAlex API request failed with HTTP {resp.status_code}: {resp.text[:300]}"
            )
        payload = resp.json()
        meta = payload.get("meta", {})
        if total_available is None:
            total_available = meta.get("count")
        results = payload.get("results", [])
        if not results:
            break
        for w in results:
            loc = w.get("primary_location") or {}
            src = loc.get("source") or {}
            oa = w.get("open_access") or {}
            authors = [
                a.get("author", {}).get("display_name", "")
                for a in (w.get("authorships") or [])
                if a.get("author", {}).get("display_name")
            ]
            records.append(
                {
                    "openalex_id": w.get("id", ""),
                    "doi": (w.get("doi") or "").replace("https://doi.org/", ""),
                    "title": (w.get("title") or "").strip(),
                    "publication_year": w.get("publication_year"),
                    "type": w.get("type", ""),
                    "authors": "; ".join(authors[:10]),
                    "first_author": authors[0] if authors else "",
                    "venue": (src.get("display_name") or "").strip(),
                    "cited_by_count": w.get("cited_by_count", 0),
                    "is_oa": bool(oa.get("is_oa", False)),
                }
            )
        pages_fetched += 1
        cursor = meta.get("next_cursor")
        if len(results) < params["per-page"]:
            break

    meta_summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "http_status": last_status,
        "filter": filter_str,
        "select": SELECT_FIELDS,
        "total_available_openalex": total_available,
        "records_retrieved": len(records),
        "pages_fetched": pages_fetched,
        "api_key_used": bool(api_key),
    }
    return records, meta_summary


def build_verified_bibtex(
    anchor_dois: list[str],
    api_key: str | None = None,
    session: requests.Session | None = None,
) -> tuple[str, list[dict[str, Any]], list[str]]:
    """Verify every anchor DOI via Crossref/OpenAlex and build BibTeX content."""
    sess = session or requests.Session()
    entries: list[str] = []
    verified: list[dict[str, Any]] = []
    failed: list[str] = []
    used_keys: set[str] = set()

    for doi in anchor_dois:
        rec = None
        try:
            rec = verify_doi_crossref(doi, session=sess)
        except Exception:
            rec = None
        if rec is None:
            try:
                rec = verify_doi_openalex(doi, api_key=api_key, session=sess)
            except Exception:
                rec = None
        if rec is None:
            failed.append(doi)
            continue
        base_key = make_bibtex_key(rec)
        key = base_key
        suffix = 1
        while key in used_keys:
            key = f"{base_key}_{suffix}"
            suffix += 1
        used_keys.add(key)
        rec["cite_key"] = key
        verified.append(rec)
        entries.append(format_bibtex_entry(rec, cite_key=key))

    header = (
        "% Auto-generated by src/01_fetch_openalex.py\n"
        "% Every entry is verified against Crossref or OpenAlex API.\n\n"
    )
    return header + "\n\n".join(entries) + "\n", verified, failed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch OpenAlex works and build verified references.bib")
    parser.add_argument("--mode", choices=["pilot", "full"], default=None, help="Execution mode (pilot or full)")
    parser.add_argument("--config", type=Path, default=None, help="Path to YAML config file")
    parser.add_argument("--skip-bibtex", action="store_true", help="Skip anchor DOI verification / BibTeX rebuild")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    mode = args.mode or config["project"]["mode"]
    set_seed(int(config["project"]["random_seed"]))
    dirs = ensure_dirs()

    api_key = get_openalex_api_key()
    if not api_key:
        print("WARNING: OPENALEX_API_KEY is not set; OpenAlex may rate-limit requests (HTTP 429).", file=sys.stderr)

    records, summary = fetch_openalex_works(config, mode=mode, api_key=api_key)
    df = pd.DataFrame(records)
    parquet_path = dirs["raw"] / "openalex_works.parquet"
    df.to_parquet(parquet_path, index=False)

    if not args.skip_bibtex:
        anchor_dois = list(config.get("anchor_dois", []))
        bib_text, verified, failed = build_verified_bibtex(anchor_dois, api_key=api_key)
        bib_path = dirs["manuscript"] / "references.bib"
        bib_path.write_text(bib_text, encoding="utf-8")
        summary["anchor_dois_verified"] = len(verified)
        summary["anchor_dois_failed"] = failed
        summary["references_bib_path"] = str(bib_path.relative_to(REPO_ROOT))
        if failed:
            print(f"ERROR: Failed to verify anchor DOIs: {failed}", file=sys.stderr)
            return 1

    summary_path = dirs["literature"] / "openalex_search_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        f"[01_fetch_openalex] mode={mode} retrieved={summary['records_retrieved']} "
        f"total_available={summary['total_available_openalex']} "
        f"anchor_verified={summary.get('anchor_dois_verified', 'skipped')}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
