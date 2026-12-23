"""Shared utilities for the AI-generated image aversion research pipeline."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import requests
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "search_config.yaml"

OPENALEX_WORKS_URL = "https://api.openalex.org/works"
CROSSREF_WORKS_URL = "https://api.crossref.org/works"
HTTP_TIMEOUT = 30


def load_config(path: Path | str | None = None) -> dict[str, Any]:
    """Load YAML pipeline configuration."""
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    with cfg_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def set_seed(seed: int = 42) -> None:
    """Fix random seeds across Python and NumPy for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)


def ensure_dirs() -> dict[str, Path]:
    """Ensure required pipeline output directories exist."""
    dirs = {
        "raw": REPO_ROOT / "data" / "raw",
        "processed": REPO_ROOT / "data" / "processed",
        "literature": REPO_ROOT / "literature",
        "tables": REPO_ROOT / "audited_outputs" / "tables",
        "figures": REPO_ROOT / "audited_outputs" / "figures",
        "manuscript": REPO_ROOT / "manuscript",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


def get_openalex_api_key() -> str | None:
    """Read OPENALEX_API_KEY from environment (never hardcoded or logged)."""
    key = os.environ.get("OPENALEX_API_KEY", "").strip()
    if key:
        return key
    try:
        from google.colab import userdata  # type: ignore[import-not-found]

        colab_key = (userdata.get("OPENALEX_API_KEY") or "").strip()
        if colab_key:
            return colab_key
    except Exception:
        pass
    return None


def _normalize_doi(doi: str) -> str:
    cleaned = doi.strip()
    for prefix in ("https://doi.org/", "http://doi.org/", "doi:"):
        if cleaned.lower().startswith(prefix):
            cleaned = cleaned[len(prefix) :]
    return cleaned.strip()


def verify_doi_crossref(doi: str, session: requests.Session | None = None) -> dict[str, Any] | None:
    """Verify a DOI against Crossref API and return normalized BibTeX metadata."""
    norm_doi = _normalize_doi(doi)
    sess = session or requests.Session()
    headers = {"User-Agent": "ai-generated-image-aversion-research-pipeline/1.0 (mailto:research@example.org)"}
    resp = sess.get(f"{CROSSREF_WORKS_URL}/{norm_doi}", headers=headers, timeout=HTTP_TIMEOUT)
    if resp.status_code != 200:
        return None
    msg = resp.json().get("message", {})
    authors = []
    for a in msg.get("author", []):
        family = a.get("family", "").strip()
        given = a.get("given", "").strip()
        if family and given:
            authors.append(f"{family}, {given}")
        elif family:
            authors.append(family)
        elif a.get("name"):
            authors.append(a["name"].strip())

    year = None
    for date_field in ("published-print", "published-online", "issued", "created"):
        parts = msg.get(date_field, {}).get("date-parts", [])
        if parts and parts[0]:
            year = int(parts[0][0])
            break

    title_list = msg.get("title", [])
    journal_list = msg.get("container-title", [])
    pages = msg.get("page") or msg.get("article-number") or ""
    entry_type = "article" if msg.get("type") in ("journal-article", "article") else "misc"

    return {
        "doi": norm_doi,
        "entry_type": entry_type,
        "title": title_list[0].strip() if title_list else "",
        "authors": authors,
        "year": year,
        "journal": journal_list[0].strip() if journal_list else "",
        "volume": str(msg.get("volume", "")).strip(),
        "number": str(msg.get("issue", "")).strip(),
        "pages": str(pages).strip(),
        "source": "crossref",
    }


def verify_doi_openalex(
    doi: str,
    api_key: str | None = None,
    session: requests.Session | None = None,
) -> dict[str, Any] | None:
    """Verify a DOI against OpenAlex API and return normalized BibTeX metadata."""
    norm_doi = _normalize_doi(doi)
    sess = session or requests.Session()
    params: dict[str, str] = {
        "select": "id,doi,title,publication_year,authorships,primary_location,biblio,type"
    }
    headers: dict[str, str] = {}
    if api_key:
        params["api_key"] = api_key
        headers["Authorization"] = f"Bearer {api_key}"

    resp = sess.get(
        f"{OPENALEX_WORKS_URL}/https://doi.org/{norm_doi}",
        params=params,
        headers=headers,
        timeout=HTTP_TIMEOUT,
    )
    if resp.status_code != 200:
        return None
    data = resp.json()
    authors = [
        a.get("author", {}).get("display_name", "").strip()
        for a in data.get("authorships", [])
        if a.get("author", {}).get("display_name")
    ]
    loc = data.get("primary_location") or {}
    source = loc.get("source") or {}
    biblio = data.get("biblio") or {}
    first_page = biblio.get("first_page") or ""
    last_page = biblio.get("last_page") or ""
    pages = f"{first_page}--{last_page}" if (first_page and last_page and first_page != last_page) else str(first_page)

    return {
        "doi": norm_doi,
        "entry_type": "article" if data.get("type") == "article" else "misc",
        "title": (data.get("title") or "").strip(),
        "authors": authors,
        "year": data.get("publication_year"),
        "journal": (source.get("display_name") or "").strip(),
        "volume": str(biblio.get("volume") or "").strip(),
        "number": str(biblio.get("issue") or "").strip(),
        "pages": pages,
        "source": "openalex",
    }


def make_bibtex_key(record: dict[str, Any]) -> str:
    """Build a deterministic BibTeX citation key (AuthorYearFirstword)."""
    authors = record.get("authors") or ["anon"]
    first_author = authors[0].split(",")[0].split()[-1]
    first_author_clean = "".join(ch for ch in first_author.lower() if ch.isalnum()) or "anon"
    year = record.get("year") or "nd"
    words = ["".join(ch for ch in w.lower() if ch.isalnum()) for w in (record.get("title") or "").split()]
    stop = {"a", "an", "the", "of", "in", "on", "for", "and", "to", "toward", "towards"}
    keyword = next((w for w in words if w and w not in stop), "work")
    return f"{first_author_clean}{year}{keyword}"


def format_bibtex_entry(record: dict[str, Any], cite_key: str | None = None) -> str:
    """Format a verified metadata dict as a BibTeX entry string."""
    key = cite_key or make_bibtex_key(record)
    etype = record.get("entry_type", "article")
    author_str = " and ".join(record.get("authors") or [])
    fields = [
        ("author", author_str),
        ("title", record.get("title", "")),
        ("journal", record.get("journal", "")),
        ("year", str(record.get("year") or "")),
        ("volume", record.get("volume", "")),
        ("number", record.get("number", "")),
        ("pages", record.get("pages", "")),
        ("doi", record.get("doi", "")),
    ]
    lines = [f"@{etype}{{{key},"]
    for fname, val in fields:
        if val:
            escaped = str(val).replace("{", "\\{").replace("}", "\\}")
            lines.append(f"  {fname} = {{{escaped}}},")
    lines.append("}")
    return "\n".join(lines)
