"""Step 01b: Export deduplicated OpenAlex candidate table for PRISMA screening (Study 1).

Usage:
    python3 src/01b_export_screening_table.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils import ensure_dirs


def export_screening_candidates(parquet_path: Path, out_csv: Path, top_n: int | None = None) -> pd.DataFrame:
    """Deduplicate OpenAlex works by DOI/title and export lightweight screening CSV."""
    df = pd.read_parquet(parquet_path).copy()
    df["doi_norm"] = df["doi"].fillna("").astype(str).str.strip().str.lower()
    df["title_norm"] = df["title"].fillna("").astype(str).str.strip().str.lower()

    # Deduplicate non-empty DOIs first, then normalized titles
    has_doi = df[df["doi_norm"] != ""].drop_duplicates(subset=["doi_norm"], keep="first")
    no_doi = df[df["doi_norm"] == ""].drop_duplicates(subset=["title_norm"], keep="first")
    dedup = pd.concat([has_doi, no_doi], ignore_index=True)
    dedup = dedup.drop_duplicates(subset=["title_norm"], keep="first")

    dedup = dedup.sort_values(by=["cited_by_count", "publication_year"], ascending=[False, False]).reset_index(drop=True)
    cols = ["openalex_id", "doi", "publication_year", "type", "cited_by_count", "first_author", "title", "venue", "is_oa"]
    keep_cols = [c for c in cols if c in dedup.columns]
    out = dedup[keep_cols].copy()
    if top_n is not None:
        out = out.head(top_n)
    out.insert(0, "rank", range(1, len(out) + 1))
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, index=False)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Export deduplicated OpenAlex PRISMA screening CSV")
    parser.add_argument("--input-parquet", type=Path, default=None)
    parser.add_argument("--out-csv", type=Path, default=None)
    parser.add_argument("--top-n", type=int, default=100)
    args = parser.parse_args()

    dirs = ensure_dirs()
    pq_path = args.input_parquet or (dirs["raw"] / "openalex_works.parquet")
    out_csv = args.out_csv or (dirs["literature"] / "prisma_screening_candidates.csv")
    if not pq_path.exists():
        print(f"ERROR: Missing {pq_path}. Run src/01_fetch_openalex.py --mode full first.", file=sys.stderr)
        return 1

    out = export_screening_candidates(pq_path, out_csv, top_n=args.top_n)
    print(f"[01b_export_screening_table] Exported {len(out)} deduplicated candidates to {out_csv}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
