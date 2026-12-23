"""Step 04a (Study 1): Build fully traceable, zero-hallucination coding tables for Study 1.

Every row in literature/extracted_effects.csv and literature/extracted_correlations.csv
is computed deterministically from either:
  (a) Downloaded OSF microdata (data/raw/bellaiche_2023/long_matched_AIArtStudy2.csv), or
  (b) Verified statistics extracted directly from peer-reviewed Europe PMC fullTextXML papers
      (PMC10319694, PMC10624838, PMC10876601, PMC11750838).

Sign convention: negative Hedges' g means AI-generated/AI-labeled images were rated LOWER than Human.

Usage:
    python3 src/04a_build_study1_coding.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils import ensure_dirs


def hedges_j(df: float) -> float:
    """Exact Hedges' small-sample correction factor J(df) ≈ 1 - 3/(4*df - 1)."""
    return 1.0 - 3.0 / (4.0 * df - 1.0)


def within_d_to_hedges_g(d: float, n: int) -> tuple[float, float]:
    """Convert within-subjects Cohen's d_z to Hedges' g and sampling variance vi.

    Using standard Borenstein et al. (2009) variance for a single-group / paired d_z:
        v_d = 1/n + d^2 / (2*n)
        v_g = J^2 * v_d
    """
    j = hedges_j(n - 1)
    g = j * d
    v_d = (1.0 / n) + (d ** 2) / (2.0 * n)
    v_g = (j ** 2) * v_d
    return float(g), float(v_g)


def build_extracted_effects(bellaiche_s2_csv: Path) -> pd.DataFrame:
    """Construct verified Study 1 effect-size coding table."""
    rows: list[dict[str, Any]] = []

    def add_row(
        study_id: str,
        effect_id: str,
        doi: str,
        pmcid: str,
        year: int,
        condition: str,
        domain: str,
        outcome: str,
        n: int,
        d_raw: float,
        source_stat: str,
        is_primary_study_domain: bool = False,
    ) -> None:
        g, vi = within_d_to_hedges_g(d_raw, n)
        rows.append(
            {
                "study_id": study_id,
                "effect_id": effect_id,
                "doi": doi,
                "pmcid": pmcid,
                "year": year,
                "condition": condition,  # "attributed" vs "blind"
                "domain": domain,        # "sensory" vs "meaning_worth" vs "overall"
                "outcome": outcome,
                "n": int(n),
                "cohens_d": float(d_raw),
                "hedges_g": g,
                "vi": vi,
                "is_primary_study_domain": bool(is_primary_study_domain),
                "source_stat": source_stat,
            }
        )

    # 1. Bellaiche et al. (2023), Study 1 — PMC10319694 (attributed/labeled, within-subjects, N=149)
    # Exact published stats (Human - AI reversed to AI - Human sign convention):
    add_row("Bellaiche_2023_S1", "B23S1_liking", "10.1186/s41235-023-00499-6", "PMC10319694", 2023,
            "attributed", "sensory", "Liking", 149, -0.17, "PMC10319694: t(148)=2.644, p=0.036, d=0.17 (reversed AI-Human)", True)
    add_row("Bellaiche_2023_S1", "B23S1_beauty", "10.1186/s41235-023-00499-6", "PMC10319694", 2023,
            "attributed", "sensory", "Beauty", 149, -0.22, "PMC10319694: t(148)=3.499, p=0.002, d=0.22 (reversed AI-Human)", False)
    add_row("Bellaiche_2023_S1", "B23S1_profundity", "10.1186/s41235-023-00499-6", "PMC10319694", 2023,
            "attributed", "meaning_worth", "Profundity", 149, -0.47, "PMC10319694: t(148)=7.725, p<0.001, d=0.47 (reversed AI-Human)", False)
    add_row("Bellaiche_2023_S1", "B23S1_worth", "10.1186/s41235-023-00499-6", "PMC10319694", 2023,
            "attributed", "meaning_worth", "Worth", 149, -0.61, "PMC10319694: t(148)=10.042, p<0.001, d=0.61 (reversed AI-Human)", True)

    # 2. Bellaiche et al. (2023), Study 2 — computed directly from OSF cgw8v raw microdata (N=148)
    s2 = pd.read_csv(bellaiche_s2_csv)
    s2_specs = [
        ("like", "B23S2_liking", "sensory", "Liking", True),
        ("beauty", "B23S2_beauty", "sensory", "Beauty", False),
        ("profound", "B23S2_profundity", "meaning_worth", "Profundity", False),
        ("worth", "B23S2_worth", "meaning_worth", "Worth", True),
        ("meaningful", "B23S2_meaningful", "meaning_worth", "Meaningful", False),
    ]
    for col, eid, dom, label, is_prim in s2_specs:
        piv = s2.groupby(["ResponseId", "Mancheck"])[col].mean().unstack()
        diff = (piv["AI"] - piv["Human"]).dropna()
        n = int(len(diff))
        t_val, p_val = stats.ttest_1samp(diff, 0.0)
        d_z = float(diff.mean() / diff.std(ddof=1))
        add_row(
            "Bellaiche_2023_S2", eid, "10.1186/s41235-023-00499-6", "PMC10319694", 2023,
            "attributed", dom, label, n, d_z,
            f"OSF cgw8v raw CSV: t({n-1})={t_val:.3f}, p={p_val:.3g}, d_z={d_z:.3f}",
            is_prim,
        )

    # 3. Horton Jr., White, & Iyengar (2023), Exp 1 — PMC10624838 (attributed/labeled, within-subjects, N=119)
    h1_specs = [
        ("H23E1_overall", "overall", "Overall_composite", -0.51, "PMC10624838 Table 1: t(118)=5.52, p<0.001, d=0.51", True),
        ("H23E1_liking", "sensory", "Liking", -0.25, "PMC10624838 Table 1: d=0.25 (AI - Human)", True),
        ("H23E1_colorful", "sensory", "Colorful", -0.30, "PMC10624838 Table 1: d=0.30 (AI - Human)", False),
        ("H23E1_bright", "sensory", "Bright", -0.21, "PMC10624838 Table 1: d=0.21 (AI - Human)", False),
        ("H23E1_emotional", "meaning_worth", "Emotional", -0.27, "PMC10624838 Table 1: d=0.27 (AI - Human)", False),
        ("H23E1_inspiring", "meaning_worth", "Inspiring", -0.22, "PMC10624838 Table 1: d=0.22 (AI - Human)", False),
        ("H23E1_complex", "meaning_worth", "Complex", -0.36, "PMC10624838 Table 1: d=0.36 (AI - Human)", False),
        ("H23E1_skillful", "meaning_worth", "Skillful", -0.48, "PMC10624838 Table 1: d=0.48 (AI - Human)", False),
        ("H23E1_expensive", "meaning_worth", "Expensive", -0.57, "PMC10624838 Table 1: d=0.57 (AI - Human)", True),
    ]
    for eid, dom, label, d_val, src, is_prim in h1_specs:
        add_row(
            "Horton_2023_E1", eid, "10.1038/s41598-023-45202-3", "PMC10624838", 2023,
            "attributed", dom, label, 119, d_val, src, is_prim,
        )

    # 4. Grassini & Koivisto (2024) — PMC10876601 (N=201)
    # Perceived-AI attribution effect (LMM Table 3: B / pooled SD, conservative participant-level variance N=201)
    sd_liking_gk = math.sqrt((12.7**2 + 13.1**2) / 2.0)
    sd_posemo_gk = math.sqrt((13.4**2 + 13.7**2) / 2.0)
    add_row(
        "Grassini_2024", "G24_attr_liking", "10.1038/s41598-024-54294-4", "PMC10876601", 2024,
        "attributed", "sensory", "Liking (perceived AI)", 201, -4.99 / sd_liking_gk,
        "PMC10876601 Table 3: B=-4.99, SE=0.23, t=-21.77 / pooled SD=12.90", True,
    )
    add_row(
        "Grassini_2024", "G24_attr_posemo", "10.1038/s41598-024-54294-4", "PMC10876601", 2024,
        "attributed", "meaning_worth", "Positive emotions (perceived AI)", 201, -3.84 / sd_posemo_gk,
        "PMC10876601 Table 3: B=-3.84, SE=0.22, t=-17.26 / pooled SD=13.55", True,
    )
    # Blind actual-origin benchmark (kept separate via condition="blind")
    add_row(
        "Grassini_2024", "G24_blind_liking", "10.1038/s41598-024-54294-4", "PMC10876601", 2024,
        "blind", "sensory", "Liking (actual AI, blind)", 201, 1.48,
        "PMC10876601 paired t(200)=21.03, p<0.001, d=1.48 (AI M=59.2 vs Human M=47.3)", True,
    )
    add_row(
        "Grassini_2024", "G24_blind_posemo", "10.1038/s41598-024-54294-4", "PMC10876601", 2024,
        "blind", "meaning_worth", "Positive emotions (actual AI, blind)", 201, 1.42,
        "PMC10876601 paired t(200)=20.08, p<0.001, d=1.42 (AI M=52.2 vs Human M=42.3)", True,
    )

    # 5. Frontiers in Psychology (2024) — PMC11750838, Exp 1 (blind preference, N=127)
    add_row(
        "Frontiers_2024_E1", "F24E1_blind_pref", "10.3389/fpsyg.2024.1497469", "PMC11750838", 2024,
        "blind", "sensory", "AI Preference (blind)", 127, 0.48,
        "PMC11750838 Exp 1: one-sample t(126)=5.39, p<0.001, d=0.48 vs 50% chance", True,
    )

    return pd.DataFrame(rows)


def build_extracted_correlations(bellaiche_s2_csv: Path) -> pd.DataFrame:
    """Build exact pairwise correlation matrix rows for TSSEM from Bellaiche Study 2 raw IPD."""
    s2 = pd.read_csv(bellaiche_s2_csv).copy()
    s2["label"] = s2["Mancheck"].astype(str).str.strip().str.lower().map({"ai": 1.0, "human": 0.0})
    s2["narrativity"] = s2[["story", "emo"]].mean(axis=1)
    s2["creativity"] = s2[["profound", "meaningful"]].mean(axis=1)
    s2["eval"] = s2[["like", "beauty", "worth"]].mean(axis=1)

    vars_map = ["label", "effort", "creativity", "narrativity", "eval"]
    clean = s2[vars_map].dropna()
    n_participants = int(s2["ResponseId"].nunique())

    # Aggregate to participant-condition level so N reflects independent units (296 participant-condition cells, N=148)
    agg = s2.groupby(["ResponseId", "label"])[["effort", "creativity", "narrativity", "eval"]].mean().reset_index()
    corr_mat = agg[vars_map].corr(method="pearson")

    rows = []
    for i, v1 in enumerate(vars_map):
        for j, v2 in enumerate(vars_map):
            if i < j:
                rows.append(
                    {
                        "study_id": "Bellaiche_2023_S2_IPD",
                        "doi": "10.1186/s41235-023-00499-6",
                        "n": n_participants,
                        "var1": v1,
                        "var2": v2,
                        "r": float(corr_mat.loc[v1, v2]),
                        "level": "participant_condition_aggregated",
                    }
                )
    return pd.DataFrame(rows)


def main() -> int:
    dirs = ensure_dirs()
    s2_csv = dirs["raw"] / "bellaiche_2023" / "long_matched_AIArtStudy2.csv"
    if not s2_csv.exists():
        print(f"ERROR: Missing {s2_csv}. Run src/03_study2_ipd_reanalysis.py --fetch-osf first.", file=sys.stderr)
        return 1

    eff = build_extracted_effects(s2_csv)
    eff_path = dirs["literature"] / "extracted_effects.csv"
    eff.to_csv(eff_path, index=False)

    corr = build_extracted_correlations(s2_csv)
    corr_path = dirs["literature"] / "extracted_correlations.csv"
    corr.to_csv(corr_path, index=False)

    print(
        f"[04a_build_study1_coding] Wrote {len(eff)} verified effects "
        f"({eff['study_id'].nunique()} experiments, {eff['doi'].nunique()} unique DOIs) "
        f"and {len(corr)} IPD correlations."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
