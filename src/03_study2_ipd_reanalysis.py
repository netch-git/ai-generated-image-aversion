"""Step 03 (Study 2): One-stage IPD re-analysis of Bellaiche et al. (2023) OSF microdata.

Fits mixed-effects models (participants as random intercept; crossed/stimulus variance when
available) with z-standardized outcomes comparing Sensory (Liking, Beauty) vs Meaning/Worth
(Profundity, Worth) and viewer-trait x AI-label interactions.

Usage:
    python3 src/03_study2_ipd_reanalysis.py --mode pilot --input-dir data/raw/bellaiche_2023
    python3 src/03_study2_ipd_reanalysis.py --mode full --fetch-osf
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import statsmodels.formula.api as smf

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils import HTTP_TIMEOUT, ensure_dirs, load_config, set_seed

OSF_NODE_FILES_URL = "https://api.osf.io/v2/nodes/cgw8v/files/osfstorage/"
OUTCOME_DOMAINS = {
    "liking": "sensory",
    "beauty": "sensory",
    "profundity": "meaning_worth",
    "worth": "meaning_worth",
}


def fetch_osf_csvs(out_dir: Path, session: requests.Session | None = None) -> list[Path]:
    """Download public CSV data files from OSF node cgw8v (Bellaiche et al., 2023)."""
    sess = session or requests.Session()
    out_dir.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []
    url: str | None = OSF_NODE_FILES_URL
    while url:
        resp = sess.get(url, timeout=HTTP_TIMEOUT)
        if resp.status_code != 200:
            raise RuntimeError(f"OSF API failed with HTTP {resp.status_code}: {resp.text[:250]}")
        payload = resp.json()
        for item in payload.get("data", []):
            attrs = item.get("attributes", {})
            if attrs.get("kind") != "file":
                continue
            name = attrs.get("name", "")
            if not name.lower().endswith((".csv", ".tsv")):
                continue
            dl_url = item.get("links", {}).get("download")
            if not dl_url:
                continue
            target = out_dir / name
            r = sess.get(dl_url, timeout=HTTP_TIMEOUT * 2)
            if r.status_code == 200:
                target.write_bytes(r.content)
                downloaded.append(target)
        url = payload.get("links", {}).get("next")
    return downloaded


def standardize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize common column names across open experimental datasets."""
    df = df.copy()
    df.columns = [re_col for re_col in (c.strip().lower().replace(" ", "_") for c in df.columns)]
    return df


def fit_ipd_mixed_models(
    df: pd.DataFrame,
    outcome_cols: list[str],
    label_col: str = "ai_label",
    participant_col: str = "participant_id",
    stimulus_col: str | None = "stimulus_id",
    moderator_col: str | None = None,
) -> pd.DataFrame:
    """Fit MixedLM per outcome on z-standardized scores to estimate AI-label effects & interactions."""
    results: list[dict[str, Any]] = []
    has_stim = stimulus_col is not None and stimulus_col in df.columns
    has_mod = moderator_col is not None and moderator_col in df.columns

    for outcome in outcome_cols:
        if outcome not in df.columns:
            continue
        cols = [participant_col, label_col, outcome]
        if has_stim and stimulus_col:
            cols.append(stimulus_col)
        if has_mod and moderator_col:
            cols.append(moderator_col)
        sub = df[cols].dropna().copy()
        if len(sub) < 30 or sub[participant_col].nunique() < 5:
            continue

        sd = float(sub[outcome].std(ddof=0))
        if sd <= 0.0:
            continue
        sub["y_z"] = (sub[outcome] - sub[outcome].mean()) / sd

        if has_mod and moderator_col:
            m_sd = float(sub[moderator_col].std(ddof=0))
            sub["mod_z"] = (sub[moderator_col] - sub[moderator_col].mean()) / m_sd if m_sd > 0 else 0.0
            formula = f"y_z ~ {label_col} * mod_z"
        else:
            formula = f"y_z ~ {label_col}"

        vc_formula = {"stim": f"0 + C({stimulus_col})"} if has_stim and stimulus_col and sub[stimulus_col].nunique() > 1 else None
        model = smf.mixedlm(formula, sub, groups=sub[participant_col], vc_formula=vc_formula).fit(reml=True)

        term = label_col
        if term not in model.params.index:
            continue
        ci = model.conf_int().loc[term]
        row: dict[str, Any] = {
            "outcome": outcome,
            "domain": OUTCOME_DOMAINS.get(outcome, "other"),
            "ai_label_beta_z": float(model.params[term]),
            "se": float(model.bse[term]),
            "ci_low": float(ci.iloc[0]),
            "ci_high": float(ci.iloc[1]),
            "p_value": float(model.pvalues[term]),
            "n_obs": int(len(sub)),
            "n_participants": int(sub[participant_col].nunique()),
        }
        int_term = f"{label_col}:mod_z"
        if int_term in model.params.index:
            row["interaction_beta_z"] = float(model.params[int_term])
            row["interaction_p_value"] = float(model.pvalues[int_term])
        results.append(row)

    return pd.DataFrame(results)


def plot_domain_effects(effects_df: pd.DataFrame, out_path: Path) -> None:
    """Save 300 DPI forest-style comparison of Sensory vs Meaning/Worth AI-label effects (H2)."""
    fig, ax = plt.subplots(figsize=(6.5, 4.0), dpi=300)
    y_pos = np.arange(len(effects_df))
    colors = ["#2B6CB0" if d == "sensory" else "#C53030" for d in effects_df["domain"]]
    betas = effects_df["ai_label_beta_z"].to_numpy()
    err_low = betas - effects_df["ci_low"].to_numpy()
    err_high = effects_df["ci_high"].to_numpy() - betas

    ax.errorbar(betas, y_pos, xerr=[err_low, err_high], fmt="o", color="#1A202C", ecolor="#4A5568", capsize=4)
    ax.scatter(betas, y_pos, color=colors, s=70, zorder=5)
    ax.axvline(0.0, color="#718096", linestyle="--", linewidth=1.0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([o.title() for o in effects_df["outcome"]])
    ax.set_xlabel("Standardized AI-Label Effect (βz, 95% CI)")
    ax.set_title("Study 2 IPD: Sensory vs. Meaning/Worth Devaluation (H2)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Study 2 IPD mixed-effects re-analysis")
    parser.add_argument("--mode", choices=["pilot", "full"], default=None)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--input-dir", type=Path, default=None, help="Directory holding OSF CSV files")
    parser.add_argument("--input-csv", type=Path, default=None, help="Direct path to harmonized IPD CSV")
    parser.add_argument("--fetch-osf", action="store_true", help="Attempt to fetch public CSVs from OSF cgw8v")
    parser.add_argument("--moderator", type=str, default=None, help="Optional viewer-trait moderator column name")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    mode = args.mode or config["project"]["mode"]
    set_seed(int(config["project"]["random_seed"]))
    dirs = ensure_dirs()

    in_dir = args.input_dir or (dirs["raw"] / "bellaiche_2023")
    if args.fetch_osf:
        try:
            files = fetch_osf_csvs(in_dir)
            print(f"[03_study2_ipd_reanalysis] Downloaded {len(files)} CSV files from OSF.")
        except Exception as exc:
            print(f"ERROR: OSF fetch failed ({exc}). Download manually or run in Colab.", file=sys.stderr)
            return 1

    csv_path = args.input_csv
    if csv_path is None:
        candidates = sorted(in_dir.glob("*.csv")) if in_dir.exists() else []
        if not candidates:
            print(
                f"ERROR: No IPD CSV files found in {in_dir}. Pass --fetch-osf or place harmonized CSV in {in_dir}.",
                file=sys.stderr,
            )
            return 1
        csv_path = candidates[0]

    df = standardize_column_names(pd.read_csv(csv_path))
    outcomes = [o for o in OUTCOME_DOMAINS if o in df.columns]
    if not outcomes:
        print(f"ERROR: None of expected outcome columns {list(OUTCOME_DOMAINS)} found in {csv_path}.", file=sys.stderr)
        return 1

    effects = fit_ipd_mixed_models(df, outcomes, moderator_col=args.moderator)
    if effects.empty:
        print("ERROR: Mixed-effects estimation yielded no valid results.", file=sys.stderr)
        return 1

    effects.to_csv(dirs["tables"] / "study2_ipd_effects.csv", index=False)
    plot_domain_effects(effects, dirs["figures"] / "fig_study2_moderation.png")
    print(f"[03_study2_ipd_reanalysis] Completed mode={mode}; saved {len(effects)} outcome effects.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
