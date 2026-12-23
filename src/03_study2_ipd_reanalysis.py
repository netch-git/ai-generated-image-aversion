"""Step 03 (Study 2): One-stage IPD re-analysis of Bellaiche et al. (2023) OSF microdata.

Fetches public CSV files from OSF node cgw8v via Waterbutler (files.osf.io), harmonizes
Study 2 long matched microdata, and estimates:
  1. Per-outcome mixed-effects models (liking, beauty, profundity, worth, meaningful)
  2. Formal H2 domain-asymmetry test (Sensory vs. Meaning/Worth x AI label)
  3. H3 viewer-trait & stimulus-type moderation (openness, empathy, AI attitudes, etc.)
  4. Within-IPD top-down parallel mediation (effort, story, emotion) with participant-cluster bootstrap CIs
  5. IPD pairwise correlation matrix (bridge to Study 1 MASEM)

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

OSF_WATERBUTLER_ROOT = "https://files.osf.io/v1/resources/cgw8v/providers/osfstorage/"

OUTCOME_DOMAINS = {
    "liking": "sensory",
    "beauty": "sensory",
    "profundity": "meaning_worth",
    "worth": "meaning_worth",
    "meaningful": "meaning_worth",
}

DEFAULT_MODERATORS = [
    "openness",
    "empathy",
    "posai",
    "negai",
    "growth",
    "fixed",
    "crtcorrect",
    "is_representational",
]

MEDIATORS = ["effort", "story", "emo"]


def _walk_osf_csvs(folder_url: str, sess: requests.Session, out_dir: Path, downloaded: list[Path], max_depth: int = 3) -> None:
    """Recursively traverse Waterbutler folders under OSF Data/ and download CSV/TSV files."""
    if max_depth < 0:
        return
    url: str | None = folder_url
    while url:
        resp = sess.get(url, timeout=HTTP_TIMEOUT)
        if resp.status_code != 200:
            raise RuntimeError(f"OSF Waterbutler failed with HTTP {resp.status_code} for {url}: {resp.text[:250]}")
        payload = resp.json()
        for item in payload.get("data", []):
            attrs = item.get("attributes", {})
            kind = attrs.get("kind")
            name = attrs.get("name", "")
            links = item.get("links", {})
            if kind == "folder":
                if name.lower() in ("data", "study 1", "study 2"):
                    next_url = links.get("move") or links.get("self")
                    if next_url:
                        _walk_osf_csvs(next_url, sess, out_dir, downloaded, max_depth=max_depth - 1)
            elif kind == "file" and name.lower().endswith((".csv", ".tsv")):
                dl_url = links.get("download")
                if not dl_url:
                    continue
                target = out_dir / name
                r = sess.get(dl_url, timeout=HTTP_TIMEOUT * 2)
                if r.status_code == 200:
                    target.write_bytes(r.content)
                    downloaded.append(target)
        url = payload.get("links", {}).get("next")


def fetch_osf_csvs(out_dir: Path, session: requests.Session | None = None) -> list[Path]:
    """Download public CSV data files from OSF node cgw8v (Bellaiche et al., 2023)."""
    sess = session or requests.Session()
    out_dir.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []
    _walk_osf_csvs(OSF_WATERBUTLER_ROOT, sess, out_dir, downloaded, max_depth=3)
    return downloaded


def standardize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize common column names across open experimental datasets."""
    out = df.copy()
    out.columns = [c.strip().lower().replace(" ", "_") for c in out.columns]
    return out


def harmonize_bellaiche_study2(df: pd.DataFrame) -> pd.DataFrame:
    """Map exact column schema of Bellaiche et al. (2023) long_matched_AIArtStudy2.csv."""
    norm = standardize_column_names(df)
    rename_map = {
        "responseid": "participant_id",
        "imagenum": "stimulus_id",
        "like": "liking",
        "profound": "profundity",
    }
    norm = norm.rename(columns={k: v for k, v in rename_map.items() if k in norm.columns})

    if "mancheck" in norm.columns and "ai_label" not in norm.columns:
        mc = norm["mancheck"].astype(str).str.strip().str.lower()
        norm["ai_label"] = mc.map({"ai": 1.0, "human": 0.0})
    if "painttype" in norm.columns and "is_representational" not in norm.columns:
        pt = norm["painttype"].astype(str).str.strip().str.upper()
        norm["is_representational"] = pt.map({"R": 1.0, "A": 0.0})

    numeric_cols = [
        "ai_label",
        "is_representational",
        "liking",
        "beauty",
        "profundity",
        "worth",
        "meaningful",
        "effort",
        "story",
        "emo",
        "totalmins",
        "crtcorrect",
        "growth",
        "fixed",
        "empathy",
        "openness",
        "posai",
        "negai",
    ]
    for col in numeric_cols:
        if col in norm.columns:
            norm[col] = pd.to_numeric(norm[col], errors="coerce")

    # Composite z-indices
    def _z(series: pd.Series) -> pd.Series:
        sd = float(series.std(ddof=0))
        return (series - float(series.mean())) / sd if sd > 0 else series * 0.0

    sensory_cols = [c for c in ("liking", "beauty") if c in norm.columns]
    meaning_cols = [c for c in ("profundity", "worth", "meaningful") if c in norm.columns]
    if sensory_cols:
        norm["sensory_index"] = pd.concat([_z(norm[c]) for c in sensory_cols], axis=1).mean(axis=1)
        norm["sensory_index"] = _z(norm["sensory_index"])
    if meaning_cols:
        norm["meaning_worth_index"] = pd.concat([_z(norm[c]) for c in meaning_cols], axis=1).mean(axis=1)
        norm["meaning_worth_index"] = _z(norm["meaning_worth_index"])
    return norm


def _fit_mixed_safe(formula: str, data: pd.DataFrame, group_col: str, vc_formula: dict[str, str] | None = None):
    """Fit MixedLM with graceful fallback to participant-clustered OLS if RE covariance is singular."""
    if vc_formula:
        try:
            res = smf.mixedlm(formula, data, groups=data[group_col], vc_formula=vc_formula).fit(reml=True, method="lbfgs")
            if np.all(np.isfinite(res.params)) and np.all(np.isfinite(res.bse)):
                return res
        except Exception:
            pass
    try:
        res = smf.mixedlm(formula, data, groups=data[group_col]).fit(reml=True, method="lbfgs")
        if np.all(np.isfinite(res.fe_params)) and np.all(np.isfinite(res.bse[res.fe_params.index])):
            return res
    except Exception:
        pass
    ols_res = smf.ols(formula, data=data).fit(cov_type="cluster", cov_kwds={"groups": data[group_col]})
    ols_res.fe_params = ols_res.params
    return ols_res


def fit_ipd_mixed_models(
    df: pd.DataFrame,
    outcome_cols: list[str],
    label_col: str = "ai_label",
    participant_col: str = "participant_id",
    stimulus_col: str | None = "stimulus_id",
) -> pd.DataFrame:
    """Fit MixedLM per outcome on z-standardized scores (Sensory vs. Meaning/Worth)."""
    results: list[dict[str, Any]] = []
    has_stim = stimulus_col is not None and stimulus_col in df.columns

    for outcome in outcome_cols:
        if outcome not in df.columns:
            continue
        cols = [participant_col, label_col, outcome]
        if has_stim and stimulus_col:
            cols.append(stimulus_col)
        sub = df[cols].dropna().copy()
        if len(sub) < 30 or sub[participant_col].nunique() < 5:
            continue
        sd = float(sub[outcome].std(ddof=0))
        if sd <= 0.0:
            continue
        sub["y_z"] = (sub[outcome] - sub[outcome].mean()) / sd

        vc_formula = {"stim": f"0 + C({stimulus_col})"} if has_stim and stimulus_col and sub[stimulus_col].nunique() > 1 else None
        model = _fit_mixed_safe(f"y_z ~ {label_col}", sub, participant_col, vc_formula=vc_formula)
        if label_col not in model.params.index:
            continue
        ci = model.conf_int().loc[label_col]
        results.append(
            {
                "outcome": outcome,
                "domain": OUTCOME_DOMAINS.get(outcome, "other"),
                "ai_label_beta_z": float(model.params[label_col]),
                "se": float(model.bse[label_col]),
                "ci_low": float(ci.iloc[0]),
                "ci_high": float(ci.iloc[1]),
                "p_value": float(model.pvalues[label_col]),
                "n_obs": int(len(sub)),
                "n_participants": int(sub[participant_col].nunique()),
                "n_stimuli": int(sub[stimulus_col].nunique()) if has_stim and stimulus_col else 0,
            }
        )
    return pd.DataFrame(results)


def fit_h2_domain_asymmetry(df: pd.DataFrame, label_col: str = "ai_label", participant_col: str = "participant_id") -> pd.DataFrame:
    """Formally test H2: whether AI-label devaluation is larger for Meaning/Worth than Sensory."""
    req = [participant_col, label_col, "sensory_index", "meaning_worth_index"]
    if not all(c in df.columns for c in req):
        return pd.DataFrame()
    base = df[req].dropna().copy()
    if len(base) < 30:
        return pd.DataFrame()

    sensory_rows = base[[participant_col, label_col, "sensory_index"]].rename(columns={"sensory_index": "score_z"})
    sensory_rows["is_meaning_worth"] = 0.0
    meaning_rows = base[[participant_col, label_col, "meaning_worth_index"]].rename(columns={"meaning_worth_index": "score_z"})
    meaning_rows["is_meaning_worth"] = 1.0
    stacked = pd.concat([sensory_rows, meaning_rows], ignore_index=True)

    model = _fit_mixed_safe(f"score_z ~ {label_col} * is_meaning_worth", stacked, participant_col)
    rows = []
    for term in model.fe_params.index:
        ci = model.conf_int().loc[term]
        rows.append(
            {
                "term": term,
                "estimate": float(model.fe_params[term]),
                "se": float(model.bse[term]),
                "ci_low": float(ci.iloc[0]),
                "ci_high": float(ci.iloc[1]),
                "p_value": float(model.pvalues[term]),
                "n_stacked_obs": int(len(stacked)),
                "n_participants": int(base[participant_col].nunique()),
            }
        )
    return pd.DataFrame(rows)


def fit_h3_moderators(
    df: pd.DataFrame,
    moderators: list[str] | None = None,
    label_col: str = "ai_label",
    participant_col: str = "participant_id",
) -> pd.DataFrame:
    """Test H3: viewer-trait and stimulus-type x AI-label interactions on composite indices."""
    mod_list = moderators or DEFAULT_MODERATORS
    targets = [t for t in ("sensory_index", "meaning_worth_index") if t in df.columns]
    rows: list[dict[str, Any]] = []
    for target in targets:
        for mod in mod_list:
            if mod not in df.columns:
                continue
            sub = df[[participant_col, label_col, target, mod]].dropna().copy()
            if len(sub) < 50 or sub[participant_col].nunique() < 10:
                continue
            m_sd = float(sub[mod].std(ddof=0))
            if m_sd <= 0:
                continue
            sub["mod_z"] = (sub[mod] - sub[mod].mean()) / m_sd
            model = _fit_mixed_safe(f"{target} ~ {label_col} * mod_z", sub, participant_col)
            int_term = f"{label_col}:mod_z"
            if int_term not in model.fe_params.index:
                continue
            ci_int = model.conf_int().loc[int_term]
            rows.append(
                {
                    "outcome_index": target,
                    "moderator": mod,
                    "ai_main_beta_z": float(model.fe_params[label_col]),
                    "mod_main_beta_z": float(model.fe_params["mod_z"]),
                    "interaction_beta_z": float(model.fe_params[int_term]),
                    "interaction_se": float(model.bse[int_term]),
                    "interaction_ci_low": float(ci_int.iloc[0]),
                    "interaction_ci_high": float(ci_int.iloc[1]),
                    "interaction_p_value": float(model.pvalues[int_term]),
                    "n_obs": int(len(sub)),
                    "n_participants": int(sub[participant_col].nunique()),
                }
            )
    return pd.DataFrame(rows)


def fit_ipd_parallel_mediation(
    df: pd.DataFrame,
    outcomes: list[str],
    mediators: list[str] | None = None,
    label_col: str = "ai_label",
    participant_col: str = "participant_id",
    n_boot: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """Estimate parallel mediation (ai_label -> mediators -> outcome) with participant-cluster bootstrap CIs."""
    meds = [m for m in (mediators or MEDIATORS) if m in df.columns]
    if not meds:
        return pd.DataFrame()
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []

    for outcome in outcomes:
        if outcome not in df.columns:
            continue
        sub = df[[participant_col, label_col, outcome] + meds].dropna().copy()
        if len(sub) < 50:
            continue

        # Standardize mediators and outcome (keep ai_label binary 0/1)
        for c in meds + [outcome]:
            sd = float(sub[c].std(ddof=0))
            sub[c] = (sub[c] - float(sub[c].mean())) / sd if sd > 0 else 0.0

        def _compute(frame: pd.DataFrame) -> dict[str, float]:
            x = frame[label_col].to_numpy(dtype=float)
            y = frame[outcome].to_numpy(dtype=float)
            M = frame[meds].to_numpy(dtype=float)
            # Total effect c
            x_c = x - x.mean()
            denom_x = float(np.dot(x_c, x_c))
            total_c = float(np.dot(x_c, y - y.mean()) / denom_x) if denom_x > 0 else 0.0
            # a paths
            a_paths = [float(np.dot(x_c, M[:, j] - M[:, j].mean()) / denom_x) if denom_x > 0 else 0.0 for j in range(len(meds))]
            # b paths & c'
            X_full = np.column_stack([np.ones(len(frame)), x, M])
            betas, *_ = np.linalg.lstsq(X_full, y, rcond=None)
            c_prime = float(betas[1])
            b_paths = [float(b) for b in betas[2:]]
            out = {"total_c": total_c, "direct_c_prime": c_prime}
            ind_sum = 0.0
            for j, m_name in enumerate(meds):
                ind = a_paths[j] * b_paths[j]
                out[f"indirect_{m_name}"] = ind
                ind_sum += ind
            out["total_indirect"] = ind_sum
            return out

        point = _compute(sub)
        # Cluster bootstrap by participant_id
        groups = [grp.index.to_numpy() for _, grp in sub.groupby(participant_col)]
        n_g = len(groups)
        boot_store: dict[str, list[float]] = {k: [] for k in point}
        for _ in range(n_boot):
            sampled = rng.integers(0, n_g, size=n_g)
            idx = np.concatenate([groups[g] for g in sampled])
            est_b = _compute(sub.loc[idx])
            for k, val in est_b.items():
                boot_store[k].append(val)

        total_c = point["total_c"]
        for k, val in point.items():
            arr = np.array(boot_store[k], dtype=float)
            pct = (100.0 * val / total_c) if (abs(total_c) > 1e-8 and k != "total_c") else (100.0 if k == "total_c" else 0.0)
            rows.append(
                {
                    "outcome_index": outcome,
                    "pathway": k,
                    "estimate": val,
                    "share_of_total_pct": pct,
                    "ci_low": float(np.percentile(arr, 2.5)),
                    "ci_high": float(np.percentile(arr, 97.5)),
                    "n_obs": int(len(sub)),
                    "n_participants": int(n_g),
                    "n_boot": int(n_boot),
                }
            )
    return pd.DataFrame(rows)


def compute_ipd_correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Compute pairwise Pearson correlation matrix for core top-down variables."""
    cols = [c for c in ["ai_label", "effort", "story", "emo", "liking", "beauty", "profundity", "worth", "meaningful"] if c in df.columns]
    if len(cols) < 2:
        return pd.DataFrame()
    return df[cols].corr(method="pearson")


def plot_domain_effects(effects_df: pd.DataFrame, out_path: Path) -> None:
    """Save 300 DPI forest plot comparing Sensory vs. Meaning/Worth AI-label effects (H2)."""
    fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=300)
    y_pos = np.arange(len(effects_df))
    colors = ["#2B6CB0" if d == "sensory" else "#C53030" for d in effects_df["domain"]]
    betas = effects_df["ai_label_beta_z"].to_numpy()
    err_low = betas - effects_df["ci_low"].to_numpy()
    err_high = effects_df["ci_high"].to_numpy() - betas

    ax.errorbar(betas, y_pos, xerr=[err_low, err_high], fmt="none", ecolor="#4A5568", capsize=4, linewidth=1.3)
    ax.scatter(betas, y_pos, color=colors, s=80, zorder=5, edgecolor="#1A202C", linewidth=0.6)
    ax.axvline(0.0, color="#718096", linestyle="--", linewidth=1.0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{o.title()} ({'Sensory' if d == 'sensory' else 'Meaning/Worth'})" for o, d in zip(effects_df["outcome"], effects_df["domain"])])
    ax.set_xlabel("Standardized AI-Label Effect (βz, 95% CI)")
    ax.set_title("Study 2 IPD: AI-Label Devaluation Across Evaluation Dimensions (H2)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_moderation(mod_df: pd.DataFrame, out_path: Path) -> None:
    """Save 300 DPI interaction coefficient plot for viewer traits & stimulus type (H3)."""
    if mod_df.empty:
        return
    sub = mod_df[mod_df["outcome_index"] == "meaning_worth_index"].copy()
    if sub.empty:
        sub = mod_df.copy()
    sub = sub.sort_values("interaction_beta_z")
    fig, ax = plt.subplots(figsize=(7.0, 4.5), dpi=300)
    y_pos = np.arange(len(sub))
    betas = sub["interaction_beta_z"].to_numpy()
    err_low = betas - sub["interaction_ci_low"].to_numpy()
    err_high = sub["interaction_ci_high"].to_numpy() - betas
    colors = ["#C53030" if p < 0.05 else "#718096" for p in sub["interaction_p_value"]]

    ax.errorbar(betas, y_pos, xerr=[err_low, err_high], fmt="none", ecolor="#4A5568", capsize=4, linewidth=1.2)
    ax.scatter(betas, y_pos, color=colors, s=75, zorder=5, edgecolor="#1A202C", linewidth=0.6)
    ax.axvline(0.0, color="#718096", linestyle="--", linewidth=1.0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([m.replace("_", " ").title() for m in sub["moderator"]])
    ax.set_xlabel("Interaction βz (AI Label × Moderator on Meaning/Worth Index, 95% CI)")
    ax.set_title("Study 2 IPD: Moderation of Attribution-Driven Devaluation (H3)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_mediation(med_df: pd.DataFrame, out_path: Path) -> None:
    """Save 300 DPI parallel mediation decomposition plot (H1 / RQ1)."""
    if med_df.empty:
        return
    sub = med_df[(med_df["outcome_index"] == "meaning_worth_index") & (med_df["pathway"].isin(["indirect_effort", "indirect_story", "indirect_emo", "direct_c_prime"]))].copy()
    if sub.empty:
        return
    label_map = {
        "indirect_effort": "Indirect: Effort",
        "indirect_story": "Indirect: Story",
        "indirect_emo": "Indirect: Emotion",
        "direct_c_prime": "Direct Effect (c')",
    }
    colors = ["#C53030", "#D69E2E", "#3182CE", "#4A5568"]
    fig, ax = plt.subplots(figsize=(6.8, 4.0), dpi=300)
    x_pos = np.arange(len(sub))
    vals = sub["estimate"].to_numpy()
    err_low = np.maximum(0.0, vals - sub["ci_low"].to_numpy())
    err_high = np.maximum(0.0, sub["ci_high"].to_numpy() - vals)
    bars = ax.bar(x_pos, vals, yerr=[err_low, err_high], capsize=5, color=colors[: len(sub)], edgecolor="#1A202C", linewidth=0.7)
    ax.axhline(0.0, color="#718096", linestyle="--", linewidth=1.0)
    for bar, pct in zip(bars, sub["share_of_total_pct"]):
        y_text = bar.get_height() - (abs(err_low.max()) + 0.025) if bar.get_height() < 0 else bar.get_height() + (abs(err_high.max()) + 0.025)
        ax.text(bar.get_x() + bar.get_width() / 2.0, y_text, f"{pct:.1f}%", ha="center", va="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([label_map.get(p, p) for p in sub["pathway"]])
    ax.set_ylabel("Standardized Path Effect (βz, 95% Cluster-Boot CI)")
    ax.set_title("Study 2 IPD: Parallel Mediation of AI-Label Effect on Meaning/Worth")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Study 2 IPD mixed-effects re-analysis (Bellaiche et al., 2023)")
    parser.add_argument("--mode", choices=["pilot", "full"], default=None)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--input-dir", type=Path, default=None, help="Directory holding OSF CSV files")
    parser.add_argument("--input-csv", type=Path, default=None, help="Direct path to harmonized Study 2 IPD CSV")
    parser.add_argument("--fetch-osf", action="store_true", help="Fetch public CSVs from OSF cgw8v via Waterbutler")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    mode = args.mode or config["project"]["mode"]
    seed = int(config["project"]["random_seed"])
    set_seed(seed)
    dirs = ensure_dirs()

    in_dir = args.input_dir or (dirs["raw"] / "bellaiche_2023")
    if args.fetch_osf:
        files = fetch_osf_csvs(in_dir)
        print(f"[03_study2_ipd_reanalysis] Downloaded {len(files)} CSV files from OSF Waterbutler.")

    csv_path = args.input_csv
    if csv_path is None:
        preferred = in_dir / "long_matched_AIArtStudy2.csv"
        if preferred.exists():
            csv_path = preferred
        else:
            candidates = sorted(in_dir.glob("*.csv")) if in_dir.exists() else []
            if not candidates:
                print(f"ERROR: No IPD CSV files found in {in_dir}. Pass --fetch-osf.", file=sys.stderr)
                return 1
            csv_path = candidates[0]

    raw_df = pd.read_csv(csv_path)
    df = harmonize_bellaiche_study2(raw_df)
    outcomes = [o for o in OUTCOME_DOMAINS if o in df.columns]
    if not outcomes:
        print(f"ERROR: None of expected outcome columns {list(OUTCOME_DOMAINS)} found in {csv_path}.", file=sys.stderr)
        return 1

    # 1. Per-outcome MixedLM
    effects = fit_ipd_mixed_models(df, outcomes)
    effects.to_csv(dirs["tables"] / "study2_ipd_effects.csv", index=False)
    plot_domain_effects(effects, dirs["figures"] / "fig_study2_domain_asymmetry.png")

    # 2. H2 formal domain asymmetry test
    h2_df = fit_h2_domain_asymmetry(df)
    if not h2_df.empty:
        h2_df.to_csv(dirs["tables"] / "study2_h2_asymmetry_test.csv", index=False)

    # 3. H3 moderation analyses
    h3_df = fit_h3_moderators(df)
    if not h3_df.empty:
        h3_df.to_csv(dirs["tables"] / "study2_h3_moderators.csv", index=False)
        plot_moderation(h3_df, dirs["figures"] / "fig_study2_moderation.png")

    # 4. Within-IPD parallel mediation & correlation matrix
    n_boot = 200 if mode == "pilot" else 1000
    comp_outcomes = [c for c in ("sensory_index", "meaning_worth_index") if c in df.columns]
    med_df = fit_ipd_parallel_mediation(df, comp_outcomes, n_boot=n_boot, seed=seed)
    if not med_df.empty:
        med_df.to_csv(dirs["tables"] / "study2_ipd_mediation.csv", index=False)
        plot_mediation(med_df, dirs["figures"] / "fig_study2_ipd_mediation.png")

    corr_df = compute_ipd_correlation_matrix(df)
    if not corr_df.empty:
        corr_df.to_csv(dirs["tables"] / "study2_ipd_correlations.csv", index=True)

    print(
        f"[03_study2_ipd_reanalysis] Completed mode={mode} on {csv_path.name} "
        f"(outcomes={len(effects)}, moderators={len(h3_df)}, mediation_rows={len(med_df)})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
