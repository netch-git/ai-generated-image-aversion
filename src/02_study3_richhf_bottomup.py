"""Step 02 (Study 3): Bottom-up perceptual artifact decomposition on RichHF-18K / ImageRewardDB.

Quantifies relative importance of aesthetics_score, artifact_score, and misalignment_score
on overall_score using HC3-robust OLS, exact Shapley/LMG R^2 variance decomposition with
bootstrap CIs, nonlinear B-spline modeling (H4), and prompt-category stratification.

Usage:
    python3 src/02_study3_richhf_bottomup.py --mode pilot --input-parquet data/processed/richhf_scores.parquet
    python3 src/02_study3_richhf_bottomup.py --mode full --input-parquet data/processed/richhf_scores.parquet
    python3 src/02_study3_richhf_bottomup.py --parse-tfrecord-dir data/raw/richhf-18k --out-parquet data/processed/richhf_scores.parquet
"""

from __future__ import annotations

import argparse
import io
import itertools
import re
import sys
from math import factorial
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests
import statsmodels.api as sm
from statsmodels.gam.api import BSplines

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils import HTTP_TIMEOUT, ensure_dirs, load_config, set_seed

FEATURE_COLS = ["aesthetics_score", "artifact_score", "misalignment_score"]
TARGET_COL = "overall_score"
HF_RICHHF_PARQUET_API = "https://huggingface.co/api/datasets/Exploration/richhf_18k_with_images/parquet"
HF_PROJECTED_COLS = ["filename", "aesthetics_score", "artifact_score", "misalignment_score", "overall_score", "caption"]


def parse_richhf_tfrecords(tfrecord_dir: Path, out_parquet: Path, max_records: int | None = None) -> pd.DataFrame:
    """Parse official RichHF-18K TFRecord files (requires tensorflow installed in Colab/local)."""
    try:
        import tensorflow as tf  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "tensorflow is required to parse TFRecord files. Run TFRecord extraction in Colab or install tensorflow."
        ) from exc

    rows: list[dict[str, Any]] = []
    files = sorted(tfrecord_dir.glob("*.tfrecord"))
    if not files:
        raise FileNotFoundError(f"No .tfrecord files found in {tfrecord_dir}")

    for fp in files:
        split = fp.stem
        ds = tf.data.TFRecordDataset(str(fp))
        for raw_record in ds:
            ex = tf.train.Example()
            ex.ParseFromString(raw_record.numpy())
            fm = ex.features.feature

            def _flt(key: str) -> float:
                vals = fm[key].float_list.value
                return float(vals[0]) if vals else float("nan")

            def _txt(key: str) -> str:
                vals = fm[key].bytes_list.value
                return vals[0].decode("utf-8", errors="replace") if vals else ""

            token_label_str = _txt("prompt_misalignment_label")
            token_labels = [int(x) for x in token_label_str.split() if x in ("0", "1")]
            misaligned_ratio = (
                1.0 - (sum(token_labels) / len(token_labels)) if token_labels else float("nan")
            )

            artifact_mean = float("nan")
            artifact_max = float("nan")
            if fm["artifact_map"].bytes_list.value:
                amap = tf.image.decode_image(fm["artifact_map"].bytes_list.value[0], channels=1).numpy()
                artifact_mean = float(np.mean(amap)) / 255.0
                artifact_max = float(np.max(amap)) / 255.0

            rows.append(
                {
                    "split": split,
                    "filename": _txt("filename"),
                    "aesthetics_score": _flt("aesthetics_score"),
                    "artifact_score": _flt("artifact_score"),
                    "misalignment_score": _flt("misalignment_score"),
                    "overall_score": _flt("overall_score"),
                    "artifact_map_mean": artifact_mean,
                    "artifact_map_max": artifact_max,
                    "prompt_misaligned_token_ratio": misaligned_ratio,
                }
            )
            if max_records is not None and len(rows) >= max_records:
                break
        if max_records is not None and len(rows) >= max_records:
            break

    df = pd.DataFrame(rows)
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_parquet, index=False)
    return df


class _HTTPSeekableFile(io.RawIOBase):
    """Minimal seekable HTTP range-request reader for Parquet column projection."""

    def __init__(self, url: str, session: requests.Session | None = None) -> None:
        self.url = url
        self.sess = session or requests.Session()
        h = self.sess.head(url, allow_redirects=True, timeout=HTTP_TIMEOUT)
        h.raise_for_status()
        self.size = int(h.headers["Content-Length"])
        self.pos = 0
        self.bytes_read = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            self.pos = offset
        elif whence == 1:
            self.pos += offset
        elif whence == 2:
            self.pos = self.size + offset
        return self.pos

    def read(self, n: int = -1) -> bytes:
        end = self.size - 1 if (n == -1 or self.pos + n > self.size) else self.pos + n - 1
        if self.pos > end:
            return b""
        r = self.sess.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=HTTP_TIMEOUT * 2)
        r.raise_for_status()
        data = r.content
        self.pos += len(data)
        self.bytes_read += len(data)
        return data


def fetch_richhf_with_prompts_hf(out_parquet: Path) -> pd.DataFrame:
    """Fetch only score + prompt columns from Exploration/richhf_18k_with_images via range requests."""
    sess = requests.Session()
    meta_resp = sess.get(HF_RICHHF_PARQUET_API, timeout=HTTP_TIMEOUT)
    meta_resp.raise_for_status()
    splits = meta_resp.json().get("default", {})

    frames: list[pd.DataFrame] = []
    total_mb = 0.0
    for split_name, urls in splits.items():
        for url in urls:
            hf = _HTTPSeekableFile(url, session=sess)
            pf = pq.ParquetFile(hf)
            part = pf.read(columns=HF_PROJECTED_COLS).to_pandas()
            part["split"] = split_name
            frames.append(part)
            total_mb += hf.bytes_read / 1e6

    df = pd.concat(frames, ignore_index=True).rename(columns={"caption": "prompt"})
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_parquet, index=False)
    print(f"[02_study3_richhf_bottomup] Projected {len(df)} rows across {len(frames)} shards ({total_mb:.2f} MB transferred).")
    return df


def classify_prompt_category(prompt: str, category_patterns: dict[str, list[str]]) -> str:
    """Assign a mutually exclusive context category based on YAML keyword patterns."""
    if not isinstance(prompt, str) or not prompt.strip():
        return "unspecified"
    text = prompt.lower()
    for cat, keywords in category_patterns.items():
        for kw in keywords:
            if re.search(r"\b" + re.escape(kw.lower()) + r"\b", text):
                return cat
    return "other"


def _ols_r2(X: np.ndarray, y: np.ndarray) -> float:
    """Fast closed-form R^2 for centered OLS (no constant needed if centered)."""
    if X.shape[1] == 0:
        return 0.0
    yc = y - np.mean(y)
    ss_tot = float(np.dot(yc, yc))
    if ss_tot <= 0.0:
        return 0.0
    Xc = X - np.mean(X, axis=0, keepdims=True)
    beta, *_ = np.linalg.lstsq(Xc, yc, rcond=None)
    resid = yc - Xc @ beta
    ss_res = float(np.dot(resid, resid))
    return max(0.0, min(1.0, 1.0 - ss_res / ss_tot))


def compute_shapley_lmg(X: np.ndarray, y: np.ndarray, feature_names: list[str]) -> dict[str, float]:
    """Compute exact Shapley (LMG) R^2 variance decomposition across all 2^p feature subsets."""
    p = len(feature_names)
    if X.shape[1] != p:
        raise ValueError("X column count must match length of feature_names")

    r2_cache: dict[tuple[int, ...], float] = {(): 0.0}
    for k in range(1, p + 1):
        for subset in itertools.combinations(range(p), k):
            r2_cache[subset] = _ols_r2(X[:, list(subset)], y)

    p_fact = factorial(p)
    contributions: dict[str, float] = {}
    all_idx = list(range(p))
    for i, name in enumerate(feature_names):
        others = [j for j in all_idx if j != i]
        phi = 0.0
        for s_size in range(p):
            weight = factorial(s_size) * factorial(p - s_size - 1) / p_fact
            for subset in itertools.combinations(others, s_size):
                with_i = tuple(sorted(subset + (i,)))
                phi += weight * (r2_cache[with_i] - r2_cache[subset])
        contributions[name] = float(phi)
    return contributions


def bootstrap_shapley_lmg(
    df: pd.DataFrame,
    feature_names: list[str],
    target_col: str,
    n_boot: int,
    seed: int = 42,
) -> pd.DataFrame:
    """Compute exact Shapley/LMG point estimates and percentile bootstrap 95% CIs."""
    rng = np.random.default_rng(seed)
    X = df[feature_names].to_numpy(dtype=float)
    y = df[target_col].to_numpy(dtype=float)
    n = len(df)

    point = compute_shapley_lmg(X, y, feature_names)
    total_r2 = sum(point.values())

    boot_vals: dict[str, list[float]] = {f: [] for f in feature_names}
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        res = compute_shapley_lmg(X[idx], y[idx], feature_names)
        for f in feature_names:
            boot_vals[f].append(res[f])

    rows = []
    for f in feature_names:
        arr = np.array(boot_vals[f], dtype=float)
        rows.append(
            {
                "predictor": f,
                "shapley_r2": point[f],
                "share_pct": (100.0 * point[f] / total_r2) if total_r2 > 0 else 0.0,
                "ci_low": float(np.percentile(arr, 2.5)),
                "ci_high": float(np.percentile(arr, 97.5)),
                "total_r2": total_r2,
                "n": n,
                "n_boot": n_boot,
            }
        )
    return pd.DataFrame(rows)


def fit_hc3_ols(df: pd.DataFrame, feature_names: list[str], target_col: str) -> tuple[pd.DataFrame, Any]:
    """Fit HC3-robust OLS on both raw and z-standardized scales."""
    X_raw = sm.add_constant(df[feature_names].astype(float))
    y_raw = df[target_col].astype(float)
    model_raw = sm.OLS(y_raw, X_raw).fit(cov_type="HC3")

    df_z = df[feature_names + [target_col]].apply(lambda s: (s - s.mean()) / s.std(ddof=0))
    X_z = sm.add_constant(df_z[feature_names].astype(float))
    y_z = df_z[target_col].astype(float)
    model_z = sm.OLS(y_z, X_z).fit(cov_type="HC3")

    rows = []
    for term in ["const"] + feature_names:
        rows.append(
            {
                "term": term,
                "b_raw": float(model_raw.params[term]),
                "se_hc3_raw": float(model_raw.bse[term]),
                "p_value": float(model_raw.pvalues[term]),
                "beta_std": float(model_z.params[term]),
                "se_hc3_std": float(model_z.bse[term]),
                "ci_low_std": float(model_z.conf_int().loc[term, 0]),
                "ci_high_std": float(model_z.conf_int().loc[term, 1]),
                "r2": float(model_raw.rsquared),
                "adj_r2": float(model_raw.rsquared_adj),
                "n": int(model_raw.nobs),
            }
        )
    return pd.DataFrame(rows), model_raw


def fit_spline_curve(
    df: pd.DataFrame,
    focal_col: str,
    control_cols: list[str],
    target_col: str,
    n_knots: int = 5,
) -> tuple[pd.DataFrame, float, float]:
    """Fit a B-spline nonlinear model to quantify nonlinear artifact/misalignment penalty (H4)."""
    clean = df[[focal_col] + control_cols + [target_col]].dropna().copy()
    bs = BSplines(clean[[focal_col]].to_numpy(dtype=float), df=[n_knots + 2], degree=[3])
    B = pd.DataFrame(bs.basis, index=clean.index, columns=[f"bs_{i}" for i in range(bs.basis.shape[1])])
    X_full = sm.add_constant(pd.concat([B, clean[control_cols]], axis=1))
    y = clean[target_col].astype(float)
    spline_model = sm.OLS(y, X_full).fit(cov_type="HC3")

    X_lin = sm.add_constant(clean[[focal_col] + control_cols].astype(float))
    lin_model = sm.OLS(y, X_lin).fit(cov_type="HC3")

    grid_vals = np.linspace(clean[focal_col].quantile(0.01), clean[focal_col].quantile(0.99), 80)
    grid_bs = bs.transform(grid_vals.reshape(-1, 1))
    grid_df = pd.DataFrame(grid_bs, columns=[f"bs_{i}" for i in range(grid_bs.shape[1])])
    grid_df["const"] = 1.0
    for c in control_cols:
        grid_df[c] = float(clean[c].mean())
    grid_df = grid_df[X_full.columns]

    pred = spline_model.get_prediction(grid_df).summary_frame(alpha=0.05)
    curve = pd.DataFrame(
        {
            focal_col: grid_vals,
            "pred_overall": pred["mean"].to_numpy(),
            "ci_low": pred["mean_ci_lower"].to_numpy(),
            "ci_high": pred["mean_ci_upper"].to_numpy(),
        }
    )
    delta_r2 = float(spline_model.rsquared - lin_model.rsquared)
    return curve, float(spline_model.rsquared), delta_r2


def plot_shapley_bar(shapley_df: pd.DataFrame, out_path: Path) -> None:
    """Save 300 DPI Shapley/LMG relative importance bar chart."""
    fig, ax = plt.subplots(figsize=(6.5, 4.0), dpi=300)
    labels = [p.replace("_score", "").replace("_", " ").title() for p in shapley_df["predictor"]]
    vals = shapley_df["shapley_r2"].to_numpy()
    err_low = np.maximum(0.0, vals - shapley_df["ci_low"].to_numpy())
    err_high = np.maximum(0.0, shapley_df["ci_high"].to_numpy() - vals)

    colors = ["#2B6CB0", "#C53030", "#D69E2E"][: len(labels)]
    bars = ax.bar(labels, vals, yerr=[err_low, err_high], capsize=5, color=colors, edgecolor="#1A202C", linewidth=0.7)
    for bar, pct in zip(bars, shapley_df["share_pct"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(err_high.max(), 0.01) * 0.15,
            f"{pct:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax.set_ylabel("Shapley / LMG Contribution to R²")
    ax.set_title(f"Bottom-Up Variance Decomposition (Total R² = {shapley_df['total_r2'].iloc[0]:.3f})")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_nonlinear_curves(curves: dict[str, pd.DataFrame], out_path: Path) -> None:
    """Save 300 DPI partial-effect spline curves for H4 nonlinear penalty inspection."""
    fig, axes = plt.subplots(1, len(curves), figsize=(4.5 * len(curves), 3.8), dpi=300, sharey=True)
    if len(curves) == 1:
        axes = [axes]
    palette = {"artifact_score": "#C53030", "misalignment_score": "#D69E2E"}
    for ax, (col, cdf) in zip(axes, curves.items()):
        c = palette.get(col, "#2B6CB0")
        ax.plot(cdf[col], cdf["pred_overall"], color=c, linewidth=2.0)
        ax.fill_between(cdf[col], cdf["ci_low"], cdf["ci_high"], color=c, alpha=0.2)
        ax.set_xlabel(f"{col.replace('_', ' ').title()} (higher = better)")
        ax.set_title(f"Nonlinear Effect: {col.replace('_score', '').title()}")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(linestyle="--", alpha=0.4)
    axes[0].set_ylabel("Predicted Overall Score (controls at mean)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_stratified_shapley(strat_df: pd.DataFrame, out_path: Path) -> None:
    """Save 300 DPI stacked bar chart comparing Shapley/LMG R^2 shares across prompt categories."""
    if strat_df.empty:
        return
    sub = strat_df.sort_values("n", ascending=False).copy()
    labels = [f"{c.replace('_', ' ').title()}\n(n={int(n)})" for c, n in zip(sub["prompt_category"], sub["n"])]
    aes = sub["share_pct_aesthetics_score"].to_numpy()
    art = sub["share_pct_artifact_score"].to_numpy()
    mis = sub["share_pct_misalignment_score"].to_numpy()

    x = np.arange(len(sub))
    fig, ax = plt.subplots(figsize=(max(6.8, 1.45 * len(sub)), 4.2), dpi=300)
    ax.bar(x, mis, color="#D69E2E", edgecolor="#1A202C", linewidth=0.6, label="Misalignment")
    ax.bar(x, art, bottom=mis, color="#C53030", edgecolor="#1A202C", linewidth=0.6, label="Artifact")
    ax.bar(x, aes, bottom=mis + art, color="#2B6CB0", edgecolor="#1A202C", linewidth=0.6, label="Aesthetics")

    for i in range(len(sub)):
        ax.text(i, mis[i] / 2.0, f"{mis[i]:.1f}%", ha="center", va="center", fontsize=8, fontweight="bold", color="#1A202C")
        ax.text(i, mis[i] + art[i] / 2.0, f"{art[i]:.1f}%", ha="center", va="center", fontsize=8, fontweight="bold", color="white")
        ax.text(i, mis[i] + art[i] + aes[i] / 2.0, f"{aes[i]:.1f}%", ha="center", va="center", fontsize=8, fontweight="bold", color="white")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Share of Explained Variance (% of Total R²)")
    ax.set_ylim(0, 108)
    ax.set_title("Study 3: Bottom-Up Relative Importance by Prompt Category")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_analysis(df: pd.DataFrame, config: dict[str, Any], mode: str, tables_dir: Path, figures_dir: Path) -> None:
    """Run full Study 3 analysis and write audited CSV tables and 300 DPI figures."""
    req_cols = FEATURE_COLS + [TARGET_COL]
    missing = [c for c in req_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Input dataset is missing required columns: {missing}")

    clean = df.dropna(subset=req_cols).copy()
    limits = config["execution_limits"][mode]
    sample_n = limits.get("study3_sample_n")
    seed = int(config["project"]["random_seed"])
    n_boot = int(limits.get("bootstrap_n", 200))

    if sample_n is not None and len(clean) > int(sample_n):
        clean = clean.sample(n=int(sample_n), random_state=seed).reset_index(drop=True)

    ols_df, _ = fit_hc3_ols(clean, FEATURE_COLS, TARGET_COL)
    ols_df.to_csv(tables_dir / "study3_regression.csv", index=False)

    shapley_df = bootstrap_shapley_lmg(clean, FEATURE_COLS, TARGET_COL, n_boot=n_boot, seed=seed)
    shapley_df.to_csv(tables_dir / "study3_shapley_lmg.csv", index=False)
    plot_shapley_bar(shapley_df, figures_dir / "fig_study3_shapley.png")

    curves: dict[str, pd.DataFrame] = {}
    nl_rows: list[dict[str, Any]] = []
    for focal in ["artifact_score", "misalignment_score"]:
        controls = [c for c in FEATURE_COLS if c != focal]
        curve, sp_r2, delta_r2 = fit_spline_curve(clean, focal, controls, TARGET_COL)
        curves[focal] = curve
        nl_rows.append({"focal_predictor": focal, "spline_r2": sp_r2, "delta_r2_vs_linear": delta_r2, "n": len(clean)})
    pd.DataFrame(nl_rows).to_csv(tables_dir / "study3_nonlinear_summary.csv", index=False)
    plot_nonlinear_curves(curves, figures_dir / "fig_study3_nonlinear_penalty.png")

    if "prompt" in clean.columns:
        cats = config.get("prompt_categories", {})
        clean["prompt_category"] = clean["prompt"].apply(lambda p: classify_prompt_category(p, cats))
    elif "prompt_category" not in clean.columns:
        clean["prompt_category"] = "unspecified"

    strat_rows: list[dict[str, Any]] = []
    for cat, sub in clean.groupby("prompt_category"):
        if len(sub) < 30:
            continue
        sh = compute_shapley_lmg(sub[FEATURE_COLS].to_numpy(dtype=float), sub[TARGET_COL].to_numpy(dtype=float), FEATURE_COLS)
        tot = sum(sh.values())
        row: dict[str, Any] = {"prompt_category": cat, "n": len(sub), "total_r2": tot}
        for f in FEATURE_COLS:
            row[f"shapley_{f}"] = sh[f]
            row[f"share_pct_{f}"] = (100.0 * sh[f] / tot) if tot > 0 else 0.0
        strat_rows.append(row)
    strat_df = pd.DataFrame(strat_rows)
    strat_df.to_csv(tables_dir / "study3_stratified.csv", index=False)
    if not strat_df.empty and set(strat_df["prompt_category"]) != {"unspecified"}:
        plot_stratified_shapley(strat_df, figures_dir / "fig_study3_stratified.png")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Study 3 bottom-up RichHF-18K / ImageRewardDB analysis")
    parser.add_argument("--mode", choices=["pilot", "full"], default=None)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--input-parquet", type=Path, default=None, help="Pre-extracted RichHF-18K parquet")
    parser.add_argument("--parse-tfrecord-dir", type=Path, default=None, help="Optional dir with RichHF-18K .tfrecord files")
    parser.add_argument("--fetch-hf-prompts", action="store_true", help="Fetch RichHF-18K scores + prompts via HF Parquet column projection")
    parser.add_argument("--out-parquet", type=Path, default=None, help="Output parquet path when parsing/fetching")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    mode = args.mode or config["project"]["mode"]
    set_seed(int(config["project"]["random_seed"]))
    dirs = ensure_dirs()

    if args.fetch_hf_prompts:
        out_pq = args.out_parquet or (dirs["processed"] / "richhf_with_prompts.parquet")
        fetch_richhf_with_prompts_hf(out_pq)
        if args.input_parquet is None:
            args.input_parquet = out_pq
    elif args.parse_tfrecord_dir:
        out_pq = args.out_parquet or (dirs["processed"] / "richhf_scores.parquet")
        max_rec = config["execution_limits"][mode].get("study3_sample_n")
        df = parse_richhf_tfrecords(args.parse_tfrecord_dir, out_pq, max_records=max_rec)
        print(f"[02_study3_richhf_bottomup] Parsed {len(df)} records to {out_pq}")
        if args.input_parquet is None:
            args.input_parquet = out_pq

    pq_path = args.input_parquet or (dirs["processed"] / "richhf_scores.parquet")
    if not pq_path.exists():
        print(
            f"ERROR: Input parquet not found: {pq_path}. Pass --fetch-hf-prompts or run TFRecord extraction in Colab.",
            file=sys.stderr,
        )
        return 1

    df = pd.read_parquet(pq_path)
    run_analysis(df, config=config, mode=mode, tables_dir=dirs["tables"], figures_dir=dirs["figures"])
    print(f"[02_study3_richhf_bottomup] Completed mode={mode} on {pq_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
