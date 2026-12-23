"""Step 04 (Study 1): Random-effects meta-analysis, Blind-vs-Attributed comparison,
domain moderation (Q_between), Egger bias test, LOO sensitivity, and Python TSSEM.

For exact 3-level REML + CR2 cluster-robust variance estimation + OpenMx-based TSSEM,
run the companion R script src/04_study1_meta_masem.R in Colab or a local R environment.

Usage:
    python3 src/04_study1_meta_masem.py --mode full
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
from scipy import optimize, stats

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils import ensure_dirs, load_config, set_seed


def reml_meta_analysis(yi: np.ndarray, vi: np.ndarray) -> dict[str, float]:
    """Fit random-effects meta-analysis via REML (pooled estimate, tau^2, Q, I^2, 95% CI, PI)."""
    yi = np.asarray(yi, dtype=float)
    vi = np.asarray(vi, dtype=float)
    k = len(yi)
    if k < 2:
        raise ValueError("At least 2 studies are required for REML meta-analysis.")
    if np.any(vi <= 0):
        raise ValueError("Sampling variances vi must be strictly positive.")

    w_fe = 1.0 / vi
    mu_fe = float(np.sum(w_fe * yi) / np.sum(w_fe))
    q_stat = float(np.sum(w_fe * (yi - mu_fe) ** 2))
    df_q = k - 1
    q_pval = float(stats.chi2.sf(q_stat, df_q))
    i2 = max(0.0, 100.0 * (q_stat - df_q) / q_stat) if q_stat > df_q else 0.0

    def neg_reml_loglik(tau2: float) -> float:
        w = 1.0 / (vi + tau2)
        sum_w = np.sum(w)
        mu = np.sum(w * yi) / sum_w
        return 0.5 * (
            np.sum(np.log(vi + tau2))
            + np.log(sum_w)
            + np.sum(w * (yi - mu) ** 2)
        )

    upper = max(10.0, float(np.var(yi) * 10.0))
    opt = optimize.minimize_scalar(neg_reml_loglik, bounds=(0.0, upper), method="bounded")
    tau2 = float(max(0.0, opt.x))

    w_re = 1.0 / (vi + tau2)
    sum_w = float(np.sum(w_re))
    est = float(np.sum(w_re * yi) / sum_w)
    se = float(np.sqrt(1.0 / sum_w))
    z_val = est / se
    p_val = float(2.0 * stats.norm.sf(abs(z_val)))
    ci_low = est - 1.959964 * se
    ci_high = est + 1.959964 * se

    if k >= 3:
        t_crit = float(stats.t.ppf(0.975, df=k - 2))
        pi_half = t_crit * float(np.sqrt(tau2 + se**2))
        pi_low, pi_high = est - pi_half, est + pi_half
    else:
        pi_low, pi_high = float("nan"), float("nan")

    return {
        "k": float(k),
        "estimate": est,
        "se": se,
        "z": z_val,
        "p_value": p_val,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "tau2": tau2,
        "Q": q_stat,
        "Q_df": float(df_q),
        "Q_pval": q_pval,
        "I2_pct": i2,
        "pi_low": pi_low,
        "pi_high": pi_high,
    }


def egger_regression_test(yi: np.ndarray, vi: np.ndarray) -> dict[str, float]:
    """Egger's regression test for small-study effects / funnel plot asymmetry."""
    yi = np.asarray(yi, dtype=float)
    vi = np.asarray(vi, dtype=float)
    se = np.sqrt(vi)
    if len(yi) < 3:
        raise ValueError("At least 3 studies are required for Egger's regression test.")
    precision = 1.0 / se
    snd = yi / se
    slope, intercept, _, _, _ = stats.linregress(precision, snd)
    n = len(precision)
    resid = snd - (intercept + slope * precision)
    s2 = float(np.sum(resid**2) / (n - 2))
    denom = float(np.sum((precision - np.mean(precision)) ** 2))
    se_int = float(np.sqrt(s2 * (1.0 / n + (np.mean(precision) ** 2) / denom)))
    t_val = intercept / se_int if se_int > 0 else float("nan")
    p_val = float(2.0 * stats.t.sf(abs(t_val), df=n - 2)) if np.isfinite(t_val) else float("nan")
    return {"intercept": float(intercept), "se": se_int, "t": float(t_val), "p_value": p_val, "slope": float(slope)}


def leave_one_out(yi: np.ndarray, vi: np.ndarray, labels: list[str] | None = None) -> pd.DataFrame:
    """Leave-one-out sensitivity analysis using REML random-effects pooling."""
    yi = np.asarray(yi, dtype=float)
    vi = np.asarray(vi, dtype=float)
    k = len(yi)
    if k < 3:
        raise ValueError("At least 3 studies are required for leave-one-out analysis.")
    study_labels = labels or [f"study_{i+1}" for i in range(k)]
    rows = []
    for i in range(k):
        mask = np.ones(k, dtype=bool)
        mask[i] = False
        res = reml_meta_analysis(yi[mask], vi[mask])
        rows.append(
            {
                "omitted_study": study_labels[i],
                "estimate": res["estimate"],
                "ci_low": res["ci_low"],
                "ci_high": res["ci_high"],
                "I2_pct": res["I2_pct"],
                "tau2": res["tau2"],
            }
        )
    return pd.DataFrame(rows)


def compute_q_between(res_a: dict[str, float], res_b: dict[str, float]) -> tuple[float, float]:
    """Wald-type Q_between test comparing two independent subgroup REML estimates."""
    diff = res_a["estimate"] - res_b["estimate"]
    var_sum = res_a["se"] ** 2 + res_b["se"] ** 2
    q_b = float((diff**2) / var_sum) if var_sum > 0 else float("nan")
    p_b = float(stats.chi2.sf(q_b, df=1)) if np.isfinite(q_b) else float("nan")
    return q_b, p_b


def tssem_parallel_mediation_python(
    corr_df: pd.DataFrame,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sample-size-weighted Stage-1 pooled correlation matrix & Stage-2 parallel mediation check."""
    required = {"var1", "var2", "r", "n"}
    if not required.issubset(corr_df.columns):
        raise ValueError(f"corr_df must contain columns: {sorted(required)}")

    pooled_rows: list[dict[str, Any]] = []
    pair_map: dict[tuple[str, str], tuple[float, float]] = {}
    variables: set[str] = set()

    work = corr_df.copy()
    work["pair"] = work.apply(lambda row: tuple(sorted((str(row["var1"]), str(row["var2"])))), axis=1)
    for (v1, v2), grp in work.groupby("pair"):
        variables.update([v1, v2])
        r_clip = np.clip(grp["r"].to_numpy(dtype=float), -0.9999, 0.9999)
        n_arr = grp["n"].to_numpy(dtype=float)
        fz = np.arctanh(r_clip)
        w = np.maximum(1.0, n_arr - 3.0)
        fz_bar = float(np.sum(w * fz) / np.sum(w))
        r_pool = float(np.tanh(fz_bar))
        n_tot = float(np.sum(n_arr))
        pair_map[(v1, v2)] = (r_pool, n_tot)
        pair_map[(v2, v1)] = (r_pool, n_tot)
        pooled_rows.append({"var1": v1, "var2": v2, "k": int(len(grp)), "total_N": n_tot, "r_pooled": r_pool})

    pooled_df = pd.DataFrame(pooled_rows)
    var_list = sorted(variables)
    required_vars = ["label", "effort", "creativity", "narrativity", "eval"]
    if not all(v in var_list for v in required_vars):
        return pooled_df, pd.DataFrame()

    R = np.eye(len(required_vars))
    n_pairs: list[float] = []
    for i, vi in enumerate(required_vars):
        for j, vj in enumerate(required_vars):
            if i == j:
                continue
            r_val, n_tot = pair_map.get((vi, vj), (0.0, 0.0))
            R[i, j] = r_val
            if i < j and n_tot > 0:
                n_pairs.append(n_tot)
    harm_n = float(len(n_pairs) / np.sum(1.0 / np.array(n_pairs))) if n_pairs else 500.0

    eigvals, eigvecs = np.linalg.eigh(R)
    eigvals = np.maximum(eigvals, 1e-4)
    R_psd = eigvecs @ np.diag(eigvals) @ eigvecs.T
    d = np.sqrt(np.diag(R_psd))
    R_psd = R_psd / np.outer(d, d)

    def solve_paths(mat: np.ndarray) -> dict[str, float]:
        a1, a2, a3 = mat[0, 1], mat[0, 2], mat[0, 3]
        X_idx = [0, 1, 2, 3]
        R_xx = mat[np.ix_(X_idx, X_idx)]
        r_xy = mat[X_idx, 4]
        betas = np.linalg.solve(R_xx + 1e-6 * np.eye(4), r_xy)
        c_prime, b1, b2, b3 = betas
        return {
            "indirect_effort": float(a1 * b1),
            "indirect_creativity": float(a2 * b2),
            "indirect_narrativity": float(a3 * b3),
            "direct_c_prime": float(c_prime),
            "total_c": float(mat[0, 4]),
        }

    point = solve_paths(R_psd)
    rng = np.random.default_rng(seed)
    boot_paths: dict[str, list[float]] = {k: [] for k in point}
    df_wish = max(len(required_vars) + 2, int(round(harm_n)))
    cov_sample = stats.wishart(df=df_wish, scale=R_psd / df_wish)
    for _ in range(n_boot):
        S = cov_sample.rvs(random_state=rng)
        sd = np.sqrt(np.diag(S))
        Rb = S / np.outer(sd, sd)
        pb = solve_paths(Rb)
        for k, val in pb.items():
            boot_paths[k].append(val)

    med_rows = []
    for k, val in point.items():
        arr = np.array(boot_paths[k], dtype=float)
        med_rows.append(
            {
                "pathway": k,
                "estimate": val,
                "ci_low": float(np.percentile(arr, 2.5)),
                "ci_high": float(np.percentile(arr, 97.5)),
                "harmonic_N": harm_n,
            }
        )
    return pooled_df, pd.DataFrame(med_rows)


def plot_forest(eff_primary: pd.DataFrame, pooled_attr: dict[str, float], out_path: Path) -> None:
    """Save 300 DPI forest plot comparing Attributed AI Bias vs. Blind Preference Benchmark."""
    df = eff_primary.copy()
    df["se"] = np.sqrt(df["vi"])
    df["ci_low"] = df["hedges_g"] - 1.96 * df["se"]
    df["ci_high"] = df["hedges_g"] + 1.96 * df["se"]
    df = df.sort_values(["condition", "domain", "hedges_g"], ascending=[True, True, True]).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(8.2, max(4.8, 0.44 * (len(df) + 2))), dpi=300)
    y_pos = np.arange(len(df)) + 1.3
    color_map = {
        ("attributed", "meaning_worth"): "#C53030",
        ("attributed", "sensory"): "#2B6CB0",
        ("attributed", "overall"): "#4A5568",
        ("blind", "sensory"): "#2F855A",
        ("blind", "meaning_worth"): "#38A169",
    }
    colors = [color_map.get((c, d), "#4A5568") for c, d in zip(df["condition"], df["domain"])]

    ax.errorbar(
        df["hedges_g"], y_pos, xerr=1.96 * df["se"], fmt="none", ecolor="#4A5568", capsize=3, linewidth=1.1
    )
    ax.scatter(df["hedges_g"], y_pos, color=colors, s=65, zorder=5, edgecolor="#1A202C", linewidth=0.6)

    # Pooled REML diamond for attributed-label effects at y=0.2
    est, lo, hi = pooled_attr["estimate"], pooled_attr["ci_low"], pooled_attr["ci_high"]
    ax.fill([lo, est, hi, est], [0.2, 0.45, 0.2, -0.05], color="#9B2C2C", edgecolor="#1A202C", linewidth=0.8, zorder=5)

    ax.axvline(0.0, color="#718096", linestyle="--", linewidth=1.0)
    labels = [
        f"{sid.replace('_', ' ')} — {outc} [{cond.title()}]"
        for sid, outc, cond in zip(df["study_id"], df["outcome"], df["condition"])
    ]
    ax.set_yticks([0.2] + list(y_pos))
    ax.set_yticklabels(["Pooled REML (Attributed Labels)"] + labels, fontsize=8.5)
    ax.set_xlabel("Hedges' g (AI − Human; negative = anti-AI bias, positive = AI preferred)")
    ax.set_title("Study 1: Attributed-Label Anti-AI Bias vs. Blind-Condition Preference Paradox")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_funnel(yi: np.ndarray, vi: np.ndarray, pooled_est: float, egger_p: float, out_path: Path) -> None:
    """Save 300 DPI funnel plot with pseudo-95% CI triangle and Egger p-value."""
    se = np.sqrt(vi)
    max_se = max(float(se.max()) * 1.15, 0.12)
    fig, ax = plt.subplots(figsize=(6.2, 4.4), dpi=300)
    se_grid = np.linspace(0, max_se, 50)
    ax.plot(pooled_est - 1.96 * se_grid, se_grid, linestyle="--", color="#718096", linewidth=1.0)
    ax.plot(pooled_est + 1.96 * se_grid, se_grid, linestyle="--", color="#718096", linewidth=1.0)
    ax.axvline(pooled_est, color="#C53030", linestyle="-", linewidth=1.2, label=f"REML g = {pooled_est:.2f}")
    ax.scatter(yi, se, color="#2B6CB0", s=55, edgecolor="#1A202C", linewidth=0.6, zorder=5)
    ax.invert_yaxis()
    ax.set_xlabel("Hedges' g (Attributed AI − Human)")
    ax.set_ylabel("Standard Error (SE)")
    ax.set_title(f"Study 1: Funnel Plot (Egger's test p = {egger_p:.3f})")
    ax.legend(frameon=False, loc="lower left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_loo(loo_df: pd.DataFrame, overall_est: float, out_path: Path) -> None:
    """Save 300 DPI leave-one-out sensitivity plot."""
    fig, ax = plt.subplots(figsize=(6.8, max(3.8, 0.42 * len(loo_df))), dpi=300)
    y_pos = np.arange(len(loo_df))
    est = loo_df["estimate"].to_numpy()
    err_lo = est - loo_df["ci_low"].to_numpy()
    err_hi = loo_df["ci_high"].to_numpy() - est
    ax.errorbar(est, y_pos, xerr=[err_lo, err_hi], fmt="o", color="#2B6CB0", ecolor="#4A5568", capsize=3.5)
    ax.axvline(overall_est, color="#C53030", linestyle="--", linewidth=1.1, label=f"Full REML g = {overall_est:.2f}")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"Omit {s}" for s in loo_df["omitted_study"]], fontsize=8.5)
    ax.set_xlabel("Leave-One-Out Pooled Hedges' g (95% CI)")
    ax.set_title("Study 1: Leave-One-Out Sensitivity Analysis (Attributed Labels)")
    ax.legend(frameon=False, loc="best")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Study 1 meta-analysis & Python TSSEM summary")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--mode", choices=["pilot", "full"], default=None)
    parser.add_argument("--effects-csv", type=Path, default=REPO_ROOT / "literature" / "extracted_effects.csv")
    parser.add_argument("--corr-csv", type=Path, default=REPO_ROOT / "literature" / "extracted_correlations.csv")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    mode = args.mode or config["project"]["mode"]
    set_seed(int(config["project"]["random_seed"]))
    dirs = ensure_dirs()

    ran_any = False
    if args.effects_csv.exists():
        eff = pd.read_csv(args.effects_csv)
        has_cond = "condition" in eff.columns
        has_prim = "is_primary_study_domain" in eff.columns

        if has_cond and has_prim:
            prim_all = eff[eff["is_primary_study_domain"]].copy()
            attr_prim = prim_all[prim_all["condition"] == "attributed"].copy()
            attr_main = attr_prim[attr_prim["domain"].isin(["sensory", "meaning_worth"])].copy()
        else:
            prim_all = eff.copy()
            attr_main = eff.copy()

        # 1. Overall attributed-label REML + Egger
        yi = attr_main["hedges_g"].to_numpy(dtype=float)
        vi = attr_main["vi"].to_numpy(dtype=float)
        labels = attr_main["effect_id"].astype(str).tolist() if "effect_id" in attr_main.columns else attr_main["study_id"].astype(str).tolist()
        summary = reml_meta_analysis(yi, vi)
        egger = egger_regression_test(yi, vi) if len(yi) >= 3 else {}
        summary.update({f"egger_{k}": v for k, v in egger.items()})
        summary["subset"] = "attributed_primary_sensory_and_meaning"
        pd.DataFrame([summary]).to_csv(dirs["tables"] / "study1_meta_summary.csv", index=False)

        # 2. Subgroup / Domain moderator table (including Blind vs Attributed paradox!)
        mod_rows: list[dict[str, Any]] = []
        subgroups = {}
        if has_cond and "domain" in eff.columns:
            specs = [
                ("attributed_sensory", eff[(eff["condition"] == "attributed") & (eff["domain"] == "sensory") & eff["is_primary_study_domain"]]),
                ("attributed_meaning_worth", eff[(eff["condition"] == "attributed") & (eff["domain"] == "meaning_worth") & eff["is_primary_study_domain"]]),
                ("attributed_all_effects", eff[eff["condition"] == "attributed"]),
                ("blind_sensory", eff[(eff["condition"] == "blind") & (eff["domain"] == "sensory")]),
                ("blind_all_effects", eff[eff["condition"] == "blind"]),
            ]
            for name, sub in specs:
                if len(sub) >= 2:
                    r = reml_meta_analysis(sub["hedges_g"].to_numpy(dtype=float), sub["vi"].to_numpy(dtype=float))
                    r["subgroup"] = name
                    r["n_studies"] = int(sub["study_id"].nunique())
                    mod_rows.append(r)
                    subgroups[name] = r
            if "attributed_sensory" in subgroups and "attributed_meaning_worth" in subgroups:
                qb, pb = compute_q_between(subgroups["attributed_sensory"], subgroups["attributed_meaning_worth"])
                for mr in mod_rows:
                    if mr["subgroup"] in ("attributed_sensory", "attributed_meaning_worth"):
                        mr["Q_between_sensory_vs_meaning"] = qb
                        mr["p_between_sensory_vs_meaning"] = pb
            if mod_rows:
                pd.DataFrame(mod_rows).to_csv(dirs["tables"] / "study1_domain_moderator.csv", index=False)

        # 3. Leave-one-out sensitivity & plots
        if len(yi) >= 3:
            loo_df = leave_one_out(yi, vi, labels)
            loo_df.to_csv(dirs["tables"] / "study1_loo_sensitivity.csv", index=False)
            plot_loo(loo_df, summary["estimate"], dirs["figures"] / "fig_study1_loo.png")
        plot_forest(prim_all, summary, dirs["figures"] / "fig_study1_forest.png")
        if egger:
            plot_funnel(yi, vi, summary["estimate"], egger["p_value"], dirs["figures"] / "fig_study1_funnel.png")
        ran_any = True

    if args.corr_csv.exists():
        cdf = pd.read_csv(args.corr_csv)
        n_boot = int(config["execution_limits"][mode].get("bootstrap_n", 500))
        pooled, med = tssem_parallel_mediation_python(cdf, n_boot=n_boot, seed=int(config["project"]["random_seed"]))
        pooled.to_csv(dirs["tables"] / "study1_corr_coverage.csv", index=False)
        if not med.empty:
            med.to_csv(dirs["tables"] / "study1_tssem_mediation.csv", index=False)
        ran_any = True

    if not ran_any:
        print(f"INFO: No extracted coding files found at {args.effects_csv} or {args.corr_csv}.", file=sys.stderr)
        return 0
    print(f"[04_study1_meta_masem] Completed mode={mode}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
