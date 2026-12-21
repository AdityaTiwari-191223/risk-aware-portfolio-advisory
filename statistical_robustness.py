"""
statistical_robustness.py

Adds real statistical evidence (bootstrap confidence intervals + significance
tests) to the three comparative results in the paper:

  1. Portfolio construction comparison      (Table III)
  2. Reinforcement-learning policy comparison (Table IV)
  3. Historical backtest comparison          (Table V)

WHY THIS EXISTS
----------------
The manuscript currently reports single point estimates for each method
(one suitability distance, one Sharpe ratio, one average reward, etc.).
A methods-focused reviewer will reasonably ask: is the difference between,
say, Mean-Variance and Heuristic for aggressive investors actually
distinguishable from noise, or could it disappear under a different sample
/ seed / market window?

This script does NOT invent numbers. It expects you to point it at your own
raw, per-trial outputs (the kind of intermediate data your pipeline already
produces before it gets collapsed into a single row per Table III/IV/V).
If you don't have one of the three inputs, just skip that section --- the
script is split into three independent parts.

EXPECTED INPUT FORMATS
-----------------------
1) Portfolio comparison (per-investor, not just per-profile average)
   CSV with columns:
       investor_id, profile, method, suitability_distance, return, sharpe
   i.e. one row per (investor, method) pair across your 300-investor sample.
   This is what you'd have BEFORE averaging into Table III.

2) RL policy comparison (per-seed or per-episode, not just the final mean)
   CSV with columns:
       seed, episode, method, reward, cumulative_return, sharpe
   i.e. the raw evaluation log across your 180 eval episodes, ideally
   repeated across multiple training seeds. If you only ran one seed,
   per-episode reward is still usable for a within-seed bootstrap.

3) Historical backtest (monthly returns, not just summary CAGR/Sharpe)
   CSV with columns:
       date, profile, method, monthly_return
   i.e. the actual month-by-month return series your backtest produced
   for each profile-method pair, before collapsing into Table V.

If your column names differ, just edit the CONFIG section below or rename
columns when loading.

OUTPUT
------
For each section, the script prints:
  - bootstrap 95% CI on the metric, per method (and per profile where relevant)
  - a paired test (Wilcoxon signed-rank, or paired bootstrap difference)
    between the best method and each runner-up
  - a plain-language statement of whether the observed difference survives
    at the 95% level

Run with:  python statistical_robustness.py
"""

import numpy as np
import pandas as pd
from pathlib import Path

# ----------------------------------------------------------------------
# CONFIG -- point these at your actual files. Leave as None to skip a
# section if you don't have that raw data saved.
# ----------------------------------------------------------------------
PORTFOLIO_CSV = None   # e.g. "data/portfolio_per_investor.csv"
RL_CSV = None          # e.g. "data/rl_per_episode.csv"
BACKTEST_CSV = None    # e.g. "data/backtest_monthly_returns.csv"

N_BOOTSTRAP = 10000
RANDOM_SEED = 42
CI_LEVEL = 0.95

rng = np.random.default_rng(RANDOM_SEED)


# ----------------------------------------------------------------------
# Generic helpers
# ----------------------------------------------------------------------
def bootstrap_ci(values, statistic=np.mean, n_boot=N_BOOTSTRAP, ci=CI_LEVEL):
    """Bootstrap confidence interval for a statistic of a 1-D sample."""
    values = np.asarray(values)
    values = values[~np.isnan(values)]
    if len(values) < 2:
        return statistic(values), (np.nan, np.nan)
    boot_stats = np.empty(n_boot)
    n = len(values)
    for i in range(n_boot):
        sample = rng.choice(values, size=n, replace=True)
        boot_stats[i] = statistic(sample)
    lo = np.percentile(boot_stats, (1 - ci) / 2 * 100)
    hi = np.percentile(boot_stats, (1 + ci) / 2 * 100)
    return statistic(values), (lo, hi)


def paired_bootstrap_diff(a, b, n_boot=N_BOOTSTRAP, ci=CI_LEVEL):
    """
    Bootstrap CI for the paired difference mean(a) - mean(b), where a and b
    are matched (same investor / same episode / same period). Returns the
    point estimate, the CI, and a two-sided p-value-like quantity (the
    fraction of bootstrap differences that cross zero, doubled).
    """
    a, b = np.asarray(a), np.asarray(b)
    mask = ~np.isnan(a) & ~np.isnan(b)
    a, b = a[mask], b[mask]
    n = len(a)
    if n < 2:
        return np.nan, (np.nan, np.nan), np.nan
    diffs = a - b
    point = diffs.mean()
    boot_means = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot_means[i] = diffs[idx].mean()
    lo = np.percentile(boot_means, (1 - ci) / 2 * 100)
    hi = np.percentile(boot_means, (1 + ci) / 2 * 100)
    # two-sided "p-value": proportion of bootstrap draws on the other side of 0
    p_left = np.mean(boot_means <= 0)
    p_right = np.mean(boot_means >= 0)
    p_value = 2 * min(p_left, p_right)
    return point, (lo, hi), p_value


def wilcoxon_signed_rank(a, b):
    """
    Lightweight Wilcoxon signed-rank test (paired, non-parametric) without
    requiring scipy. Returns the W statistic and a normal-approximation
    two-sided p-value. Falls back to scipy if available (more accurate for
    small n with ties).
    """
    try:
        from scipy.stats import wilcoxon
        a, b = np.asarray(a), np.asarray(b)
        mask = ~np.isnan(a) & ~np.isnan(b)
        stat, p = wilcoxon(a[mask], b[mask])
        return stat, p
    except ImportError:
        a, b = np.asarray(a), np.asarray(b)
        mask = ~np.isnan(a) & ~np.isnan(b)
        d = (a[mask] - b[mask])
        d = d[d != 0]
        n = len(d)
        if n < 1:
            return np.nan, np.nan
        ranks = pd.Series(np.abs(d)).rank().values
        w_pos = ranks[d > 0].sum()
        w_neg = ranks[d < 0].sum()
        W = min(w_pos, w_neg)
        mean_W = n * (n + 1) / 4
        std_W = np.sqrt(n * (n + 1) * (2 * n + 1) / 24)
        z = (W - mean_W) / std_W if std_W > 0 else 0
        from math import erf, sqrt
        p = 2 * (1 - 0.5 * (1 + erf(abs(z) / sqrt(2))))
        return W, p


def sharpe_ratio(returns, periods_per_year=12, rf=0.0):
    returns = np.asarray(returns)
    excess = returns - rf / periods_per_year
    if excess.std(ddof=1) == 0:
        return np.nan
    return (excess.mean() / excess.std(ddof=1)) * np.sqrt(periods_per_year)


def block_bootstrap_sharpe_ci(returns, block_size=6, n_boot=N_BOOTSTRAP,
                               periods_per_year=12, ci=CI_LEVEL):
    """
    Stationary/moving block bootstrap for Sharpe ratio CI on a return series
    that may be autocorrelated (monthly market returns usually are, at least
    mildly). block_size is in periods (e.g. 6 months).
    """
    returns = np.asarray(returns)
    n = len(returns)
    if n < block_size * 2:
        return sharpe_ratio(returns, periods_per_year), (np.nan, np.nan)
    n_blocks = int(np.ceil(n / block_size))
    boot_sharpes = np.empty(n_boot)
    for i in range(n_boot):
        starts = rng.integers(0, n - block_size + 1, size=n_blocks)
        sample = np.concatenate([returns[s:s + block_size] for s in starts])[:n]
        boot_sharpes[i] = sharpe_ratio(sample, periods_per_year)
    lo = np.percentile(boot_sharpes, (1 - ci) / 2 * 100)
    hi = np.percentile(boot_sharpes, (1 + ci) / 2 * 100)
    return sharpe_ratio(returns, periods_per_year), (lo, hi)


def verdict(ci_low, ci_high):
    """Plain-language read of whether a CI excludes zero."""
    if np.isnan(ci_low) or np.isnan(ci_high):
        return "insufficient data"
    if ci_low > 0 or ci_high < 0:
        return "difference holds at 95% (CI excludes 0)"
    return "NOT significant at 95% (CI includes 0)"


# ----------------------------------------------------------------------
# SECTION 1: Portfolio construction comparison (Table III)
# ----------------------------------------------------------------------
def run_portfolio_section(csv_path):
    print("\n" + "=" * 70)
    print("SECTION 1: Portfolio construction comparison (Table III)")
    print("=" * 70)
    df = pd.read_csv(csv_path)
    required = {"investor_id", "profile", "method", "suitability_distance", "return"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Portfolio CSV missing columns: {missing}")

    for profile in sorted(df["profile"].unique()):
        sub = df[df["profile"] == profile]
        print(f"\n--- Profile: {profile} ---")

        # Bootstrap CI per method on suitability distance and return
        for metric in ["suitability_distance", "return"]:
            print(f"\n  Metric: {metric}")
            for method in sorted(sub["method"].unique()):
                vals = sub[sub["method"] == method][metric].values
                point, (lo, hi) = bootstrap_ci(vals)
                print(f"    {method:<15s} mean={point:.4f}  95% CI=({lo:.4f}, {hi:.4f})  n={len(vals)}")

        # Paired comparison: best method vs every other method, matched by investor_id
        means = sub.groupby("method")["suitability_distance"].mean()
        best_method = means.idxmin()  # lower suitability distance = better fit
        print(f"\n  Best method by mean suitability distance: {best_method}")
        pivot = sub.pivot(index="investor_id", columns="method", values="suitability_distance")
        for other in pivot.columns:
            if other == best_method:
                continue
            a = pivot[best_method].values
            b = pivot[other].values
            point, (lo, hi), p = paired_bootstrap_diff(a, b)
            w_stat, w_p = wilcoxon_signed_rank(a, b)
            print(f"    {best_method} vs {other}: mean diff={point:.4f}  "
                  f"95% CI=({lo:.4f}, {hi:.4f})  bootstrap p~{p:.3f}  "
                  f"Wilcoxon p={w_p:.3f}  -> {verdict(lo, hi)}")


# ----------------------------------------------------------------------
# SECTION 2: RL policy comparison (Table IV)
# ----------------------------------------------------------------------
def run_rl_section(csv_path):
    print("\n" + "=" * 70)
    print("SECTION 2: Reinforcement-learning policy comparison (Table IV)")
    print("=" * 70)
    df = pd.read_csv(csv_path)
    required = {"seed", "episode", "method", "reward"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"RL CSV missing columns: {missing}")

    n_seeds = df["seed"].nunique()
    print(f"\nDetected {n_seeds} seed(s) in the data.")
    if n_seeds == 1:
        print("Only one seed found -- treating per-episode reward as the resample unit.")
        group_col = "episode"
    else:
        print("Multiple seeds found -- aggregating per seed, then bootstrapping across seeds.")
        df = df.groupby(["seed", "method"], as_index=False)["reward"].mean()
        group_col = "seed"

    print("\nPer-method average reward with bootstrap 95% CI:")
    for method in sorted(df["method"].unique()):
        vals = df[df["method"] == method]["reward"].values
        point, (lo, hi) = bootstrap_ci(vals)
        print(f"  {method:<15s} mean reward={point:.4f}  95% CI=({lo:.4f}, {hi:.4f})  n={len(vals)}")

    best_method = df.groupby("method")["reward"].mean().idxmax()
    print(f"\nBest method by mean reward: {best_method}")
    pivot = df.pivot_table(index=group_col, columns="method", values="reward", aggfunc="mean")
    for other in pivot.columns:
        if other == best_method:
            continue
        a, b = pivot[best_method].values, pivot[other].values
        point, (lo, hi), p = paired_bootstrap_diff(a, b)
        w_stat, w_p = wilcoxon_signed_rank(a, b)
        print(f"  {best_method} vs {other}: mean diff={point:.4f}  "
              f"95% CI=({lo:.4f}, {hi:.4f})  bootstrap p~{p:.3f}  "
              f"Wilcoxon p={w_p:.3f}  -> {verdict(lo, hi)}")


# ----------------------------------------------------------------------
# SECTION 3: Historical backtest comparison (Table V)
# ----------------------------------------------------------------------
def run_backtest_section(csv_path):
    print("\n" + "=" * 70)
    print("SECTION 3: Historical backtest comparison (Table V)")
    print("=" * 70)
    df = pd.read_csv(csv_path)
    required = {"date", "profile", "method", "monthly_return"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Backtest CSV missing columns: {missing}")

    for profile in sorted(df["profile"].unique()):
        sub = df[df["profile"] == profile]
        print(f"\n--- Profile: {profile} ---")
        print("  Sharpe ratio with block-bootstrap 95% CI (block=6 months):")
        sharpes = {}
        for method in sorted(sub["method"].unique()):
            returns = sub[sub["method"] == method].sort_values("date")["monthly_return"].values
            point, (lo, hi) = block_bootstrap_sharpe_ci(returns)
            sharpes[method] = (point, lo, hi, returns)
            print(f"    {method:<15s} Sharpe={point:.4f}  95% CI=({lo:.4f}, {hi:.4f})  n_months={len(returns)}")

        best_method = max(sharpes, key=lambda m: sharpes[m][0])
        print(f"\n  Best method by Sharpe ratio: {best_method}")
        best_returns = sharpes[best_method][3]
        for other, (point, lo, hi, other_returns) in sharpes.items():
            if other == best_method:
                continue
            n = min(len(best_returns), len(other_returns))
            diff_point, (dlo, dhi), p = paired_bootstrap_diff(
                best_returns[:n], other_returns[:n]
            )
            print(f"    {best_method} vs {other} (monthly return diff): "
                  f"mean diff={diff_point:.5f}  95% CI=({dlo:.5f}, {dhi:.5f})  "
                  f"bootstrap p~{p:.3f}  -> {verdict(dlo, dhi)}")


# ----------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------
if __name__ == "__main__":
    ran_anything = False

    if PORTFOLIO_CSV and Path(PORTFOLIO_CSV).exists():
        run_portfolio_section(PORTFOLIO_CSV)
        ran_anything = True
    else:
        print("Skipping portfolio section -- set PORTFOLIO_CSV to your per-investor "
              "results file (see docstring for expected columns).")

    if RL_CSV and Path(RL_CSV).exists():
        run_rl_section(RL_CSV)
        ran_anything = True
    else:
        print("Skipping RL section -- set RL_CSV to your per-episode/per-seed "
              "evaluation log (see docstring for expected columns).")

    if BACKTEST_CSV and Path(BACKTEST_CSV).exists():
        run_backtest_section(BACKTEST_CSV)
        ran_anything = True
    else:
        print("Skipping backtest section -- set BACKTEST_CSV to your monthly "
              "return series per profile/method (see docstring for expected columns).")

    if not ran_anything:
        print("\nNo input files configured. Edit PORTFOLIO_CSV / RL_CSV / BACKTEST_CSV "
              "at the top of this script and rerun.")
    else:
        print("\n" + "=" * 70)
        print("Done. Paste the printed CIs and p-values back into Tables III-V "
              "(as extra columns) and into the 'Statistical Robustness of Method "
              "Comparisons' subsection of the paper.")
        print("=" * 70)
