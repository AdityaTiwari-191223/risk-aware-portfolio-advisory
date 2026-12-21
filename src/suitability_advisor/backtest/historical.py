"""Historical return-path check (NOT a trading backtest: fixed weights, no rebalancing, no costs).

Real monthly returns for seven proxies are combined with the average weight each method gives
each profile. Besides CAGR / Sharpe / drawdown, ``risk_limit_compliance`` asks the suitability
question directly: did the realised path stay inside the profile's risk limits?
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.generator import TARGET
from ..portfolio import allocators as A
from ..stats import inference as S

TICKERS = ["VTI", "VEA", "BND", "VNQ", "GLD", "BTC-USD", "SHV"]   # same order as the asset universe
DEFAULT_LIMITS = {   # ILLUSTRATIVE per-profile limits: replace with limits you can justify (see README)
    "Conservative": {"max_annual_vol": 0.08, "max_drawdown": 0.12},
    "Balanced": {"max_annual_vol": 0.12, "max_drawdown": 0.20},
    "Aggressive": {"max_annual_vol": 0.18, "max_drawdown": 0.30},
}


def download_returns(start="2019-01-01", end="2026-04-30") -> pd.DataFrame:   # needs the optional 'market' extra
    import yfinance as yf
    px = yf.download(TICKERS, start=start, end=end, interval="1mo", auto_adjust=True, progress=False)["Close"]
    return px[TICKERS].pct_change().dropna()


def average_weights(df: pd.DataFrame, per_profile: int = 60, seed: int = 42) -> dict[tuple[str, str], np.ndarray]:
    out = {}
    for prof, g in df.groupby(TARGET):
        s = g.sample(min(len(g), per_profile), random_state=seed)
        for name, fn in A.ALLOCATORS.items():
            out[(prof, name)] = np.mean([fn(r) for _, r in s.iterrows()], axis=0)
    return out


def path_stats(r: pd.Series, rf: float = A.RISK_FREE_RATE) -> dict:
    wealth = (1 + r).cumprod()
    years = len(r) / 12
    vol = r.std(ddof=1) * np.sqrt(12)
    cagr = wealth.iloc[-1] ** (1 / years) - 1
    mdd = float((1 - wealth / wealth.cummax()).max())
    return {"cagr": float(cagr), "annual_vol": float(vol), "sharpe": float((r.mean() * 12 - rf) / vol),
            "max_drawdown": mdd, "months": len(r)}


def risk_limit_compliance(r: pd.Series, profile: str, limits=DEFAULT_LIMITS, window: int = 36) -> dict:
    """Whole-period and rolling-window checks against the profile's volatility and drawdown limits."""
    lim = limits[profile]
    full = path_stats(r)
    rows = []
    for i in range(0, len(r) - window + 1):
        w = r.iloc[i:i + window]
        s = path_stats(w)
        rows.append(s["annual_vol"] <= lim["max_annual_vol"] and s["max_drawdown"] <= lim["max_drawdown"])
    return {"vol_ok": full["annual_vol"] <= lim["max_annual_vol"], "drawdown_ok": full["max_drawdown"] <= lim["max_drawdown"],
            "rolling_windows": len(rows), "rolling_share_within_limits": float(np.mean(rows)) if rows else np.nan}


def block_bootstrap_sharpe_diff(a: pd.Series, b: pd.Series, block: int = 6, n_boot: int = 5000, seed: int = 42):
    rng = np.random.default_rng(seed)
    n = len(a)
    starts = np.arange(n - block + 1)
    k = int(np.ceil(n / block))
    def sharpe(x):
        return (x.mean() * 12 - A.RISK_FREE_RATE) / (x.std(ddof=1) * np.sqrt(12))
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([np.arange(s, s + block) for s in rng.choice(starts, k)])[:n]
        diffs.append(sharpe(a.iloc[idx]) - sharpe(b.iloc[idx]))
    return float(sharpe(a) - sharpe(b)), *map(float, np.percentile(diffs, [2.5, 97.5]))


def run(returns: pd.DataFrame, df: pd.DataFrame, limits=DEFAULT_LIMITS, bootstrap_samples: int = 5000) -> dict[str, pd.DataFrame]:
    """Evaluate fixed-weight historical paths.

    ``bootstrap_samples`` controls the two bootstrap procedures used in pairwise
    comparisons. The production default remains 5,000; tests can use a smaller
    value to exercise the full pipeline without spending several minutes sampling.
    """
    W = average_weights(df)
    paths, rows, comp = {}, [], []
    for (prof, method), w in W.items():
        r = pd.Series(returns[TICKERS].to_numpy() @ w, index=returns.index)
        paths[(prof, method)] = r
        rows.append({"profile": prof, "method": method, **path_stats(r)})
        comp.append({"profile": prof, "method": method, **risk_limit_compliance(r, prof, limits)})
    summary = pd.DataFrame(rows)
    tests = []
    for prof, g in summary.groupby("profile"):
        best = g.sort_values("sharpe", ascending=False).iloc[0]["method"]
        for _, o in g.iterrows():
            if o["method"] == best:
                continue
            a, b = paths[(prof, best)], paths[(prof, o["method"])]
            d, lo, hi, p = S.bootstrap_mean_diff(a - b, None, n_boot=bootstrap_samples)
            sd, slo, shi = block_bootstrap_sharpe_diff(a, b, n_boot=bootstrap_samples)
            tests.append({"profile": prof, "best": best, "other": o["method"], "mean_monthly_diff": d, "ci_low": lo,
                          "ci_high": hi, "p_wilcoxon": S.wilcoxon_p(a, b), "sharpe_diff": sd, "sharpe_ci_low": slo,
                          "sharpe_ci_high": shi})
    t = pd.DataFrame(tests)
    t["p_wilcoxon_holm"] = S.holm(t["p_wilcoxon"])
    return {"summary": summary, "compliance": pd.DataFrame(comp), "tests": t}
