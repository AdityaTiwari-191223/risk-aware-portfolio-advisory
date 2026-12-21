"""Statistical helpers: bootstrap intervals, paired/unpaired tests and multiple-comparison control."""
from __future__ import annotations

import numpy as np
from scipy import stats


def bootstrap_mean_diff(a, b=None, paired: bool = True, n_boot: int = 10_000, seed: int = 42):
    """Mean difference (a - b) with a 95% percentile bootstrap interval and a two-sided bootstrap p-value."""
    rng = np.random.default_rng(seed)
    a = np.asarray(a, float)
    if b is None:
        d = a
        n = len(d)
        draws = np.array([d[rng.integers(0, n, n)].mean() for _ in range(n_boot)])
        obs = d.mean()
    elif paired:
        d = a - np.asarray(b, float)
        n = len(d)
        draws = np.array([d[rng.integers(0, n, n)].mean() for _ in range(n_boot)])
        obs = d.mean()
    else:
        b = np.asarray(b, float)
        draws = np.array([a[rng.integers(0, len(a), len(a))].mean() - b[rng.integers(0, len(b), len(b))].mean()
                          for _ in range(n_boot)])
        obs = a.mean() - b.mean()
    lo, hi = np.percentile(draws, [2.5, 97.5])
    p = 2 * min((draws <= 0).mean(), (draws >= 0).mean())
    return float(obs), float(lo), float(hi), float(min(p, 1.0))


def wilcoxon_p(a, b) -> float:
    d = np.asarray(a, float) - np.asarray(b, float)
    if np.allclose(d, 0):
        return 1.0
    return float(stats.wilcoxon(d).pvalue)


def mannwhitney_p(a, b) -> float:
    return float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue)


def holm(pvalues) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (controls family-wise error)."""
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(running, 1.0)
    return adj


def benjamini_hochberg(pvalues) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (controls false discovery rate)."""
    p = np.asarray(pvalues, float)
    m = len(p)
    order = np.argsort(p)[::-1]
    adj = np.empty(m)
    running = 1.0
    for rank, idx in enumerate(order):
        i = m - rank
        running = min(running, p[idx] * m / i)
        adj[idx] = running
    return adj
