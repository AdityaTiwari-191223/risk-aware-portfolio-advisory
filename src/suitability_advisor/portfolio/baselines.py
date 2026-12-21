"""Profile-free baselines, used to test the 'profile first' premise.

* ``one_size_weights``     treats every investor as the same default profile (Balanced).
* ``single_gamma_weights`` mean-variance with ONE global risk-aversion number and the loosest
                           band limits across profiles, so no profile information is used.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .allocators import (COVARIANCE, EXPECTED_RETURNS, GROUPS, MARKET_CAP_WEIGHTS, PROFILE_BOUNDS,
                         mean_variance_weights)

GLOBAL_GAMMA = 4.5  # the Balanced baseline risk-aversion in the study


def one_size_weights(row: pd.Series, default_profile: str = "Balanced") -> np.ndarray:
    r = row.copy()
    r["Risk_Profile"] = default_profile
    return mean_variance_weights(r)


def _union_bounds() -> dict:
    out = {}
    for g in ("equity", "bonds", "cash", "alternatives", "crypto"):
        out[g] = (min(PROFILE_BOUNDS[p][g][0] for p in PROFILE_BOUNDS), max(PROFILE_BOUNDS[p][g][1] for p in PROFILE_BOUNDS))
    return out


def single_gamma_weights(row: pd.Series | None = None, gamma: float = GLOBAL_GAMMA) -> np.ndarray:
    """Same portfolio for everyone: one risk-aversion number, loosest limits. ``row`` is ignored."""
    b = _union_bounds()
    per_asset = [(0.05, 0.55), (0.00, 0.35), (0.05, 0.70), (0.00, 0.20), (0.00, 0.12), b["crypto"], b["cash"]]
    cons = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    for g in ("equity", "bonds", "cash", "alternatives", "crypto"):
        lo, hi = b[g]
        idx = GROUPS[g]
        cons += [{"type": "ineq", "fun": lambda w, i=idx, lo=lo: np.sum(w[i]) - lo},
                 {"type": "ineq", "fun": lambda w, i=idx, hi=hi: hi - np.sum(w[i])}]
    res = minimize(lambda w: float(gamma * w @ COVARIANCE @ w - w @ EXPECTED_RETURNS), x0=MARKET_CAP_WEIGHTS,
                   method="SLSQP", bounds=per_asset, constraints=cons)
    w = np.clip(res.x if res.success else MARKET_CAP_WEIGHTS, 0, 1)
    return w / w.sum()
