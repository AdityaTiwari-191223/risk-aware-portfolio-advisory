"""Suitability metrics.

* ``target_distance``   - secondary metric: distance to each investor's own target weights.
* ``midpoint_distance`` - primary metric in the paper: distance to the profile's band midpoints.
* ``band_violation``    - new: how far a portfolio sits OUTSIDE the profile's allowed bands, for
  equities, bonds, cash, alternatives AND crypto. Zero means fully inside every band.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .allocators import GROUPS, PROFILE_BOUNDS, group_sum

BAND_GROUPS = ("equity", "bonds", "cash", "alternatives", "crypto")


def midpoint(profile: str, group: str) -> float:
    lo, hi = PROFILE_BOUNDS[profile][group]
    return (lo + hi) / 2.0


def target_distance(weights: np.ndarray, row: pd.Series) -> float:
    return float(abs(group_sum(weights, "equity") - row["Equity_Target_Weight"])
                 + abs(group_sum(weights, "bonds") - row["Bond_Target_Weight"])
                 + abs(group_sum(weights, "cash") - row["Cash_Target_Weight"]))


def midpoint_distance(weights: np.ndarray, profile: str) -> float:
    return float(sum(abs(group_sum(weights, g) - midpoint(profile, g)) for g in ("equity", "bonds", "cash")))


def band_excess(weights: np.ndarray, profile: str) -> dict[str, float]:
    """Amount by which each group lies outside its band (0 when inside)."""
    out = {}
    for g in BAND_GROUPS:
        lo, hi = PROFILE_BOUNDS[profile][g]
        s = group_sum(weights, g)
        out[g] = max(lo - s, 0.0) + max(s - hi, 0.0)
    return out


def band_violation(weights: np.ndarray, profile: str, tol: float = 1e-4) -> tuple[float, bool]:
    """Total excess outside all bands, and whether any band is violated (beyond a small tolerance)."""
    ex = band_excess(weights, profile)
    total = float(sum(ex.values()))
    return total, bool(any(v > tol for v in ex.values()))


def conservative_crypto_flag(weights: np.ndarray, limit: float = 0.03) -> bool:
    """True when crypto exceeds the conservative band limit (a serious suitability failure)."""
    return bool(weights[GROUPS["crypto"]].sum() > limit + 1e-4)
