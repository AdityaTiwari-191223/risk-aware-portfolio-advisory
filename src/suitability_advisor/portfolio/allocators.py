"""Stage II: capital-market assumptions, profile bands and the four allocators.

Logic is unchanged from the original study code (so results reproduce); only the module layout is new.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize

warnings.filterwarnings(
    "ignore",
    message="Values in x were outside bounds during a minimize step, clipping to bounds",
    category=RuntimeWarning,
)


ASSETS = [
    "US_Equity",
    "Intl_Equity",
    "Bonds",
    "REITs",
    "Gold",
    "Crypto",
    "Cash",
]

EXPECTED_RETURNS = np.array([0.095, 0.085, 0.045, 0.070, 0.050, 0.160, 0.025])
VOLATILITIES = np.array([0.18, 0.20, 0.07, 0.15, 0.11, 0.55, 0.01])
CORRELATIONS = np.array(
    [
        [1.00, 0.82, 0.15, 0.62, 0.12, 0.35, 0.05],
        [0.82, 1.00, 0.18, 0.58, 0.10, 0.30, 0.04],
        [0.15, 0.18, 1.00, 0.12, 0.20, 0.02, 0.55],
        [0.62, 0.58, 0.12, 1.00, 0.08, 0.18, 0.03],
        [0.12, 0.10, 0.20, 0.08, 1.00, 0.05, 0.10],
        [0.35, 0.30, 0.02, 0.18, 0.05, 1.00, 0.00],
        [0.05, 0.04, 0.55, 0.03, 0.10, 0.00, 1.00],
    ]
)
COVARIANCE = np.outer(VOLATILITIES, VOLATILITIES) * CORRELATIONS
RISK_FREE_RATE = 0.025

GROUPS = {
    "equity": [0, 1, 3],
    "bonds": [2],
    "cash": [6],
    "alternatives": [4, 5],
    "crypto": [5],
}

PROFILE_BOUNDS = {
    "Conservative": {
        "equity": (0.15, 0.45),
        "bonds": (0.35, 0.70),
        "cash": (0.05, 0.20),
        "alternatives": (0.00, 0.10),
        "crypto": (0.00, 0.03),
    },
    "Balanced": {
        "equity": (0.35, 0.70),
        "bonds": (0.15, 0.45),
        "cash": (0.02, 0.15),
        "alternatives": (0.02, 0.15),
        "crypto": (0.00, 0.06),
    },
    "Aggressive": {
        "equity": (0.55, 0.90),
        "bonds": (0.05, 0.25),
        "cash": (0.00, 0.10),
        "alternatives": (0.03, 0.20),
        "crypto": (0.01, 0.10),
    },
}
MARKET_CAP_WEIGHTS = np.array([0.32, 0.20, 0.25, 0.08, 0.07, 0.03, 0.05])


def portfolio_metrics(weights: np.ndarray) -> dict:
    expected_return = float(weights @ EXPECTED_RETURNS)
    volatility = float(np.sqrt(weights @ COVARIANCE @ weights))
    sharpe = (expected_return - RISK_FREE_RATE) / volatility if volatility > 0 else 0.0
    return {
        "expected_return": expected_return,
        "volatility": volatility,
        "sharpe": float(sharpe),
    }


def group_sum(weights: np.ndarray, group_name: str) -> float:
    return float(weights[GROUPS[group_name]].sum())


def build_profile_targets(row: pd.Series) -> dict:
    profile = row["Risk_Profile"]
    bounds = PROFILE_BOUNDS[profile]

    target_equity = float(np.clip(row["Equity_Target_Weight"], *bounds["equity"]))
    target_bonds = float(np.clip(row["Bond_Target_Weight"], *bounds["bonds"]))
    target_cash = float(np.clip(row["Cash_Target_Weight"], *bounds["cash"]))

    alt_base = 0.02 + 0.10 * float(row["Alternative_Assets"]) + 0.03 * float(row["Real_Estate_Investment"])
    target_alts = float(np.clip(alt_base, *bounds["alternatives"]))

    crypto_base = 0.01 + 0.07 * float(row["Crypto_Investment"])
    target_crypto = float(np.clip(crypto_base, *bounds["crypto"]))

    return {
        "equity": target_equity,
        "bonds": target_bonds,
        "cash": target_cash,
        "alternatives": target_alts,
        "crypto": target_crypto,
    }


def heuristic_weights(row: pd.Series) -> np.ndarray:
    targets = build_profile_targets(row)

    remaining_alt = max(targets["alternatives"] - targets["crypto"], 0.0)
    us_equity = targets["equity"] * 0.62
    intl_equity = targets["equity"] * 0.23
    reits = targets["equity"] * 0.15
    bonds = targets["bonds"]
    gold = remaining_alt
    crypto = targets["crypto"]
    cash = max(1.0 - (us_equity + intl_equity + reits + bonds + gold + crypto), 0.0)

    weights = np.array([us_equity, intl_equity, bonds, reits, gold, crypto, cash], dtype=float)
    return weights / weights.sum()


def risk_aversion_from_row(row: pd.Series) -> float:
    profile_scale = {"Conservative": 7.5, "Balanced": 4.5, "Aggressive": 2.5}[row["Risk_Profile"]]
    liquidity_penalty = 2.0 * float(row["Liquidity_Needs"])
    debt_penalty = 1.8 * float(row["Debt_to_Income"])
    horizon_discount = 0.08 * float(row["Investment_Horizon_Years"])
    gamma = profile_scale + liquidity_penalty + debt_penalty - horizon_discount
    return max(gamma, 1.5)


def build_constraints(row: pd.Series) -> tuple[list[tuple[float, float]], list[dict]]:
    profile = row["Risk_Profile"]
    bounds = PROFILE_BOUNDS[profile]

    per_asset_bounds = [
        (0.05, 0.55),
        (0.00, 0.35),
        (0.05, 0.70),
        (0.00, 0.20),
        (0.00, 0.12),
        (bounds["crypto"][0], bounds["crypto"][1]),
        (bounds["cash"][0], bounds["cash"][1]),
    ]

    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]

    def group_constraint(indices: list[int], lower: float, upper: float) -> list[dict]:
        return [
            {"type": "ineq", "fun": lambda w, idx=indices, lo=lower: np.sum(w[idx]) - lo},
            {"type": "ineq", "fun": lambda w, idx=indices, hi=upper: hi - np.sum(w[idx])},
        ]

    constraints.extend(group_constraint(GROUPS["equity"], *bounds["equity"]))
    constraints.extend(group_constraint(GROUPS["bonds"], *bounds["bonds"]))
    constraints.extend(group_constraint(GROUPS["cash"], *bounds["cash"]))
    constraints.extend(group_constraint(GROUPS["alternatives"], *bounds["alternatives"]))
    constraints.extend(group_constraint(GROUPS["crypto"], *bounds["crypto"]))

    return per_asset_bounds, constraints


def mean_variance_weights(row: pd.Series) -> np.ndarray:
    gamma = risk_aversion_from_row(row)
    x0 = heuristic_weights(row)
    bounds, constraints = build_constraints(row)

    def objective(weights: np.ndarray) -> float:
        variance = weights @ COVARIANCE @ weights
        expected_return = weights @ EXPECTED_RETURNS
        return float(gamma * variance - expected_return)

    result = minimize(objective, x0=x0, method="SLSQP", bounds=bounds, constraints=constraints)
    if not result.success:
        return x0
    weights = np.clip(result.x, 0.0, 1.0)
    return weights / weights.sum()


def black_litterman_weights(row: pd.Series) -> np.ndarray:
    tau = 0.05
    delta = risk_aversion_from_row(row)
    pi = delta * COVARIANCE @ MARKET_CAP_WEIGHTS

    profile = row["Risk_Profile"]
    rt = float(row["Risk_Tolerance"])
    mk = float(row["Market_Knowledge"])
    crypto_interest = float(row["Crypto_Investment"])
    liq = float(row["Liquidity_Needs"])

    if profile == "Aggressive":
        q = np.array([
            0.020 + 0.020 * rt,
            0.012 + 0.010 * mk / 10,
            -0.010 - 0.008 * liq,
            0.045 + 0.030 * crypto_interest,
        ])
    elif profile == "Balanced":
        q = np.array([
            0.010 + 0.010 * rt,
            0.006 + 0.008 * mk / 10,
            0.002 - 0.004 * liq,
            0.015 + 0.010 * crypto_interest,
        ])
    else:
        q = np.array([
            -0.006 + 0.004 * rt,
            0.012 + 0.006 * mk / 10,
            0.010 + 0.008 * liq,
            -0.020 + 0.008 * crypto_interest,
        ])

    # Views: US equity outperform, international equity outperform, bonds relative to cash, crypto premium.
    P = np.array(
        [
            [1, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, -1],
            [0, 0, 0, 0, 0, 1, 0],
        ],
        dtype=float,
    )
    omega = np.diag(np.diag(P @ (tau * COVARIANCE) @ P.T) + 1e-6)
    middle = np.linalg.inv(np.linalg.inv(tau * COVARIANCE) + P.T @ np.linalg.inv(omega) @ P)
    posterior_returns = middle @ (
        np.linalg.inv(tau * COVARIANCE) @ pi + P.T @ np.linalg.inv(omega) @ q
    )

    x0 = heuristic_weights(row)
    bounds, constraints = build_constraints(row)

    def objective(weights: np.ndarray) -> float:
        variance = weights @ COVARIANCE @ weights
        expected_return = weights @ posterior_returns
        return float(delta * variance - expected_return)

    result = minimize(objective, x0=x0, method="SLSQP", bounds=bounds, constraints=constraints)
    if not result.success:
        return x0
    weights = np.clip(result.x, 0.0, 1.0)
    return weights / weights.sum()


def risk_parity_weights(row: pd.Series) -> np.ndarray:
    profile = row["Risk_Profile"]
    bounds = PROFILE_BOUNDS[profile]

    inverse_vol = 1.0 / VOLATILITIES
    base = inverse_vol / inverse_vol.sum()

    if profile == "Conservative":
        tilt = np.array([0.70, 0.55, 1.70, 0.60, 0.80, 0.10, 1.20])
    elif profile == "Balanced":
        tilt = np.array([1.00, 0.90, 1.15, 0.95, 0.85, 0.30, 0.75])
    else:
        tilt = np.array([1.25, 1.10, 0.70, 1.05, 0.80, 0.55, 0.35])

    weights = base * tilt
    weights = weights / weights.sum()

    equity_sum = group_sum(weights, "equity")
    if equity_sum < bounds["equity"][0]:
        add = bounds["equity"][0] - equity_sum
        weights[0] += add * 0.65
        weights[1] += add * 0.20
        weights[3] += add * 0.15
        weights[2] = max(weights[2] - add * 0.7, 0.0)
        weights[6] = max(weights[6] - add * 0.3, 0.0)

    weights[5] = float(np.clip(weights[5], *bounds["crypto"]))
    weights[6] = float(np.clip(weights[6], *bounds["cash"]))
    weights = np.clip(weights, 0.0, 1.0)
    weights = weights / weights.sum()
    return weights


ALLOCATORS = {
    "heuristic_profile": heuristic_weights,
    "mean_variance": mean_variance_weights,
    "black_litterman": black_litterman_weights,
    "risk_parity": risk_parity_weights,
}
