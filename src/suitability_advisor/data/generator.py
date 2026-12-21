"""Synthetic investor generator.

The default settings (``label_rule="linear"``, ``label_noise_sd=0.55``) reproduce the
dataset used in the paper exactly. Two switches support robustness checks:

* ``label_rule="nonlinear"`` replaces the linear latent score with one that contains
  interactions and thresholds, so a linear classifier is no longer the true model.
* ``label_noise_sd`` changes the label noise, which sets how hard the profiling task is.

The order of every random draw is kept identical to the original script, so changing
only these two arguments never changes the sampled features.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TARGET = "Risk_Profile"
PROFILES = ("Conservative", "Balanced", "Aggressive")

FEATURE_GROUPS: dict[str, list[str]] = {
    "demographic": ["Age", "Dependents"],
    "financial": ["Annual_Income", "Savings", "Savings_Rate", "Emergency_Fund_Months", "Debt_to_Income"],
    "behavioral": ["Risk_Tolerance", "Loss_Aversion", "Overconfidence", "Recency_Bias", "Liquidity_Needs"],
    "investment": [
        "Investment_Experience", "Investment_Horizon_Years", "Market_Knowledge", "Stock_Market_Exposure",
        "Crypto_Investment", "Real_Estate_Investment", "Alternative_Assets", "Portfolio_Diversification",
    ],
}


def _clip01(x: np.ndarray) -> np.ndarray:
    return np.clip(x, 0.0, 1.0)


def _latent_linear(f: dict) -> np.ndarray:
    return (
        2.4 * f["risk_tolerance"] + 1.2 * f["stock"] + 0.7 * f["crypto"] + 0.3 * f["alt"]
        + 0.05 * f["horizon"] + 0.04 * f["experience"] + 0.08 * f["knowledge"] + 0.4 * f["overconf"]
        - 1.6 * f["loss_aversion"] - 1.0 * f["liquidity"] - 0.8 * f["dti"] - 0.18 * f["dependents"]
    )


def _latent_nonlinear(f: dict) -> np.ndarray:
    """A label rule that a linear model cannot represent exactly.

    It uses (i) an interaction between risk tolerance and horizon, (ii) a threshold on
    liquidity needs and (iii) a loss-aversion effect that is stronger for people with
    dependents. The terms are scaled so the score has a spread similar to the linear rule.
    """
    horizon_scaled = f["horizon"] / 35.0
    capacity = 3.2 * f["risk_tolerance"] * (0.4 + 1.2 * horizon_scaled)                 # interaction
    liquidity_hit = -7.2 * np.maximum(f["liquidity"] - 0.45, 0.0) - 0.4 * f["liquidity"]  # hinge
    dependents_hit = -(0.9 + 0.35 * f["dependents"]) * f["loss_aversion"] * 1.6          # interaction
    appetite = 1.0 * f["stock"] + 2.7 * f["crypto"] * f["overconf"]                      # interaction
    skill = 0.04 * f["experience"] + 0.08 * f["knowledge"] + 0.3 * f["alt"]
    leverage = -1.28 * f["dti"] ** 2
    return capacity + liquidity_hit + dependents_hit + appetite + skill + leverage


def generate(n_rows: int = 3000, seed: int = 42, label_rule: str = "linear",
             label_noise_sd: float = 0.55) -> pd.DataFrame:
    if label_rule not in {"linear", "nonlinear"}:
        raise ValueError("label_rule must be 'linear' or 'nonlinear'")
    rng = np.random.default_rng(seed)

    age = rng.integers(21, 71, size=n_rows)
    annual_income = np.clip(rng.normal(110000, 45000, size=n_rows), 25000, 300000)
    savings_rate = _clip01(rng.beta(2.5, 3.0, size=n_rows))
    emergency_fund_months = np.clip(rng.normal(6, 3, size=n_rows), 0, 24)
    debt_to_income = _clip01(rng.beta(2.0, 5.0, size=n_rows))
    dependents = rng.integers(0, 5, size=n_rows)
    investment_experience = np.clip(
        ((age - 20) * rng.uniform(0.15, 0.55, size=n_rows) + rng.normal(0, 3, size=n_rows)).round(), 0, 35)
    investment_horizon_years = np.clip(
        rng.normal(12, 7, size=n_rows) + (60 - age) * 0.08 - dependents * 0.4, 1, 35)
    market_knowledge = np.clip(1.8 + 0.22 * investment_experience + rng.normal(0, 1.2, size=n_rows), 0, 10)

    risk_tolerance = _clip01(
        0.45 + 0.02 * (investment_horizon_years - 10) + 0.03 * (market_knowledge - 5)
        - 0.018 * (debt_to_income * 10) + rng.normal(0, 0.12, size=n_rows))
    loss_aversion = _clip01(
        0.62 - 0.28 * risk_tolerance + 0.015 * dependents + 0.10 * debt_to_income + rng.normal(0, 0.08, size=n_rows))
    overconfidence = _clip01(
        0.25 + 0.04 * investment_experience + 0.06 * risk_tolerance + rng.normal(0, 0.15, size=n_rows))
    recency_bias = _clip01(rng.beta(2.2, 2.3, size=n_rows))
    liquidity_needs = _clip01(
        0.28 + 0.15 * debt_to_income + 0.08 * dependents - 0.02 * emergency_fund_months
        + rng.normal(0, 0.08, size=n_rows))
    stock_market_exposure = _clip01(
        0.30 + 0.32 * risk_tolerance + 0.03 * market_knowledge + 0.02 * investment_experience
        - 0.16 * liquidity_needs + rng.normal(0, 0.10, size=n_rows))
    crypto_exposure = _clip01(
        0.04 + 0.25 * risk_tolerance + 0.10 * overconfidence - 0.08 * loss_aversion + rng.normal(0, 0.08, size=n_rows))
    real_estate_exposure = _clip01(
        0.10 + 0.10 * (annual_income / 300000) + 0.07 * (age / 70) - 0.04 * liquidity_needs
        + rng.normal(0, 0.07, size=n_rows))
    alternative_assets = _clip01(
        0.03 + 0.12 * risk_tolerance + 0.06 * market_knowledge + rng.normal(0, 0.05, size=n_rows))
    savings = np.clip(
        annual_income * (0.30 + 1.8 * savings_rate) + investment_experience * 3000 + rng.normal(0, 25000, size=n_rows),
        2000, 1200000)
    _monthly_expenses = np.clip(  # drawn only to keep the random stream identical to the original script
        annual_income / 12 * (0.35 + 0.55 * (1 - savings_rate)) + dependents * 450 + rng.normal(0, 800, size=n_rows),
        1200, 30000)
    portfolio_diversification = _clip01(
        0.20 + 0.05 * market_knowledge + 0.15 * stock_market_exposure - 0.10 * recency_bias
        + rng.normal(0, 0.07, size=n_rows))

    f = dict(risk_tolerance=risk_tolerance, stock=stock_market_exposure, crypto=crypto_exposure,
             alt=alternative_assets, horizon=investment_horizon_years, experience=investment_experience,
             knowledge=market_knowledge, overconf=overconfidence, loss_aversion=loss_aversion,
             liquidity=liquidity_needs, dti=debt_to_income, dependents=dependents)
    core = _latent_linear(f) if label_rule == "linear" else _latent_nonlinear(f)
    latent_score = core + rng.normal(0, label_noise_sd, size=n_rows)

    lo, hi = np.quantile(latent_score, 1 / 3), np.quantile(latent_score, 2 / 3)
    risk_profile = np.where(latent_score <= lo, "Conservative", np.where(latent_score >= hi, "Aggressive", "Balanced"))

    equity_target = _clip01(0.22 + 0.42 * risk_tolerance + 0.18 * stock_market_exposure
                            - 0.12 * liquidity_needs + rng.normal(0, 0.04, size=n_rows))
    bond_target = _clip01(0.55 - 0.32 * risk_tolerance + 0.10 * loss_aversion + rng.normal(0, 0.04, size=n_rows))
    cash_target = _clip01(1 - equity_target - bond_target + rng.normal(0, 0.03, size=n_rows))
    total = equity_target + bond_target + cash_target

    return pd.DataFrame({
        "Age": age.astype(int), "Annual_Income": annual_income.round(0).astype(int),
        "Savings": savings.round(0).astype(int), "Savings_Rate": savings_rate.round(4),
        "Emergency_Fund_Months": emergency_fund_months.round(2), "Debt_to_Income": debt_to_income.round(4),
        "Dependents": dependents.astype(int), "Investment_Experience": investment_experience.astype(int),
        "Investment_Horizon_Years": investment_horizon_years.round(1), "Market_Knowledge": market_knowledge.round(2),
        "Risk_Tolerance": risk_tolerance.round(4), "Loss_Aversion": loss_aversion.round(4),
        "Overconfidence": overconfidence.round(4), "Recency_Bias": recency_bias.round(4),
        "Liquidity_Needs": liquidity_needs.round(4), "Stock_Market_Exposure": stock_market_exposure.round(4),
        "Crypto_Investment": crypto_exposure.round(4), "Real_Estate_Investment": real_estate_exposure.round(4),
        "Alternative_Assets": alternative_assets.round(4), "Portfolio_Diversification": portfolio_diversification.round(4),
        "Equity_Target_Weight": (equity_target / total).round(4), "Bond_Target_Weight": (bond_target / total).round(4),
        "Cash_Target_Weight": (cash_target / total).round(4), TARGET: risk_profile,
    })
