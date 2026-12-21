import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


RANDOM_STATE = 42


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def clip01(values: np.ndarray) -> np.ndarray:
    return np.clip(values, 0.0, 1.0)


def sample_population(n_rows: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    age = rng.integers(21, 71, size=n_rows)
    annual_income = np.clip(rng.normal(110000, 45000, size=n_rows), 25000, 300000)
    savings_rate = clip01(rng.beta(2.5, 3.0, size=n_rows))
    emergency_fund_months = np.clip(rng.normal(6, 3, size=n_rows), 0, 24)
    debt_to_income = clip01(rng.beta(2.0, 5.0, size=n_rows))
    dependents = rng.integers(0, 5, size=n_rows)
    investment_experience = np.clip(
        ((age - 20) * rng.uniform(0.15, 0.55, size=n_rows) + rng.normal(0, 3, size=n_rows)).round(),
        0,
        35,
    )
    investment_horizon_years = np.clip(
        rng.normal(12, 7, size=n_rows) + (60 - age) * 0.08 - dependents * 0.4,
        1,
        35,
    )
    market_knowledge = np.clip(
        1.8 + 0.22 * investment_experience + rng.normal(0, 1.2, size=n_rows),
        0,
        10,
    )

    risk_tolerance = clip01(
        0.45
        + 0.02 * (investment_horizon_years - 10)
        + 0.03 * (market_knowledge - 5)
        - 0.018 * (debt_to_income * 10)
        + rng.normal(0, 0.12, size=n_rows)
    )
    loss_aversion = clip01(
        0.62
        - 0.28 * risk_tolerance
        + 0.015 * dependents
        + 0.10 * debt_to_income
        + rng.normal(0, 0.08, size=n_rows)
    )
    overconfidence = clip01(
        0.25
        + 0.04 * investment_experience
        + 0.06 * risk_tolerance
        + rng.normal(0, 0.15, size=n_rows)
    )
    recency_bias = clip01(rng.beta(2.2, 2.3, size=n_rows))
    liquidity_needs = clip01(
        0.28
        + 0.15 * debt_to_income
        + 0.08 * dependents
        - 0.02 * emergency_fund_months
        + rng.normal(0, 0.08, size=n_rows)
    )
    stock_market_exposure = clip01(
        0.30
        + 0.32 * risk_tolerance
        + 0.03 * market_knowledge
        + 0.02 * investment_experience
        - 0.16 * liquidity_needs
        + rng.normal(0, 0.10, size=n_rows)
    )
    crypto_exposure = clip01(
        0.04
        + 0.25 * risk_tolerance
        + 0.10 * overconfidence
        - 0.08 * loss_aversion
        + rng.normal(0, 0.08, size=n_rows)
    )
    real_estate_exposure = clip01(
        0.10
        + 0.10 * (annual_income / 300000)
        + 0.07 * (age / 70)
        - 0.04 * liquidity_needs
        + rng.normal(0, 0.07, size=n_rows)
    )
    alternative_assets = clip01(
        0.03
        + 0.12 * risk_tolerance
        + 0.06 * market_knowledge
        + rng.normal(0, 0.05, size=n_rows)
    )

    savings = np.clip(
        annual_income * (0.30 + 1.8 * savings_rate) + investment_experience * 3000 + rng.normal(0, 25000, size=n_rows),
        2000,
        1200000,
    )
    monthly_expenses = np.clip(
        annual_income / 12 * (0.35 + 0.55 * (1 - savings_rate))
        + dependents * 450
        + rng.normal(0, 800, size=n_rows),
        1200,
        30000,
    )
    portfolio_diversification = clip01(
        0.20
        + 0.05 * market_knowledge
        + 0.15 * stock_market_exposure
        - 0.10 * recency_bias
        + rng.normal(0, 0.07, size=n_rows)
    )

    latent_score = (
        2.4 * risk_tolerance
        + 1.2 * stock_market_exposure
        + 0.7 * crypto_exposure
        + 0.3 * alternative_assets
        + 0.05 * investment_horizon_years
        + 0.04 * investment_experience
        + 0.08 * market_knowledge
        + 0.4 * overconfidence
        - 1.6 * loss_aversion
        - 1.0 * liquidity_needs
        - 0.8 * debt_to_income
        - 0.18 * dependents
        + rng.normal(0, 0.55, size=n_rows)
    )

    conservative_threshold = np.quantile(latent_score, 1 / 3)
    aggressive_threshold = np.quantile(latent_score, 2 / 3)
    risk_profile = np.where(
        latent_score <= conservative_threshold,
        "Conservative",
        np.where(latent_score >= aggressive_threshold, "Aggressive", "Balanced"),
    )

    equity_target = clip01(
        0.22
        + 0.42 * risk_tolerance
        + 0.18 * stock_market_exposure
        - 0.12 * liquidity_needs
        + rng.normal(0, 0.04, size=n_rows)
    )
    bond_target = clip01(
        0.55
        - 0.32 * risk_tolerance
        + 0.10 * loss_aversion
        + rng.normal(0, 0.04, size=n_rows)
    )
    cash_target = clip01(1 - equity_target - bond_target + rng.normal(0, 0.03, size=n_rows))

    total = equity_target + bond_target + cash_target
    equity_target = equity_target / total
    bond_target = bond_target / total
    cash_target = cash_target / total

    df = pd.DataFrame(
        {
            "Age": age.astype(int),
            "Annual_Income": annual_income.round(0).astype(int),
            "Savings": savings.round(0).astype(int),
            "Savings_Rate": savings_rate.round(4),
            "Emergency_Fund_Months": emergency_fund_months.round(2),
            "Debt_to_Income": debt_to_income.round(4),
            "Dependents": dependents.astype(int),
            "Investment_Experience": investment_experience.astype(int),
            "Investment_Horizon_Years": investment_horizon_years.round(1),
            "Market_Knowledge": market_knowledge.round(2),
            "Risk_Tolerance": risk_tolerance.round(4),
            "Loss_Aversion": loss_aversion.round(4),
            "Overconfidence": overconfidence.round(4),
            "Recency_Bias": recency_bias.round(4),
            "Liquidity_Needs": liquidity_needs.round(4),
            "Stock_Market_Exposure": stock_market_exposure.round(4),
            "Crypto_Investment": crypto_exposure.round(4),
            "Real_Estate_Investment": real_estate_exposure.round(4),
            "Alternative_Assets": alternative_assets.round(4),
            "Portfolio_Diversification": portfolio_diversification.round(4),
            "Equity_Target_Weight": equity_target.round(4),
            "Bond_Target_Weight": bond_target.round(4),
            "Cash_Target_Weight": cash_target.round(4),
            "Risk_Profile": risk_profile,
        }
    )
    return df


def build_metadata(df: pd.DataFrame, n_rows: int, seed: int) -> dict:
    return {
        "rows": int(n_rows),
        "seed": int(seed),
        "class_distribution": df["Risk_Profile"].value_counts().to_dict(),
        "feature_groups": {
            "demographic": ["Age", "Dependents"],
            "financial": [
                "Annual_Income",
                "Savings",
                "Savings_Rate",
                "Emergency_Fund_Months",
                "Debt_to_Income",
                "Monthly proxy variables are intentionally omitted in this dataset",
            ],
            "behavioral": [
                "Risk_Tolerance",
                "Loss_Aversion",
                "Overconfidence",
                "Recency_Bias",
                "Liquidity_Needs",
            ],
            "investment": [
                "Investment_Experience",
                "Investment_Horizon_Years",
                "Market_Knowledge",
                "Stock_Market_Exposure",
                "Crypto_Investment",
                "Real_Estate_Investment",
                "Alternative_Assets",
                "Portfolio_Diversification",
            ],
        },
        "generation_notes": [
            "Risk profile is generated from a noisy latent propensity score rather than directly copied from a single feature.",
            "Classes are approximately balanced by using latent score terciles.",
            "Asset-allocation target weights are included for downstream personalized portfolio experiments.",
            "Noise is injected into both features and labels to avoid a trivially separable dataset.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a synthetic investor risk profiling dataset.")
    parser.add_argument("--rows", type=int, default=3000, help="Number of investor records to generate.")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE, help="Random seed for reproducibility.")
    parser.add_argument("--output-csv", type=Path, required=True, help="Path to write the CSV dataset.")
    parser.add_argument("--output-meta", type=Path, required=True, help="Path to write generation metadata as JSON.")
    args = parser.parse_args()

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    args.output_meta.parent.mkdir(parents=True, exist_ok=True)

    df = sample_population(args.rows, args.seed)
    df.to_csv(args.output_csv, index=False)

    metadata = build_metadata(df, args.rows, args.seed)
    with args.output_meta.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    print(f"Wrote dataset to {args.output_csv}")
    print(f"Wrote metadata to {args.output_meta}")
    print("Class distribution:")
    print(df["Risk_Profile"].value_counts().to_string())


if __name__ == "__main__":
    main()
