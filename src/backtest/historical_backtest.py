import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.portfolio.portfolio_baselines import (
    ASSETS,
    black_litterman_weights,
    heuristic_weights,
    mean_variance_weights,
    risk_parity_weights,
)


DATASET_PATH = PROJECT_ROOT / "data" / "generated" / "synthetic_investor_profiles.csv"
OUTPUT_DIR = PROJECT_ROOT / "results" / "historical_backtest"

TICKER_MAP = {
    "US_Equity": "VTI",
    "Intl_Equity": "VEA",
    "Bonds": "BND",
    "REITs": "VNQ",
    "Gold": "GLD",
    "Crypto": "BTC-USD",
    "Cash": "SHV",
}


def get_method_weights(row: pd.Series, method: str) -> np.ndarray:
    if method == "heuristic_profile":
        return heuristic_weights(row)
    if method == "mean_variance":
        return mean_variance_weights(row)
    if method == "black_litterman":
        return black_litterman_weights(row)
    if method == "risk_parity":
        return risk_parity_weights(row)
    raise ValueError(method)


def average_weights_by_profile(df: pd.DataFrame, sample_per_profile: int = 60) -> pd.DataFrame:
    methods = ["heuristic_profile", "mean_variance", "black_litterman", "risk_parity"]
    records = []
    sampled_groups = []
    for _, group in df.groupby("Risk_Profile"):
        sampled_groups.append(group.sample(min(len(group), sample_per_profile), random_state=42))
    sample_df = pd.concat(sampled_groups, ignore_index=True)

    for profile, group in sample_df.groupby("Risk_Profile"):
        for method in methods:
            weights = np.vstack([get_method_weights(row, method) for _, row in group.iterrows()]).mean(axis=0)
            weights = weights / weights.sum()
            record = {"profile": profile, "method": method}
            for asset, weight in zip(ASSETS, weights):
                record[asset] = weight
            records.append(record)
    return pd.DataFrame(records)


def download_market_data(start: str = "2019-01-01", end: str = "2026-04-01") -> pd.DataFrame:
    series = []
    for asset, ticker in TICKER_MAP.items():
        history = yf.Ticker(ticker).history(start=start, end=end, auto_adjust=True, interval="1mo")
        if history.empty:
            raise RuntimeError(f"No data returned for {ticker}")
        close = history["Close"].copy()
        close.index = close.index.tz_localize(None)
        close.name = asset
        series.append(close)
        time.sleep(1.5)

    data = pd.concat(series, axis=1).dropna()
    returns = data.pct_change().dropna()
    return returns


def backtest_portfolio(returns: pd.DataFrame, weights: np.ndarray) -> dict:
    portfolio_returns = returns.values @ weights
    growth = pd.Series((1 + portfolio_returns).cumprod(), index=returns.index)
    total_return = float(growth.iloc[-1] - 1)
    years = len(returns) / 12
    cagr = float((growth.iloc[-1] ** (1 / years)) - 1) if years > 0 else 0.0
    volatility = float(np.std(portfolio_returns) * np.sqrt(12))
    sharpe = float((np.mean(portfolio_returns) * 12 - 0.025) / volatility) if volatility > 0 else 0.0
    running_max = growth.cummax()
    drawdown = (growth / running_max) - 1
    max_drawdown = float(drawdown.min())
    return {
        "total_return": total_return,
        "cagr": cagr,
        "annualized_volatility": volatility,
        "sharpe": sharpe,
        "max_drawdown": max_drawdown,
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATASET_PATH)
    avg_weights = average_weights_by_profile(df)
    avg_weights.to_csv(OUTPUT_DIR / "average_weights_by_profile.csv", index=False)

    returns = download_market_data()
    returns.to_csv(OUTPUT_DIR / "monthly_asset_returns.csv")

    records = []
    for _, row in avg_weights.iterrows():
        weights = row[ASSETS].to_numpy(dtype=float)
        metrics = backtest_portfolio(returns[ASSETS], weights)
        metrics.update({"profile": row["profile"], "method": row["method"]})
        records.append(metrics)

    results = pd.DataFrame(records).sort_values(["profile", "sharpe"], ascending=[True, False])
    results.to_csv(OUTPUT_DIR / "historical_backtest_summary.csv", index=False)

    best = results.sort_values(["profile", "sharpe"], ascending=[True, False]).groupby("profile", as_index=False).first()
    best.to_csv(OUTPUT_DIR / "historical_backtest_best_by_profile.csv", index=False)

    with (OUTPUT_DIR / "backtest_metadata.json").open("w", encoding="utf-8") as file:
        json.dump(
            {
                "tickers": TICKER_MAP,
                "start_date": "2019-01-01",
                "end_date": "2026-04-01",
                "frequency": "monthly",
            },
            file,
            indent=2,
        )

    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
