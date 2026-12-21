import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.portfolio.portfolio_baselines import (
    COVARIANCE,
    RISK_FREE_RATE,
    black_litterman_weights,
    group_sum,
    heuristic_weights,
    mean_variance_weights,
    risk_parity_weights,
)

REGIMES = ["bull", "sideways", "bear"]
REGIME_TRANSITION = np.array(
    [
        [0.72, 0.20, 0.08],
        [0.22, 0.58, 0.20],
        [0.10, 0.28, 0.62],
    ]
)
REGIME_DRIFT = {
    "bull": np.array([0.012, 0.010, 0.003, 0.008, 0.002, 0.020, 0.001]),
    "sideways": np.array([0.004, 0.003, 0.002, 0.003, 0.002, 0.005, 0.001]),
    "bear": np.array([-0.014, -0.012, 0.004, -0.010, 0.005, -0.030, 0.001]),
}
ACTION_NAMES = ["heuristic", "mean_variance", "black_litterman", "risk_parity", "defensive_shift"]


def discretize_state(momentum: float, volatility: float, drawdown: float, profile: str) -> tuple:
    mom_bin = np.digitize([momentum], bins=[-0.01, 0.01])[0]
    vol_bin = np.digitize([volatility], bins=[0.04, 0.08])[0]
    dd_bin = np.digitize([drawdown], bins=[0.03, 0.10])[0]
    return profile, int(mom_bin), int(vol_bin), int(dd_bin)


def defensive_shift(weights: np.ndarray, profile: str) -> np.ndarray:
    shifted = weights.copy()
    shift = 0.08 if profile == "Aggressive" else 0.12 if profile == "Balanced" else 0.18
    reduction = min(shifted[0] * 0.6 + shifted[1] * 0.4, shift)
    shifted[0] = max(shifted[0] - reduction * 0.6, 0.0)
    shifted[1] = max(shifted[1] - reduction * 0.4, 0.0)
    shifted[2] += reduction * 0.55
    shifted[6] += reduction * 0.45
    shifted = np.clip(shifted, 0.0, 1.0)
    return shifted / shifted.sum()


def choose_action(q_table: dict, state: tuple, epsilon: float, rng: np.random.Generator) -> int:
    if state not in q_table:
        q_table[state] = np.zeros(len(ACTION_NAMES), dtype=float)
    if rng.random() < epsilon:
        return int(rng.integers(0, len(ACTION_NAMES)))
    return int(np.argmax(q_table[state]))


def regime_covariance(regime: str) -> np.ndarray:
    scale = 0.85 if regime == "bull" else 1.35 if regime == "bear" else 1.0
    return COVARIANCE * scale


def simulate_return(weights: np.ndarray, regime: str, rng: np.random.Generator) -> tuple[float, float]:
    cov = regime_covariance(regime)
    asset_returns = rng.multivariate_normal(REGIME_DRIFT[regime], cov / 12.0)
    portfolio_return = float(weights @ asset_returns)
    realized_vol = float(np.sqrt(weights @ cov @ weights) / np.sqrt(12))
    return portfolio_return, realized_vol


def investor_actions(row: pd.Series) -> list[np.ndarray]:
    heuristic = heuristic_weights(row)
    mv = mean_variance_weights(row)
    bl = black_litterman_weights(row)
    rp = risk_parity_weights(row)
    defensive = defensive_shift(bl, row["Risk_Profile"])
    return [heuristic, mv, bl, rp, defensive]


def prepare_investor_cache(df: pd.DataFrame, sample_size: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    if sample_size < len(df):
        sampled_groups = []
        per_profile = max(sample_size // 3, 1)
        for _, group in df.groupby("Risk_Profile"):
            sampled_groups.append(group.sample(min(len(group), per_profile), random_state=int(rng.integers(0, 1_000_000))))
        sampled = pd.concat(sampled_groups, ignore_index=True)
    else:
        sampled = df.copy().reset_index(drop=True)

    cache = []
    for _, row in sampled.iterrows():
        cache.append({"profile": row["Risk_Profile"], "weights": investor_actions(row)})
    return cache


def reward_function(portfolio_return: float, realized_vol: float, turnover: float, profile: str, weights: np.ndarray) -> float:
    risk_penalty = {"Conservative": 1.8, "Balanced": 1.1, "Aggressive": 0.7}[profile]
    cash_penalty = 0.03 if profile == "Aggressive" else 0.0
    diversification_bonus = 0.01 * len(np.where(weights > 0.05)[0])
    reward = portfolio_return - risk_penalty * realized_vol - 0.0025 * turnover - cash_penalty * group_sum(weights, "cash")
    return float(reward + diversification_bonus)


def train_q_learning(investor_cache: list[dict], episodes: int, horizon: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    q_table: dict = {}
    alpha = 0.18
    gamma = 0.92

    for episode in range(episodes):
        investor = investor_cache[int(rng.integers(0, len(investor_cache)))]
        profile = investor["profile"]
        action_weights = investor["weights"]
        wealth = 1.0
        peak = 1.0
        previous_weights = action_weights[0]
        regime_idx = int(rng.integers(0, len(REGIMES)))
        regime = REGIMES[regime_idx]
        state = discretize_state(0.0, 0.05, 0.0, profile)
        epsilon = max(0.05, 0.45 * (1 - episode / episodes))

        for _ in range(horizon):
            action = choose_action(q_table, state, epsilon, rng)
            weights = action_weights[action]
            turnover = float(np.abs(weights - previous_weights).sum())
            realized_return, realized_vol = simulate_return(weights, regime, rng)
            wealth *= 1 + realized_return
            peak = max(peak, wealth)
            drawdown = max(0.0, 1 - wealth / peak)
            reward = reward_function(realized_return, realized_vol, turnover, profile, weights)
            regime_idx = int(rng.choice(np.arange(len(REGIMES)), p=REGIME_TRANSITION[regime_idx]))
            regime = REGIMES[regime_idx]
            next_state = discretize_state(realized_return, realized_vol, drawdown, profile)
            if next_state not in q_table:
                q_table[next_state] = np.zeros(len(ACTION_NAMES), dtype=float)
            q_table[state][action] = q_table[state][action] + alpha * (reward + gamma * np.max(q_table[next_state]) - q_table[state][action])
            previous_weights = weights
            state = next_state

    return {str(key): value.tolist() for key, value in q_table.items()}


def parse_state_key(key: str) -> tuple:
    profile, mom, vol, dd = key.strip("()").replace("'", "").split(", ")
    return profile, int(mom), int(vol), int(dd)


def evaluate_policy(investor_cache: list[dict], q_table_raw: dict, episodes: int, horizon: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    q_table = {parse_state_key(key): np.array(value) for key, value in q_table_raw.items()}
    methods = ACTION_NAMES + ["rl_policy"]
    results = []

    for method in methods:
        episode_records = []
        for episode in range(episodes):
            investor = investor_cache[int(rng.integers(0, len(investor_cache)))]
            profile = investor["profile"]
            candidate_weights = investor["weights"]
            wealth = 1.0
            peak = 1.0
            previous_weights = candidate_weights[0]
            regime_idx = int(rng.integers(0, len(REGIMES)))
            regime = REGIMES[regime_idx]
            state = discretize_state(0.0, 0.05, 0.0, profile)
            rewards = []
            turnovers = []
            returns = []

            for _ in range(horizon):
                action = int(np.argmax(q_table.get(state, np.zeros(len(ACTION_NAMES))))) if method == "rl_policy" else ACTION_NAMES.index(method)
                weights = candidate_weights[action]
                turnover = float(np.abs(weights - previous_weights).sum())
                realized_return, realized_vol = simulate_return(weights, regime, rng)
                wealth *= 1 + realized_return
                peak = max(peak, wealth)
                drawdown = max(0.0, 1 - wealth / peak)
                reward = reward_function(realized_return, realized_vol, turnover, profile, weights)
                rewards.append(reward)
                turnovers.append(turnover)
                returns.append(realized_return)
                regime_idx = int(rng.choice(np.arange(len(REGIMES)), p=REGIME_TRANSITION[regime_idx]))
                regime = REGIMES[regime_idx]
                state = discretize_state(realized_return, realized_vol, drawdown, profile)
                previous_weights = weights

            annualized_return = (wealth ** max(12 / horizon, 1)) - 1
            realized_std = np.std(returns) * np.sqrt(12)
            sharpe = (annualized_return - RISK_FREE_RATE) / realized_std if realized_std > 0 else 0.0
            max_drawdown = max(0.0, 1 - wealth / peak)
            episode_records.append({
                "method": method,
                "profile": profile,
                "episode": episode,
                "cumulative_return": wealth - 1,
                "annualized_return": annualized_return,
                "annualized_volatility": realized_std,
                "sharpe": sharpe,
                "max_drawdown": max_drawdown,
                "avg_turnover": float(np.mean(turnovers)),
                "avg_reward": float(np.mean(rewards)),
            })

        results.append(pd.DataFrame(episode_records))

    combined = pd.concat(results, ignore_index=True)
    summary = combined.groupby(["method", "profile"])[["cumulative_return", "annualized_return", "annualized_volatility", "sharpe", "max_drawdown", "avg_turnover", "avg_reward"]].mean().reset_index()
    return combined, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate a profile-aware RL trading layer.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=700)
    parser.add_argument("--horizon", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample-size", type=int, default=180)
    parser.add_argument(
        "--q-table-input", type=Path, default=None,
        help="Evaluate an existing saved Q-table instead of training a new policy.",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.dataset)
    investor_cache = prepare_investor_cache(df, sample_size=args.sample_size, seed=args.seed)
    if args.q_table_input is None:
        q_table = train_q_learning(investor_cache, episodes=args.episodes, horizon=args.horizon, seed=args.seed)
        with (args.output_dir / "q_table.json").open("w", encoding="utf-8") as file:
            json.dump(q_table, file, indent=2)
        policy_source = "freshly_trained"
    else:
        with args.q_table_input.open("r", encoding="utf-8") as file:
            q_table = json.load(file)
        policy_source = f"saved_q_table:{args.q_table_input.as_posix()}"
    detail_df, summary_df = evaluate_policy(investor_cache, q_table, episodes=180, horizon=args.horizon, seed=args.seed + 7)
    detail_df.to_csv(args.output_dir / "rl_policy_detail.csv", index=False)
    summary_df.to_csv(args.output_dir / "rl_policy_summary.csv", index=False)
    overall_summary = summary_df.groupby("method")[["cumulative_return", "annualized_return", "annualized_volatility", "sharpe", "max_drawdown", "avg_turnover", "avg_reward"]].mean().reset_index().sort_values("avg_reward", ascending=False)
    overall_summary.to_csv(args.output_dir / "rl_policy_overall_summary.csv", index=False)
    (args.output_dir / "policy_source.txt").write_text(policy_source + "\\n", encoding="utf-8")
    print(f"Policy source: {policy_source}")
    print("RL policy summary by profile:")
    print(summary_df.to_string(index=False))
    print("\nRL policy overall summary:")
    print(overall_summary.to_string(index=False))


if __name__ == "__main__":
    main()
