"""Stage III: constrained Q-learning over vetted portfolio policies.

The agent never produces weights. It chooses one of five pre-built, suitability-checked
policies. With default settings this module reproduces the original study code. Options
that go beyond the original study (all off by default) are:

* ``cost_bps``            trading cost charged on turnover, in the environment itself
* ``train_with_costs``    train the agent under those costs (instead of only testing under them)
* ``switch_threshold``    only change policy if the Q-value gap exceeds this threshold
* ``cash_penalty_mode``   "all" (original code) or "excess" (cash above the band midpoint)
* ``annualization``       "legacy" (original code, effectively unannualized for 24 months) or "corrected"
* ``common_random_numbers``  every method sees identical investors, regimes and shocks
* ``risk_penalty_scale`` / ``turnover_coef`` / ``diversification_coef``  reward-weight sensitivity
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from ..portfolio.allocators import (COVARIANCE, PROFILE_BOUNDS, RISK_FREE_RATE, black_litterman_weights,
                                    group_sum, heuristic_weights, mean_variance_weights, risk_parity_weights)

REGIMES = ["bull", "sideways", "bear"]
REGIME_TRANSITION = np.array([[0.72, 0.20, 0.08], [0.22, 0.58, 0.20], [0.10, 0.28, 0.62]])
REGIME_DRIFT = {
    "bull": np.array([0.012, 0.010, 0.003, 0.008, 0.002, 0.020, 0.001]),
    "sideways": np.array([0.004, 0.003, 0.002, 0.003, 0.002, 0.005, 0.001]),
    "bear": np.array([-0.014, -0.012, 0.004, -0.010, 0.005, -0.030, 0.001]),
}
REGIME_VOL_SCALE = {"bull": 0.85, "sideways": 1.0, "bear": 1.35}
ACTION_NAMES = ["heuristic", "mean_variance", "black_litterman", "risk_parity", "defensive_shift"]
RISK_PENALTY = {"Conservative": 1.8, "Balanced": 1.1, "Aggressive": 0.7}
MOM_BINS, VOL_BINS, DD_BINS = [-0.01, 0.01], [0.04, 0.08], [0.03, 0.10]
MOM_LABELS = ["falling (< -1%)", "flat (-1% to 1%)", "rising (> 1%)"]


@dataclass(frozen=True)
class RLConfig:
    episodes: int = 700
    eval_episodes: int = 180
    horizon: int = 24
    alpha: float = 0.18
    gamma: float = 0.92
    epsilon_start: float = 0.45
    epsilon_min: float = 0.05
    sample_size: int = 180
    cost_bps: float = 0.0
    train_with_costs: bool = False
    switch_threshold: float | None = None
    cash_penalty_mode: str = "all"
    annualization: str = "legacy"
    common_random_numbers: bool = False
    risk_penalty_scale: float = 1.0
    turnover_coef: float = 0.0025
    cash_penalty_coef: float = 0.03
    diversification_coef: float = 0.01


def discretize_state(momentum: float, volatility: float, drawdown: float, profile: str) -> tuple:
    return (profile, int(np.digitize([momentum], MOM_BINS)[0]), int(np.digitize([volatility], VOL_BINS)[0]),
            int(np.digitize([drawdown], DD_BINS)[0]))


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


def regime_covariance(regime: str) -> np.ndarray:
    return COVARIANCE * REGIME_VOL_SCALE[regime]


_CHOL = {r: np.linalg.cholesky(regime_covariance(r) / 12.0) for r in REGIMES}


def simulate_return(weights, regime, rng=None, z=None) -> tuple[float, float]:
    cov = regime_covariance(regime)
    if z is None:
        asset_returns = rng.multivariate_normal(REGIME_DRIFT[regime], cov / 12.0)
    else:
        asset_returns = REGIME_DRIFT[regime] + _CHOL[regime] @ z
    return float(weights @ asset_returns), float(np.sqrt(weights @ cov @ weights) / np.sqrt(12))


def investor_actions(row: pd.Series) -> list[np.ndarray]:
    bl = black_litterman_weights(row)
    return [heuristic_weights(row), mean_variance_weights(row), bl, risk_parity_weights(row),
            defensive_shift(bl, row["Risk_Profile"])]


def prepare_investor_cache(df: pd.DataFrame, sample_size: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    if sample_size < len(df):
        parts, per = [], max(sample_size // 3, 1)
        for _, g in df.groupby("Risk_Profile"):
            parts.append(g.sample(min(len(g), per), random_state=int(rng.integers(0, 1_000_000))))
        sampled = pd.concat(parts, ignore_index=True)
    else:
        sampled = df.copy().reset_index(drop=True)
    return [{"profile": r["Risk_Profile"], "weights": investor_actions(r),
             "midpoint_cash": sum(PROFILE_BOUNDS[r["Risk_Profile"]]["cash"]) / 2} for _, r in sampled.iterrows()]


def reward_function(ret, vol, turnover, profile, weights, cfg: RLConfig, midpoint_cash: float = 0.0) -> float:
    cash = group_sum(weights, "cash")
    if cfg.cash_penalty_mode == "excess":
        cash = max(cash - midpoint_cash, 0.0)
    cash_pen = cfg.cash_penalty_coef if profile == "Aggressive" else 0.0
    div = cfg.diversification_coef * int((weights > 0.05).sum())
    return float(ret - RISK_PENALTY[profile] * cfg.risk_penalty_scale * vol - cfg.turnover_coef * turnover
                 - cash_pen * cash + div)


def _episode_script(rng, n_investors, horizon, cfg_crn: bool, seed: int, ep: int):
    """Return (investor index, regime path, shocks or None)."""
    if not cfg_crn:
        return None
    g = np.random.default_rng([seed, ep])
    idx = int(g.integers(0, n_investors))
    path, r = [], int(g.integers(0, 3))
    for _ in range(horizon):
        path.append(r)
        r = int(g.choice(3, p=REGIME_TRANSITION[r]))
    return idx, path, g.standard_normal((horizon, 7))


def train(investors: list[dict], cfg: RLConfig, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    q: dict = {}
    for ep in range(cfg.episodes):
        inv = investors[int(rng.integers(0, len(investors)))]
        profile, acts = inv["profile"], inv["weights"]
        wealth = peak = 1.0
        prev = acts[0]
        regime_idx = int(rng.integers(0, 3))
        state = discretize_state(0.0, 0.05, 0.0, profile)
        eps = max(cfg.epsilon_min, cfg.epsilon_start * (1 - ep / cfg.episodes))
        for _ in range(cfg.horizon):
            if state not in q:
                q[state] = np.zeros(len(ACTION_NAMES))
            a = int(rng.integers(0, len(ACTION_NAMES))) if rng.random() < eps else int(np.argmax(q[state]))
            w = acts[a]
            turnover = float(np.abs(w - prev).sum())
            ret, vol = simulate_return(w, REGIMES[regime_idx], rng)
            if cfg.train_with_costs:
                ret -= cfg.cost_bps / 1e4 * turnover
            wealth *= 1 + ret
            peak = max(peak, wealth)
            dd = max(0.0, 1 - wealth / peak)
            reward = reward_function(ret, vol, turnover, profile, w, cfg, inv["midpoint_cash"])
            regime_idx = int(rng.choice(3, p=REGIME_TRANSITION[regime_idx]))
            nxt = discretize_state(ret, vol, dd, profile)
            if nxt not in q:
                q[nxt] = np.zeros(len(ACTION_NAMES))
            q[state][a] += cfg.alpha * (reward + cfg.gamma * np.max(q[nxt]) - q[state][a])
            prev, state = w, nxt
    return q


def _annualize(wealth: float, horizon: int, mode: str) -> float:
    exponent = max(12 / horizon, 1) if mode == "legacy" else 12 / horizon
    return wealth ** exponent - 1


def evaluate(investors: list[dict], q: dict, cfg: RLConfig, seed: int, with_decisions: bool = False):
    """Evaluate all fixed policies and the RL policy. Returns (episode table, decision table)."""
    rng = np.random.default_rng(seed)
    records, decisions = [], []
    for method in ACTION_NAMES + ["rl_policy"]:
        if not cfg.common_random_numbers:
            pass  # legacy: one stream shared across methods, exactly as in the original script
        for ep in range(cfg.eval_episodes):
            script = _episode_script(rng, len(investors), cfg.horizon, cfg.common_random_numbers, seed, ep)
            if script is None:
                inv = investors[int(rng.integers(0, len(investors)))]
                regime_idx = int(rng.integers(0, 3)); path = None; Z = None
            else:
                inv = investors[script[0]]; path, Z = script[1], script[2]; regime_idx = path[0]
            profile, acts = inv["profile"], inv["weights"]
            wealth = peak = 1.0
            prev = acts[0]
            prev_action = None
            state = discretize_state(0.0, 0.05, 0.0, profile)
            rewards, turns, rets = [], [], []
            for t in range(cfg.horizon):
                if method == "rl_policy":
                    qv = q.get(state, np.zeros(len(ACTION_NAMES)))
                    a = int(np.argmax(qv))
                    if cfg.switch_threshold is not None and prev_action is not None and a != prev_action:
                        if qv[a] - qv[prev_action] <= cfg.switch_threshold:
                            a = prev_action
                    if with_decisions:
                        decisions.append({"profile": profile, "mom_bin": state[1], "vol_bin": state[2], "dd_bin": state[3],
                                          "action": ACTION_NAMES[a], "visited_state": state in q})
                    prev_action = a
                else:
                    a = ACTION_NAMES.index(method)
                w = acts[a]
                turnover = float(np.abs(w - prev).sum())
                if Z is None:
                    ret, vol = simulate_return(w, REGIMES[regime_idx], rng)
                else:
                    ret, vol = simulate_return(w, REGIMES[path[t]], z=Z[t])
                ret -= cfg.cost_bps / 1e4 * turnover
                wealth *= 1 + ret
                peak = max(peak, wealth)
                dd = max(0.0, 1 - wealth / peak)
                rewards.append(reward_function(ret, vol, turnover, profile, w, cfg, inv["midpoint_cash"]))
                turns.append(turnover); rets.append(ret)
                if Z is None:
                    regime_idx = int(rng.choice(3, p=REGIME_TRANSITION[regime_idx]))
                state = discretize_state(ret, vol, dd, profile)
                prev = w
            ann = _annualize(wealth, cfg.horizon, cfg.annualization)
            std = float(np.std(rets) * np.sqrt(12))
            records.append({"method": method, "profile": profile, "episode": ep, "cumulative_return": wealth - 1,
                            "annualized_return": ann, "annualized_volatility": std,
                            "sharpe": (ann - RISK_FREE_RATE) / std if std > 0 else 0.0,
                            "max_drawdown": max(0.0, 1 - wealth / peak), "avg_turnover": float(np.mean(turns)),
                            "avg_reward": float(np.mean(rewards))})
    return pd.DataFrame(records), pd.DataFrame(decisions)


def run_once(df: pd.DataFrame, cfg: RLConfig, seed: int = 42, with_decisions: bool = False):
    cache = prepare_investor_cache(df, cfg.sample_size, seed)
    q = train(cache, cfg, seed)
    detail, dec = evaluate(cache, q, cfg, seed + 7, with_decisions)
    return q, detail, dec


def overall(detail: pd.DataFrame) -> pd.DataFrame:
    cols = ["cumulative_return", "annualized_return", "annualized_volatility", "sharpe", "max_drawdown",
            "avg_turnover", "avg_reward"]
    return detail.groupby("method")[cols].mean().sort_values("avg_reward", ascending=False)


def state_coverage(q: dict, decisions: pd.DataFrame) -> dict:
    n_possible = 3 * 3 * 3 * 3
    return {"states_visited": len(q), "states_possible": n_possible,
            "decision_share_by_vol_bin": decisions["vol_bin"].value_counts(normalize=True).sort_index().round(4).to_dict(),
            "decision_share_by_mom_bin": decisions["mom_bin"].value_counts(normalize=True).sort_index().round(4).to_dict(),
            "decision_share_by_dd_bin": decisions["dd_bin"].value_counts(normalize=True).sort_index().round(4).to_dict()}


def policy_table(decisions: pd.DataFrame) -> pd.DataFrame:
    """Most-selected policy and its share, by profile and momentum bin."""
    rows = []
    for (p, m), g in decisions.groupby(["profile", "mom_bin"]):
        vc = g["action"].value_counts(normalize=True)
        rows.append({"profile": p, "momentum": MOM_LABELS[int(m)], "n_decisions": len(g),
                     "top_policy": vc.index[0], "top_share": round(float(vc.iloc[0]), 3)})
    return pd.DataFrame(rows)
