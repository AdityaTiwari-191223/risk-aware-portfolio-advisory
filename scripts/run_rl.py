"""Stage III results. Usage: python scripts/run_rl.py [variant ...]   (no args = all variants)

Main protocol: 700 training episodes, 180 evaluation episodes, 24-step horizon, 25 seeds.
Sensitivity variants use fewer seeds to keep run-time reasonable (see N_SEEDS).
"""
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

from suitability_advisor import experiments as E
from suitability_advisor.data.generator import generate
from suitability_advisor.rl import qlearning as R

OUT = Path("results/rl"); OUT.mkdir(parents=True, exist_ok=True)
BASE = R.RLConfig()
VARIANTS = {   # name: (config, n_seeds)
    "legacy_original":        (BASE, 25),
    "crn_corrected":          (replace(BASE, common_random_numbers=True, annualization="corrected"), 25),
    "cost50_eval_only":       (replace(BASE, common_random_numbers=True, annualization="corrected", cost_bps=50.0), 10),
    "cost50_retrained":       (replace(BASE, common_random_numbers=True, annualization="corrected", cost_bps=50.0, train_with_costs=True), 10),
    "cost50_retrained_thr01": (replace(BASE, common_random_numbers=True, annualization="corrected", cost_bps=50.0, train_with_costs=True, switch_threshold=0.01), 10),
    "cost50_retrained_thr03": (replace(BASE, common_random_numbers=True, annualization="corrected", cost_bps=50.0, train_with_costs=True, switch_threshold=0.03), 10),
    "risk_x0.5":              (replace(BASE, common_random_numbers=True, annualization="corrected", risk_penalty_scale=0.5), 10),
    "risk_x1.5":              (replace(BASE, common_random_numbers=True, annualization="corrected", risk_penalty_scale=1.5), 10),
    "turnover_x4":            (replace(BASE, common_random_numbers=True, annualization="corrected", turnover_coef=0.01), 10),
    "no_diversification":     (replace(BASE, common_random_numbers=True, annualization="corrected", diversification_coef=0.0), 10),
    "excess_cash_penalty":    (replace(BASE, common_random_numbers=True, annualization="corrected", cash_penalty_mode="excess"), 10),
}

if __name__ == "__main__":
    df = generate()
    # what did the Q-table learn? (single canonical run)
    q, detail, dec = R.run_once(df, BASE, seed=42, with_decisions=True)
    pd.DataFrame([R.state_coverage(q, dec)]).to_json(OUT / "state_coverage.json", orient="records", indent=2)
    R.policy_table(dec).to_csv(OUT / "policy_by_profile_momentum.csv", index=False)
    names = sys.argv[1:] or list(VARIANTS)
    for name in names:
        cfg, n = VARIANTS[name]
        ps, summ = E.rl_multi_seed(df, cfg, range(n))
        ps.to_csv(OUT / f"{name}_per_seed.csv", index=False)
        summ.to_csv(OUT / f"{name}_summary.csv")
        E.rl_seed_tests(ps).to_csv(OUT / f"{name}_tests.csv", index=False)
        print(f"== {name} ({n} seeds)\n{summ[['cumulative_return','sharpe','avg_turnover','avg_reward']].round(4).to_string()}\n", flush=True)
