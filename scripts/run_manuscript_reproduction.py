"""Run the manuscript-era synthetic experiments into an isolated output folder.

This runner preserves archived results and the restored historical Q-table.
It does not claim bit-for-bit reproduction of unavailable historical outputs.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def run_step(label: str, command: list[str]) -> None:
    print(f"\n=== {label} ===", flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the manuscript-era synthetic profiling, ablation, portfolio and RL pipeline."
    )
    parser.add_argument("--rows", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample-size", type=int, default=300, help="Investor sample size for portfolio baselines.")
    parser.add_argument("--rl-sample-size", type=int, default=180, help="Investor-cache sample size for the historical RL experiment.")
    parser.add_argument("--episodes", type=int, default=700)
    parser.add_argument("--horizon", type=int, default=24)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("results/manuscript_reproduction"),
        help="Isolated output directory; existing archived results are not overwritten.",
    )
    args = parser.parse_args()

    output_root = args.output_root
    dataset = output_root / "data" / "synthetic_investor_profiles.csv"
    metadata = output_root / "data" / "synthetic_investor_profiles_meta.json"
    profiling = output_root / "profiling"
    ablation = output_root / "ablation"
    portfolio = output_root / "portfolio"
    rl = output_root / "rl"

    py = sys.executable
    run_step(
        "Generate synthetic investor dataset",
        [
            py, "src/data_generation/generate_synthetic_investor_data.py",
            "--rows", str(args.rows), "--seed", str(args.seed),
            "--output-csv", str(dataset), "--output-meta", str(metadata),
        ],
    )
    run_step(
        "Train and evaluate profiling models",
        [
            py, "src/profiling/train_risk_model.py",
            "--dataset", str(dataset), "--output-dir", str(profiling),
        ],
    )
    run_step(
        "Run feature-group ablation",
        [
            py, "src/profiling/run_ablation_study.py",
            "--dataset", str(dataset), "--output-dir", str(ablation),
        ],
    )
    run_step(
        "Evaluate portfolio baselines",
        [
            py, "src/portfolio/portfolio_baselines.py",
            "--dataset", str(dataset), "--output-dir", str(portfolio),
            "--sample-size", str(args.sample_size), "--seed", str(args.seed),
        ],
    )
    run_step(
        "Retrain constrained RL policy (separate supplementary output)",
        [
            py, "src/rl/rl_trading_layer.py",
            "--dataset", str(dataset), "--output-dir", str(output_root / "rl_retraining"),
            "--episodes", str(args.episodes), "--horizon", str(args.horizon),
            "--seed", str(args.seed), "--sample-size", str(args.rl_sample_size),
        ],
    )
    run_step(
        "Reproduce manuscript-era RL evaluation using the archived Q-table",
        [
            py, "src/rl/rl_trading_layer.py",
            "--dataset", str(dataset), "--output-dir", str(rl),
            "--episodes", str(args.episodes), "--horizon", str(args.horizon),
            "--seed", str(args.seed), "--sample-size", str(args.rl_sample_size),
            "--q-table-input", "results/rl_trading/q_table.json",
        ],
    )
    print(f"\nCompleted manuscript-era synthetic pipeline. Outputs: {output_root}", flush=True)
    print("Historical yfinance backtest and raw-input statistical tests remain separate workflows.", flush=True)


if __name__ == "__main__":
    main()
