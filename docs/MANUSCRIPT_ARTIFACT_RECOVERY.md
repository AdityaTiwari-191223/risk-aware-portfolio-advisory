# Manuscript-era artifact recovery

This branch restores original manuscript-supporting files from the repository's historical `main` snapshot without changing the manuscript.

## Restored
- `results/rl_trading/q_table.json`: trained tabular Q-table referenced in the manuscript and demo.
- `app.py`: original Streamlit companion demo.
- `src/data_generation/generate_synthetic_investor_data.py`: manuscript-era synthetic investor generator.
- `src/portfolio/portfolio_baselines.py`: original four portfolio allocation methods and suitability calculations.
- `src/rl/rl_trading_layer.py`: original Q-learning training and 180-episode evaluation implementation.
- `src/backtest/historical_backtest.py`: historical market-data workflow.
- `statistical_robustness.py`: original standalone statistical utility.

All restored files were copied from the historical `main` branch, not rewritten to match newer experiments.

## Important reproducibility boundaries
1. The Q-table is a saved trained artifact; it is not the same thing as the full training/evaluation log.
2. The original RL script writes `q_table.json`, `rl_policy_detail.csv`, `rl_policy_summary.csv`, and `rl_policy_overall_summary.csv`. Re-running it can produce new outputs; it does not prove those new outputs are identical to the historical manuscript run.
3. The historical backtest downloads monthly adjusted prices using yfinance. Exact reproduction requires the original data snapshot (or a dated provider archive), dependency versions, and the original run configuration. A fresh download is not guaranteed to reproduce the same numbers.
4. The statistical utility requires raw per-investor, per-episode, and monthly-return CSVs. It does not generate those inputs by itself. Do not use it to claim statistical reproducibility until the inputs used for the manuscript are recovered and checksummed.
5. The publication-figure script in the historical snapshot expects intermediate output folders from the earlier pipeline. It is retained as historical source, not asserted to run against the current cleaned results layout.

## Safe reproduction order
1. Install dependencies from the current `pyproject.toml` (and install Streamlit if running the demo).
2. Generate the synthetic dataset with seed 42.
3. Run profiling, portfolio, and RL scripts using the exact manuscript configuration.
4. Preserve all generated CSV/JSON outputs as a dated run; do not overwrite the committed historical Q-table.
5. Run historical backtesting only after recording the exact yfinance data range and downloaded monthly returns.
6. Run statistical analyses only when the raw observations are available.

## Manuscript preservation
The manuscript file is intentionally not included in this code patch and must remain unchanged. Repository changes are being made to close implementation and artifact gaps relative to the manuscript, not to alter manuscript claims.
