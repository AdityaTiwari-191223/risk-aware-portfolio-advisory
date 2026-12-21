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


## Manuscript-to-repository reproducibility audit

**Reference:** the original manuscript, *Suitability-aware portfolio advisory with investor profiling, portfolio optimization and constrained reinforcement learning*. This audit documents repository support only. It does not revise, replace, or reinterpret the manuscript.

### Reproduction map

| Manuscript item | Manuscript protocol/result | Repository support | Status |
|---|---|---|---|
| Synthetic investor data | 3,000 records; seed 42; three profiles; 20 predictor features | `src/data_generation/generate_synthetic_investor_data.py` | Generator restored; raw dataset is regenerable, not committed |
| Profiling, Table 3 | 5-fold stratified CV; 80/20 holdout; seed 42; logistic regression holdout macro-F1 0.8098 and balanced accuracy 0.8117 | `src/profiling/train_risk_model.py` | Script restored; historical output CSVs are not archived in the historical output folder |
| Feature ablation, Table 4 | Holdout macro-F1: all 0.8098; without demographic 0.8013; financial 0.7868; behavioral 0.7693; investment 0.7760 | `src/profiling/run_ablation_study.py` | Script restored; exact historical outputs need regeneration and comparison |
| Portfolio construction, Tables 5–6 | 300 balanced investors; seed 42; four allocators; band-midpoint distance is primary, target-weight distance secondary | `src/portfolio/portfolio_baselines.py` | Allocator restored; original investor-level detail CSVs are not present |
| Main RL comparison, Table 7 | 700 training episodes; 180 evaluation episodes; 24 steps; five fixed policies plus learned policy; 2.5% risk-free rate | `src/rl/rl_trading_layer.py` | Script restored; default training episodes now aligned to 700; original episode-level detail/summary CSVs are absent |
| Learned policy, Table 8 | Single trained Q-table and greedy policy choices by profile and market state | `results/rl_trading/q_table.json`; `src/rl/rl_trading_layer.py` | Saved Q-table restored; matching original decision-level log is absent |
| Historical check, Table 9 | Fixed average weights; VTI, VEA, BND, VNQ, GLD, BTC-USD, SHV; monthly adjusted prices Jan 2019–Apr 2026; no rebalancing | `src/backtest/historical_backtest.py` | Workflow restored; raw monthly return snapshot and historical summary are absent; a fresh yfinance download is not guaranteed to reproduce the same values |
| Statistical tables, Tables 10–12 | Paired investor-level portfolio tests; unpaired 180-episode RL tests; paired monthly historical tests; six-month block bootstrap for Sharpe | `statistical_robustness.py` | Utility restored; original raw investor/episode/monthly inputs are not all present |
| Figures | Manuscript figures are generated from intermediate experiment outputs | `src/figures/make_publication_figures.py` | Historical generator retained; expected intermediate folders are incomplete |

### RL: manuscript analysis versus supplementary seed analysis

The manuscript's Section 5.2 describes its main RL comparison as an **unpaired** bootstrap and Mann–Whitney U test across 180 evaluation episodes. Section 6.4.1 separately reports 25 independent training runs, with 17/25 wins and nominal Wilcoxon p = 0.045.

The newer `src/suitability_advisor/rl/qlearning.py` framework contains supplementary seed-level analyses. The archived `results/rl/legacy_original_*` and `results/rl/crn_corrected_*` files both currently report 16/25 RL reward wins. The CRN version matches investors, regimes and shocks across policies and uses a corrected annualization convention. These are not interchangeable with the manuscript's 180-episode comparison.

- Do not relabel 16/25 as the manuscript's 17/25.
- Do not substitute seed-level p-values (0.0667 in the legacy archive; 0.04215 in the CRN archive) for manuscript p = 0.045.
- Do not substitute corrected CRN Sharpe values for Table 7.
- Keep CRN and transaction-cost sensitivity experiments as supplementary analyses unless the manuscript is formally revised by its authors.

The restored historical RL script's default was changed from 800 to 700 training episodes to match the manuscript. Its evaluation remains 180 episodes. This aligns the command default; it does not prove a fresh run will reproduce missing historical outputs exactly.

### Manuscript-era reproduction runner

The single entry point below generates the synthetic dataset, runs profiling and feature ablation, evaluates the four portfolio baselines, and trains/evaluates the historical constrained-RL policy. All outputs are isolated under `results/manuscript_reproduction/`; it does not overwrite archived supplementary results or the restored `results/rl_trading/q_table.json`.

```bash
python scripts/run_manuscript_reproduction.py
```

Optional overrides are available for `--rows`, `--seed`, `--sample-size`, `--rl-sample-size`, `--episodes`, `--horizon`, and `--output-root`. Defaults are 3,000 rows, seed 42, 300 portfolio investors, 180 RL investors, 700 training episodes, and a 24-step horizon. The RL evaluation uses 180 episodes, as defined by the historical script.

The historical check requires the optional market dependency and external price retrieval. Save the exact downloaded monthly return CSV before calculating historical metrics. The statistical utility requires raw investor-, episode- and month-level inputs; seed-level CRN summaries are not substitutes.

### Remaining exact-reproduction gaps

1. Original manuscript-era 180-episode RL detail and summary CSVs are absent.
2. The original 25-run seed-level observations supporting 17/25 and p = 0.045 have not been identified. The currently archived 25-seed files give 16/25 under two later configurations.
3. Original historical monthly asset returns and Table 9 raw return-path inputs are absent.
4. Original investor-level portfolio detail and all statistical input tables are not present in the recovered output layout.
5. Historical figure-generation inputs are incomplete.
6. Passing unit tests verifies software tests, not numerical identity with the manuscript.

Until those raw observations are recovered or the historical protocols are rerun and reconciled, describe this repository as containing **restored historical code plus archived supplementary results**, not as a fully verified reproduction of every manuscript table.

### Manuscript preservation

This audit is repository documentation only. The manuscript, its tables, figures, claims, and prose remain untouched.


### Verified local reproduction results (21 December 2026)

The user ran `python scripts/run_manuscript_reproduction.py` locally and then reran the portfolio experiment after the band-midpoint metric was added. The captured console output establishes:

- Profiling holdout macro-F1 = **0.8098** and balanced accuracy = **0.8117**, matching the manuscript.
- All five feature-ablation holdout macro-F1 and balanced-accuracy values match the manuscript to four decimal places.
- Portfolio Table 5 secondary target-weight-distance winners match: aggressive / mean-variance = **0.261731**; balanced / heuristic = **0.074261**; conservative / heuristic = **0.046915**.
- Portfolio Table 6 primary band-midpoint-distance winners match: aggressive / risk parity = **0.235814**; balanced / heuristic = **0.247413**; conservative / heuristic = **0.182168**.

These are observed local-run values, recorded from the console output. The generated CSV files remain in the user's local working copy unless separately committed. This verification does not establish reproduction of the missing investor-level records, RL inference tables, historical backtest, or original 25-run robustness result.


### Verified main RL comparison (21 December 2026)

After correcting the reproduction runner to use separate sample sizes (300 for portfolio construction and 180 for RL), the user reran the historical RL script with 700 training episodes, 180 evaluation episodes, 24 steps, seed 42, and an RL investor sample of 180. The five fixed-policy baselines reproduce the manuscript's Table 7 values to four decimal places:

| Method | Manuscript cumulative return | Reproduction | Manuscript Sharpe | Reproduction | Manuscript average reward | Reproduction |
|---|---:|---:|---:|---:|---:|---:|
| Black-Litterman | 0.0477 | 0.047743 | 0.3756 | 0.375551 | 0.0297 | 0.029730 |
| Mean-variance | 0.0644 | 0.064433 | 0.5673 | 0.567308 | 0.0272 | 0.027174 |
| Defensive shift | 0.0416 | 0.041627 | 0.2991 | 0.299146 | 0.0263 | 0.026311 |
| Risk parity | 0.0477 | 0.047662 | 0.3384 | 0.338351 | 0.0246 | 0.024581 |
| Heuristic | 0.0490 | 0.049030 | 0.3189 | 0.318921 | 0.0163 | 0.016265 |

The learned RL policy is close but not numerically identical: manuscript cumulative return 0.0535 versus 0.053661; Sharpe 0.4998 versus 0.486287; average reward 0.0304 versus 0.030169. This isolates the remaining Table 7 discrepancy to the learned policy output; it does not establish bit-for-bit reproduction. The original episode-level observations and original trained Q-table provenance are still unavailable, so the manuscript's statistical inference cannot be independently reconstructed from this run.


### Saved Q-table provenance check (21 December 2026)

The restored `results/rl_trading/q_table.json` was checked across the available `main`, `research-reproducibility-upgrade`, and `submission/manuscript-artifact-recovery` branches. Its content is identical across those refs (blob SHA `8b02a61067db24f2e81182c8dc935fc6a7e84309`). The file contains **38 state entries**. The original manuscript's discussion of Table 8 states that only **38 of 81 possible states** were visited during training. This is a meaningful consistency check supporting the saved Q-table as the intended historical artifact, but it does not establish its exact training-run provenance or prove that it generated the Table 7 learned-policy metrics. The Q-table's embedded greedy action choices also cannot by themselves reproduce Table 8's decision-frequency percentages; those require the evaluation trajectory/state visitation counts.
