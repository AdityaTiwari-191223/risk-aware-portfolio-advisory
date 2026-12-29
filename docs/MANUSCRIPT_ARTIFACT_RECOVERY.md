# Manuscript-era artifact recovery

This document records the recovery of manuscript-supporting code and artifacts from the historical `main` snapshot, and distinguishes those historical materials from the corrected submission evidence now documented below.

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
The manuscript files are maintained separately from this code repository. The author and anonymised submission copies were revised outside this repository to remove the unsupported 17/25 and p = 0.045 multi-seed claim, report the separately archived corrected CRN result, and use the corrected Table 9 values derived from the committed snapshot. This repository records that alignment; it does not contain the Word manuscripts.


## Manuscript-to-repository reproducibility audit

**Reference:** the original manuscript, *Suitability-aware portfolio advisory with investor profiling, portfolio optimization and constrained reinforcement learning*. This audit documents repository support and the evidence alignment of the separate submission manuscripts.

### Reproduction map

| Manuscript item | Manuscript protocol/result | Repository support | Status |
|---|---|---|---|
| Synthetic investor data | 3,000 records; seed 42; three profiles; 20 predictor features | `src/data_generation/generate_synthetic_investor_data.py` | Generator restored; raw dataset is regenerable, not committed |
| Profiling, Table 3 | 5-fold stratified CV; 80/20 holdout; seed 42; logistic regression holdout macro-F1 0.8098 and balanced accuracy 0.8117 | `src/profiling/train_risk_model.py` | Script restored; historical output CSVs are not archived in the historical output folder |
| Feature ablation, Table 4 | Holdout macro-F1: all 0.8098; without demographic 0.8013; financial 0.7868; behavioral 0.7693; investment 0.7760 | `src/profiling/run_ablation_study.py` | Script restored; exact historical outputs need regeneration and comparison |
| Portfolio construction, Tables 5–6 | 300 balanced investors; seed 42; four allocators; band-midpoint distance is primary, target-weight distance secondary | `src/portfolio/portfolio_baselines.py` | Allocator restored; original investor-level detail CSVs are not present |
| Main RL comparison, Table 7 | 700 training episodes; 180 evaluation episodes; 24 steps; five fixed policies plus learned policy; 2.5% risk-free rate | `src/rl/rl_trading_layer.py` | Script restored; default training episodes now aligned to 700; original episode-level detail/summary CSVs are absent |
| Learned policy, Table 8 | Single trained Q-table and greedy policy choices by profile and market state | `results/rl_trading/q_table.json`; `src/rl/rl_trading_layer.py` | Saved Q-table restored; matching original decision-level log is absent |
| Historical check, Table 9 | Fixed average weights; 86 monthly observations from February 2019 to March 2026; no rebalancing | `data/historical_snapshot/monthly_asset_returns.csv` plus committed average portfolio weights | Table 9 was recalculated from the committed snapshot and weights. The archived `results/historical/summary.csv` is a separate legacy output and is not the source of the corrected manuscript values; its original input `data/raw/monthly_returns.csv` is absent. |
| Statistical tables, Tables 10–12 | Paired investor-level portfolio tests; unpaired 180-episode RL tests; paired monthly historical tests; six-month block bootstrap for Sharpe | `statistical_robustness.py` | Utility restored; original raw investor/episode/monthly inputs are not all present |
| Figures | Manuscript figures are generated from intermediate experiment outputs | `src/figures/make_publication_figures.py` | Historical generator retained; expected intermediate folders are incomplete |

### RL: corrected multi-seed result used in the submission manuscript

The submission manuscript reports the corrected common-random-numbers (CRN) experiment as its primary multi-seed RL robustness result. The experiment uses 25 training seeds and matched seed-specific simulation randomness across the compared policies. At the seed level, the outcomes are paired.

| Quantity | Corrected CRN result |
|---|---:|
| Seeds in which RL has higher mean composite reward than Black–Litterman | 16/25 (64%; no ties) |
| Mean paired reward difference (RL minus Black–Litterman) | 0.000474592 (reported as 0.000475) |
| 95% paired-bootstrap confidence interval | [0.0000661922, 0.0008687134] (reported as [0.000066, 0.000869]) |
| Paired Wilcoxon signed-rank p-value | 0.04215020 |
| Holm-adjusted Wilcoxon p-value across five baseline comparisons | 0.04215020 |

The corrected CRN result replaces the earlier unsupported multi-seed claim in the submission manuscript. The earlier claim is not retained as a current result because its original seed-level observations and analysis output were not recovered. The corrected result is not described as a reproduction of that earlier run; it is the separately archived CRN experiment.

The reward difference is small and specific to the composite reward objective. In the same CRN summary, mean cumulative return was 0.0479958 for RL versus 0.0511674 for Black–Litterman, mean annualized Sharpe was −0.0262557 versus −0.0029475, and mean turnover was approximately 0.1646 versus 0.0223. Therefore, the reward result does not establish superior investment performance.

The single-Q-table Table 7 experiment remains separate from the multi-seed CRN analysis. Do not substitute CRN statistics or annualized Sharpe values into the single-run Table 7.

### Manuscript-era reproduction runner

The single entry point below generates the synthetic dataset, runs profiling and feature ablation, evaluates the four portfolio baselines, and trains/evaluates the historical constrained-RL policy. All outputs are isolated under `results/manuscript_reproduction/`; it does not overwrite archived supplementary results or the restored `results/rl_trading/q_table.json`.

```bash
python scripts/run_manuscript_reproduction.py
```

Optional overrides are available for `--rows`, `--seed`, `--sample-size`, `--rl-sample-size`, `--episodes`, `--horizon`, and `--output-root`. Defaults are 3,000 rows, seed 42, 300 portfolio investors, 180 RL investors, 700 training episodes, and a 24-step horizon. The RL evaluation uses 180 episodes, as defined by the historical script.

The historical check requires the optional market dependency and external price retrieval. Save the exact downloaded monthly return CSV before calculating historical metrics. The statistical utility requires raw investor-, episode- and month-level inputs; seed-level CRN summaries are not substitutes.

### Remaining exact-reproduction gaps

1. Original manuscript-era 180-episode RL detail and summary CSVs are absent.
2. The original multi-seed evidence was not recovered. The submission manuscript therefore reports the separately archived corrected CRN experiment (16/25; mean paired reward difference 0.000475; 95% paired-bootstrap CI 0.000066–0.000869; Holm-adjusted Wilcoxon p = 0.0422), without claiming it reproduces the earlier run.
3. The original manuscript-era historical return-path input is not recovered. A separate 86-month snapshot (February 2019–March 2026) and average-weight file are committed under `data/historical_snapshot/` and support the corrected Table 9; these do not establish exact reproduction of the earlier raw-data pipeline.
4. Original investor-level portfolio detail and all statistical input tables are not present in the recovered output layout.
5. Historical figure-generation inputs are incomplete.
6. Passing unit tests verifies software tests, not numerical identity with the manuscript.

Until those raw observations are recovered or the historical protocols are rerun and reconciled, describe this repository as containing **restored historical code plus archived supplementary results**, not as a fully verified reproduction of every manuscript table.

### Submission manuscript alignment

The author and anonymised submission manuscripts were updated to report the corrected CRN multi-seed result above. The earlier unsupported multi-seed claim was removed from the submission text. Table 9 was also recalculated from the committed 86-month monthly asset-return snapshot and committed average portfolio weights. The legacy `results/historical/summary.csv` was left unchanged and is not represented as the source of the corrected Table 9.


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

### Historical Table 9 provenance clarification (29 December 2026)

The committed `data/historical_snapshot/monthly_asset_returns.csv` contains 86 monthly observations from February 2019 through March 2026. The corrected manuscript Table 9 was calculated from this snapshot and the committed average portfolio weights. Its reported values are:

| Profile | Best method | CAGR | Sharpe | Maximum drawdown |
|---|---|---:|---:|---:|
| Aggressive | Mean-variance | 0.1193 | 0.7709 | 0.2192 |
| Balanced | Risk parity | 0.1048 | 0.7321 | 0.1814 |
| Conservative | Risk parity | 0.0691 | 0.6702 | 0.1218 |

The archived `results/historical/summary.csv` contains a different set of values and was generated from an earlier pipeline input, `data/raw/monthly_returns.csv`, which is not present in the committed repository. That legacy file has not been overwritten. It must not be cited as the reproducible source of the corrected Table 9 values. The manuscript note specifies the committed snapshot, average weights, volatility convention and positive drawdown-magnitude convention used for the corrected table.

## Final manuscript-to-repository consistency check (29 December 2026)

The reconciled author and anonymised manuscript copies were checked against the committed files on `main`. The three evidence tracks below are intentionally separate:

### Table 7 — archived single-policy evaluation

The manuscript's Table 7 reports the saved single-policy evaluation (180 evaluation episodes): RL cumulative return 0.0535, Sharpe 0.4998, and average composite reward 0.0304. The archived Q-table is present at `results/rl_trading/q_table.json`. However, the original Table 7 episode-level detail/summary output is not present in the current repository. The Q-table is an archived model artifact, not by itself a complete episode-level result record. Therefore Table 7 is retained as the archived single-policy result, but it must not be described as fully independently regenerated from the current repository.

### Table 7A — corrected 25-seed CRN robustness result

The manuscript's Table 7A matches `results/rl/crn_corrected_per_seed.csv`, `crn_corrected_summary.csv`, and `crn_corrected_tests.csv`: 16/25 seed wins; mean paired reward difference 0.0004745919864; 95% paired-bootstrap CI [0.0000661922, 0.0008687134]; paired Wilcoxon p=0.0421502; Holm-adjusted p=0.0421502. The seed-averaged cumulative return (0.047996 vs 0.051167), Sharpe (-0.026256 vs -0.002947), and turnover (0.164631 vs 0.022306) are descriptive and do not support a claim of superior investment performance. The old 17/25 and p=0.045 claim is not the result reported by the corrected manuscript.

### Table 9 — corrected historical return-path result

The 86-row snapshot `data/historical_snapshot/monthly_asset_returns.csv` (February 2019–March 2026) and `average_weights_by_profile.csv` reproduce the corrected Table 9 values and the best-method rankings. The independently recalculated figures match `results/historical/author_supplied_best_by_profile.csv` at the manuscript's reported precision: aggressive/mean-variance (CAGR 0.1193, Sharpe 0.7709, drawdown magnitude 0.2192); balanced/risk parity (0.1048, 0.7321, 0.1814); conservative/risk parity (0.0691, 0.6702, 0.1218). Sharpe uses population standard deviation for this corrected table; drawdown is shown as a positive loss magnitude. The legacy `results/historical/summary.csv` remains a separate historical artifact and is not the source of these Table 9 values.

The snapshot metadata distinguishes the underlying price-download window (January 2019 through the exclusive April 2026 boundary) from the 86 monthly return observations (February 2019 through March 2026). This prevents the download dates from being mistaken for the return-observation dates.

**Consistency verdict:** Table 9 and Table 7A are numerically aligned with committed evidence. Table 7 is clearly distinguished as the archived single-policy result, but its original episode-level output is not fully archived for independent regeneration. Do not merge Table 7 and Table 7A, and do not claim that the CRN experiment reproduces the old single-policy result.
