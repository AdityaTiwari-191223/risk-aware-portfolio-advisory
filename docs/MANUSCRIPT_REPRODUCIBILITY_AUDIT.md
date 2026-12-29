# Manuscript-to-Code Reproducibility Audit

> **Supersession note (29 December 2026):** This file preserves earlier audit history, including the now-superseded investigation of the manuscript's original 17/25 and p=0.045 claim. For the current corrected submission evidence, use the final three-way distinction in [Manuscript artifact recovery](MANUSCRIPT_ARTIFACT_RECOVERY.md): Table 7 is the archived single-policy evaluation; Table 7A is the corrected 25-seed CRN result; Table 9 is the fixed-weight historical result recalculated from the committed 86-month snapshot and average weights. The original 17/25 and p=0.045 figures are not current verified results.


**Scope:** Audit of the supplied manuscript against code and archived result artifacts present on `main`. The original manuscript was preserved byte-for-byte. A separately corrected and cross-checked working copy was prepared on 28 December 2026 (see Section 13).

**Overall assessment: PARTIAL REPRODUCIBILITY WITH MATERIAL DISCREPANCIES.** The repository contains more archived experiment outputs than a prior audit recorded. However, archived CSVs are not the same as independent regeneration from original raw inputs and protocols.

## 1. Title and authorship

The manuscript title is:

> Suitability-aware portfolio advisory with investor profiling, portfolio optimization and constrained reinforcement learning

`CITATION.cff` is aligned to this title. The author names and order supplied by the authors are Aditya Tiwari and Vedant Mohan Karare; the citation metadata reflects them.

## 2. Experiments with archived outputs and/or execution evidence

### Investor profiling and ablation

The manuscript reproduction run completed with holdout macro-F1 0.8098 and balanced accuracy 0.8117. The archived `results/SUMMARY.md` also contains model comparison, holdout interval/repeated-split and ablation tables. The executed ablation outputs were:
- All features: macro-F1 0.8098; balanced accuracy 0.8117.
- Without demographic: 0.8013; 0.8017.
- Without financial: 0.7868; 0.7883.
- Without investment: 0.7760; 0.7750.
- Without behavioral: 0.7693; 0.7700.

**Assessment:** Core synthetic profiling and ablation pipeline reproduced. Additional archived robustness tables exist; exact figure/table-by-table manuscript reconciliation remains outstanding.

### Portfolio allocation and inference

Archived outputs include `results/portfolio/portfolio_summary.csv` and `portfolio_tests.csv`. The executed 300-investor synthetic run produced these winners:

| Profile | Target-weight distance | Allocation-band midpoint distance |
|---|---|---|
| Aggressive | Mean-variance | Risk parity |
| Balanced | Heuristic | Heuristic |
| Conservative | Heuristic | Heuristic |

The stored CSVs include investor-level statistical comparison summaries. The full original row-level observations are not bundled in those summary files.

**Assessment:** Synthetic portfolio results reproduced in the completed run; archived statistical summaries exist. Exact raw-observation regeneration and full manuscript table reconciliation remain to be confirmed.

### Reinforcement learning: archived Q-table evaluation and seed-level experiments

The repository contains `results/rl/legacy_original_per_seed.csv`, `legacy_original_summary.csv`, and `legacy_original_tests.csv`, plus corresponding `crn_corrected_*.csv` files. `scripts/run_rl.py` documents a 25-seed main protocol (700 training episodes, 180 evaluation episodes, 24-step horizon).

The code in `src/suitability_advisor/experiments.py` defines the RL win count in `rl_seed_tests()` using `piv.idxmax(axis=1)`, where `piv` is explicitly built from the **avg_reward** column. It does not count cumulative-return wins.

A direct check of the archived test CSVs gives:
- Legacy-original: `rl_first_seeds=16`, `n_seeds=25` (wins are based on mean episode reward).
- CRN-corrected: `rl_first_seeds=16`, `n_seeds=25` (same definition).
- Separately, if one counts **cumulative-return** wins against Black-Litterman from the per-seed CSV, the legacy-original file gives 9/25 and the CRN-corrected file gives 0/25. This is a different metric and must not be confused with the code's `rl_first_seeds` field.

The archived paired-test CSVs report:
- Legacy-original RL vs Black-Litterman: mean average-reward difference 0.00047595; Wilcoxon p=0.06670.
- CRN-corrected RL vs Black-Litterman: mean average-reward difference 0.00047459; Wilcoxon p=0.04215.

The manuscript's stated 17/25 count and p=0.045 do not exactly match these archived seed-level results. The manuscript separately describes an unpaired comparison across 180 evaluation episodes. The original 25-run per-seed observations and original 180-episode detail file tied to the manuscript's statistical claim have not yet been identified. Do not substitute one run or test for another.

**Table 7 single-policy evidence:** The archived Q-table is present at `results/rl_trading/q_table.json` and contains 38 state entries, consistent with the manuscript's stated 38 visited states. A prior author-supplied diagnostic reported a comparison with the original ZIP copy, but the original episode-level detail/summary output is not committed and the current repository does not independently regenerate the manuscript's exact learned-policy row (0.0535 cumulative return, 0.4998 Sharpe, 0.0304 average reward). A later reproduction run produced 0.053661 / 0.486287 / 0.030169 for the learned policy, which is close but not identical; the five fixed-policy baselines reproduce to four decimal places. Therefore Table 7 remains an archived single-policy result with partial supporting evidence, not a fully independently regenerated result.

**Assessment:** Keep Table 7 separate from the corrected 25-seed CRN experiment. The original 17/25 and p=0.045 claim is not supported by the archived 25-seed files and is not reported as the current multi-seed result.

### RL policy decisions and sensitivity

`results/rl/policy_by_profile_momentum.csv` contains 9 profile-by-momentum decision groups, including decision counts and top-policy shares. Sensitivity outputs also exist for transaction costs, risk penalty, turnover, diversification and excess-cash penalty. For example, `cost50_retrained_tests.csv` records 10 seeds, not the 25-seed main protocol.

**Assessment:** Archived decision and sensitivity summaries exist. Sensitivity runs use smaller seed counts and must not be represented as the 25-seed primary experiment. Reproduction from scratch and exact comparison to each manuscript claim remain outstanding.

### Historical market experiment

Archived files `results/historical/summary.csv` and `results/historical/tests.csv` exist. The summary contains 12 profile/method rows and reports 86 monthly observations. The downloader script documents seven instruments (VTI, VEA, BND, VNQ, GLD, BTC-USD, SHV), monthly adjusted prices, January 2019 through April 2026, and writes raw returns to `data/raw/monthly_returns.csv`.

The raw monthly-return input and average-weight matrix were subsequently supplied and committed (see Section 8). The original historical summary/test CSVs remain archived; the return-path summary metrics have been independently recalculated under the archived convention, while the full statistical test procedure remains to be independently checked.

**Assessment:** Historical summary and statistical outputs are archived; raw market input is absent, so the exact historical run is not independently reproducible from the repository alone.

## 3. Key discrepancies and unresolved evidence

| Item | Evidence in repository | Assessment |
|---|---|---|
| Synthetic profiling / ablation | Reproduction execution and archived tables | Reproduced |
| Synthetic portfolio allocation | Reproduction execution and archived summaries/tests | Reproduced at summary level |
| Table 7 archived Q-table metrics | Original ZIP and GitHub Q-tables reported byte-identical; both evaluate to 0.0535 / 0.4998 / 0.0304 | Exact rounded Table 7 RL row reproduced from archived policy |
| 25-seed RL win-count claim | Code defines wins by avg_reward; both archived tests report 16/25. Cumulative-return wins are 9/25 (legacy) and 0/25 (CRN) | Manuscript's 17/25 remains unmatched |
| RL paired significance claim | Archived avg_reward Wilcoxon p-values 0.06670 (legacy) and 0.04215 (CRN-corrected) vs Black-Litterman | Manuscript's p=0.045 is close to, but not identical with, CRN result; mapping unresolved |
| RL decision policy | Profile/momentum policy summary exists | Archived summary available; full decision trace not audited |
| RL sensitivity | Multiple 10-seed CSV sets exist | Archived sensitivity evidence; not full 25-seed reproduction |
| Historical performance | 86-month raw monthly-return snapshot and weights are committed; five summary metrics independently recalculate under the archived convention | Return-path metrics reproduced; statistical test table and ddof convention still need reconciliation |
| Historical statistical tests | Historical test CSV and raw return/weight snapshots exist | Test table has not yet been independently recalculated from its full underlying procedure |
| All publication figures/tables | Several archived outputs exist; full figure-by-figure comparison incomplete | Not fully audited |

## 4. Reproduction and evidence limitations

1. Archived result CSVs are evidence that outputs were saved, not proof that they were generated by the exact manuscript version or protocol.
2. The raw historical monthly-return input is not included in the repository. (See Section 8 for the later-supplied snapshot and its independent metric reconciliation.)
3. The RL per-seed files contain two different 25-seed experiment variants. Their different outcomes must remain distinct.
4. The manuscript's reported RL win count and significance claim need a precise mapping to a specific archived run and metric; current evidence does not establish that mapping.
5. Statistical test outputs should be recalculated from the underlying per-seed/per-investor/per-month observations when available. Summary CSVs alone are insufficient for a full independent audit.
6. No missing result has been fabricated, and the manuscript has not been edited.

## 5. Reproduction commands

```bash
python scripts/run_manuscript_reproduction.py
python -m pytest -q
python scripts/run_rl.py legacy_original crn_corrected
python scripts/download_monthly_returns.py
```

The RL command writes the 25-seed main-variant outputs under `results/rl/`. The historical downloader requires network access and retrieves current provider data; a fresh download may differ from the original historical snapshot.

## 6. Final conclusion

The repository supports execution of the core synthetic profiling, ablation and portfolio workflows; contains archived 25-seed RL and sensitivity outputs; contains an archived Q-table that reproduces the manuscript's Table 7 RL row at the reported precision; and contains archived 86-month historical summary and statistical outputs. The manuscript's separate 17/25 RL win-count and p=0.045 significance claims remain unverified against the archived seed-level runs. The historical raw input and weights have been supplied and committed (see Section 8), and the five historical summary metrics reproduce under the archived population-standard-deviation convention. The historical statistical test table and the code's ddof convention still require reconciliation.

**Do not claim full scientific reproducibility until the manuscript-era RL training/statistical protocol is traced, the historical test table is independently recalculated, and the full publication tables/figures are reconciled.**


## 7. Additional author-supplied artifacts inspected (22 December 2026)

The following files were supplied separately for this audit. They are not currently part of the repository tree, so their inspection does not make them available to a clean repository checkout.

### Synthetic investor data

- `synthetic_investor_profiles.csv` contains 3,000 rows and 24 columns, with 1,000 observations in each of the Conservative, Balanced and Aggressive classes.
- Its companion `synthetic_investor_profiles_metadata.json` records seed 42, the feature groups, and the stated noisy latent-score/tercile generation approach.
- The CSV schema includes the 20 investor features, three target allocation weights, and `Risk_Profile`. This is consistent with the previously described synthetic profiling input at the schema and class-count level.

Two other supplied files are distinct datasets, not interchangeable copies of that 3,000-row file:
- `user_data.csv`: 1,000 rows, 15 columns; class counts are Balanced 520, Conservative 438, Aggressive 42.
- `user_risk_profiling_data.csv`: 1,000 rows, 11 columns; class counts are Conservative 351, Aggressive 332, Balanced 317.

Their different schemas and label distributions mean they must not be silently substituted for the 3,000-row synthetic experiment. Their provenance and intended experimental roles are not established by the files inspected.

### Supplied RL artifacts

- `q_table.json` contains 38 state entries, consistent with the archived Q-table state-count description. This is a structural consistency check, not proof of the training run's provenance.
- `rl_policy_detail.csv` contains 1,080 rows: 180 evaluation episodes for each of six methods.
- `rl_policy_overall_summary.csv` contains six method-level rows, and `rl_policy_summary.csv` contains 18 method/profile rows.

The supplied overall summary does **not** equal the arithmetic mean of the supplied episode-detail rows. For the RL policy, for example, the overall summary reports cumulative return 0.053479, Sharpe 0.499815 and average reward 0.030407, while the arithmetic means across the 180 `rl_policy` detail rows are 0.052442, 0.477370 and 0.030453, respectively. The discrepancy also occurs for the other methods. This may reflect a different aggregation definition or a different run; the supplied files do not identify which. Therefore the detail and summary files cannot currently be treated as one internally reconciled result set.

The uploaded `historical-backtest-summary.csv` contains 12 profile/method rows, consistent in row count with the repository's archived historical summary. It is a summary rather than the raw return matrix; the raw input and weights were supplied separately and are documented in Section 8.

### Consequence for reproducibility claims

These additional files strengthen the evidence inventory and confirm that several artifacts exist, but they do not resolve the key RL mapping issue or supply the missing historical monthly-return input. Before combining the RL detail and summary, the authors should identify the exact run ID, metric aggregation formula, and evaluation protocol for each file. The manuscript remains unchanged.


## 8. Historical input and weight artifacts supplied and committed (22 December 2026)

The authors supplied the raw monthly-return matrix, profile/method average-weight matrix, historical summary, best-method-by-profile table, and backtest metadata. All five files have since been committed to the public repository:

- `data/historical_snapshot/monthly_asset_returns.csv`
- `data/historical_snapshot/average_weights_by_profile.csv`
- `data/historical_snapshot/backtest_metadata.json`
- `results/historical/author_supplied_summary.csv`
- `results/historical/author_supplied_best_by_profile.csv`

### Input checks

- The monthly return matrix contains 86 observations, seven asset columns, dated 2019-02-01 through 2026-03-01, with no missing values.
- Metadata identifies VTI, VEA, BND, VNQ, GLD, BTC-USD and SHV, monthly frequency, and a stated 2019-01-01 to 2026-04-01 download window. The CSV uses the corresponding descriptive asset names.
- The average-weight file contains 12 profile/method rows (three profiles × four methods); each seven-asset weight vector sums to 1.0.
- The supplied historical summary contains 12 profile/method rows. The best-method table selects the highest-Sharpe method for each profile in that summary.

### Independent calculation from the supplied returns and weights

The supplied monthly returns and weights were independently combined to form each of the 12 fixed-weight return paths. Recalculation using the exact summary conventions reproduces all five supplied summary metrics:

- Terminal compounded total return: maximum absolute difference (8.9\times10^{-15}).
- CAGR: maximum absolute difference (5.9\times10^{-16}).
- Annualized volatility: maximum absolute difference (1.4\times10^{-16}).
- Sharpe ratio: maximum absolute difference (3.3\times10^{-15}), using the repository's 2.5% annual risk-free rate.
- Maximum drawdown: maximum absolute difference (5.0\times10^{-16}), represented as a negative drawdown in the supplied summary.

The volatility reconciliation is important: the supplied summary uses the population standard deviation of monthly returns (`ddof=0`), while the current repository function `path_stats()` uses the sample standard deviation (`ddof=1`). This explains the earlier apparent volatility and Sharpe mismatch. The raw input and weights reproduce the supplied summary exactly when the summary's population-standard-deviation convention is applied. The current implementation's sample-standard-deviation convention therefore remains a code-to-archived-summary discrepancy; it has not been silently changed.

**Revised assessment:** The historical return paths and all five supplied summary statistics are independently reproduced from the committed data and weights when the archived calculation convention is used. The historical raw-input availability limitation is resolved. The historical statistical test table has not yet been independently recalculated from its full underlying procedure, and the code's `ddof=1` convention should be reconciled with the archived `ddof=0` convention before describing the current script as an exact reproduction. No manuscript changes had been made at the time of this earlier sensitivity audit; see Section 13 for the later corrected copy.


## 9. RL seed-level reconciliation and CI status (22 December 2026)

The archived seed-level evidence was rechecked against the manuscript's separate claims:

| Evidence set | RL reward wins across 25 seeds | Paired Wilcoxon vs Black–Litterman | Interpretation |
|---|---:|---:|---|
| `results/rl/legacy_original_*` | 16/25 | 0.0667016 | Legacy random-stream protocol; not the manuscript's reported 17/25 and 0.045 |
| `results/rl/crn_corrected_*` | 16/25 | 0.0421502 | Common-random-numbers protocol; supplementary corrected analysis, not a replacement for manuscript-era unpaired 180-episode test |

Both seed-level files count a win by comparing each seed's mean episode reward across policies. They do not count cumulative-return wins. In the legacy archive, RL beats Black–Litterman on cumulative return in 9/25 seeds; in the CRN archive it does so in 0/25. This confirms that the reported win count depends on the metric and protocol and must be named explicitly.

The manuscript separately reports 17/25 wins and nominal Wilcoxon p = 0.045 for 25 independent runs, while its Section 5.2 describes an unpaired comparison across 180 evaluation episodes. Neither archived seed-level set reproduces the 17/25 claim, and the seed-level p-values must not be substituted for the manuscript's episode-level test. The original 25-run per-seed observations and original 180-episode detail file tied to the manuscript run have not been identified. The supplied episode-detail and overall-summary files also fail to reconcile arithmetically, as documented in Section 7.

**RL conclusion:** the manuscript's exact 17/25 and p = 0.045 claim remains unverified from currently archived evidence. Do not change it to 16/25, do not select whichever later protocol gives a more favourable p-value, and do not invent or tune runs to force agreement. At the time of this earlier audit entry, the manuscript had not yet been corrected; see Section 13 for the subsequent separate corrected copy.

### Continuous integration

GitHub Actions run [51085791563](https://github.com/AdityaTiwari-191223/risk-aware-portfolio-advisory/actions/runs/51085791563), triggered by commit `167616d418e8fbe98c23bbb104edf34ebd787535`, completed successfully. This verifies the configured CI test workflow for that commit; it does not establish numerical reproduction of every manuscript result.

## 10. Cost-50 sensitivity evidence (24 December 2026)

Five author-supplied cost-50 sensitivity artifacts have been archived under `results/rl/sensitivity/cost50/`: evaluation-only per-seed results, summary and tests, plus retrained per-seed results and summary. These are supplementary 10-seed sensitivity experiments; they are not the manuscript's main 25-seed experiment and must not be substituted for it.

| Cost-50 protocol | RL mean average reward | Black–Litterman mean average reward | RL minus BL | RL seed wins | Additional evidence |
|---|---:|---:|---:|---:|---|
| Evaluation-only | 0.0285152 | 0.0294423 | -0.0009271 | 2/10 | Supplied paired test: Wilcoxon p = 0.083984; bootstrap 95% interval [-0.0015912, -0.0001353] |
| Retrained | 0.0298655 | 0.0294423 | +0.0004231 | 6/10 | No retrained inferential-test file was supplied; no p-value is asserted |

For evaluation-only, mean cumulative return is 0.02354 for RL and 0.04772 for Black–Litterman; mean Sharpe is -0.21008 and -0.02958, respectively. For retrained, mean cumulative return is 0.03085 and 0.04772, respectively; mean Sharpe is -0.16025 and -0.02958, respectively. Thus, in both variants RL's mean cumulative return and mean Sharpe are below the Black–Litterman baseline in this sensitivity setting.

The supplied evaluation-only and retrained summaries share the same baseline-method summary values, while RL values differ. This is consistent with a change to the RL policy/training condition, but the artifacts alone do not fully specify the operational difference. The two variants are therefore retained separately and not pooled. No missing retrained statistical test has been fabricated or inferred from the evaluation-only test file.

**Cost-50 conclusion:** these supplementary results show protocol sensitivity and do not resolve the manuscript's main RL discrepancy (17/25 wins and p = 0.045). They should be described only as a separate 10-seed cost-50 sensitivity analysis. No manuscript changes were made.


## 11. Additional RL sensitivity test files inspected (24 December 2026)

Contents of the following archived test files were supplied by the author and verified against the corresponding files now present in the repository under `results/rl/`: `cost50_eval_only_tests.csv`, `cost50_retrained_tests.csv`, `cost50_retrained_thr01_tests.csv`, `cost50_retrained_thr03_tests.csv`, `crn_corrected_tests.csv`, `excess_cash_penalty_tests.csv`, `legacy_original_tests.csv`, `no_diversification_tests.csv`, `risk_x0.5_tests.csv`, `risk_x1.5_tests.csv`, and `turnover_x4_tests.csv`. The test CSVs are committed in the current repository tree; this section records their interpretation.

All comparisons below are RL versus Black-Litterman and use the CSV's `mean_diff`, `p_wilcoxon`, `rl_first_seeds`, and `n_seeds` columns. The `rl_first_seeds` field is the per-seed avg_reward win count as defined by the current experiment code; it is not a cumulative-return win count.

| Experiment | Seeds | RL avg_reward wins | Mean difference (RL - BL) | Paired Wilcoxon p |
|---|---:|---:|---:|---:|
| Legacy-original | 25 | 16/25 | +0.00047595 | 0.0667016 |
| CRN-corrected | 25 | 16/25 | +0.00047459 | 0.0421502 |
| Cost50 evaluation-only | 10 | 2/10 | -0.00092711 | 0.0839844 |
| Cost50 retrained | 10 | 6/10 | +0.00042312 | 0.1933594 |
| Cost50 retrained, threshold 0.1 | 10 | 7/10 | +0.00055233 | 0.0644531 |
| Cost50 retrained, threshold 0.3 | 10 | 7/10 | +0.00046100 | 0.2324219 |
| Excess-cash penalty | 10 | 5/10 | +0.00030579 | 0.5566406 |
| No diversification | 10 | 0/10 | -0.00149486 | 0.0058594 |
| Risk penalty x0.5 | 10 | 6/10 | +0.00002259 | 0.9218750 |
| Risk penalty x1.5 | 10 | 6/10 | +0.00046476 | 0.2324219 |
| Turnover penalty x4 | 10 | 4/10 | -0.00035786 | 0.1933594 |

### Interpretation and limits

- The newly supplied `cost50_retrained_tests.csv` closes the specific evidence gap noted in Section 10: for the 10-seed retrained cost-50 run, the paired Wilcoxon p-value is 0.1933594. Its bootstrap interval crosses zero ([-0.00006480, +0.00092297]); this comparison is not statistically significant at the 5% level.
- The threshold-0.1 retrained variant has Wilcoxon p=0.0644531 and an interval that excludes zero only under the supplied bootstrap procedure; the paired Wilcoxon result is not significant at 5%. Do not selectively report only the bootstrap result.
- The threshold-0.3, excess-cash, risk-penalty and turnover variants do not show statistically significant RL-vs-Black-Litterman paired Wilcoxon results at 5%.
- The no-diversification variant has a negative mean difference and 0/10 RL avg_reward wins; its paired Wilcoxon p=0.0058594. This is evidence that this ablation condition is materially worse than Black-Litterman on the reported reward metric.
- These sensitivity variants use 10 seeds and are distinct from the 25-seed main variants. They do not establish or reproduce the manuscript's 17/25 win count or its p=0.045 claim.
- The supplied bootstrap p-values reported as 0.0 should be understood as rounded/output-limited values, not as proof that the true p-value is exactly zero.
- The Holm/BH adjusted values are present in the supplied files. They do not change the central conclusion for RL versus Black-Litterman in these variants: none of the 10-seed sensitivity comparisons above has a paired Wilcoxon p-value below 0.05, except the no-diversification ablation, where RL performs worse.

**Updated RL evidence conclusion:** the broader sensitivity-test suite is now present in the repository and its test CSV contents have been checked against the author-supplied values. These results improve the public evidence inventory but do not resolve the primary manuscript-to-run discrepancy. The exact manuscript-era run and its 180-episode test observations are still needed to verify 17/25 and p=0.045. The original manuscript remained untouched; a separate corrected copy is documented in Section 13.



## 12. Final local audit of RL episode-level and seed-level files (28 December 2026)

The author inspected all three local 1,080-row episode-detail files under `results/manuscript_reproduction/rl/`, `rl_corrected/`, and `rl_retraining/`. Each contains 180 episodes for each of six methods and has no seed column. Their SHA-256 hashes and unpaired two-sided Mann–Whitney comparisons of RL versus Black–Litterman were:

| Episode-detail file | SHA-256 | Average-reward means (RL / BL) | Mann–Whitney p |
|---|---|---:|---:|
| Original `rl` | `8cf29fcf2f898098035c485e9463951b2371da1463eafec5d51466030eb35afc` | 0.030453 / 0.029999 | 0.167877 |
| `rl_corrected` | `2d47a764f781392fa231ba92ebb77dfafb2038783334f55375e270fc21ad578a` | 0.030222 / 0.029999 | 0.286391 |
| `rl_retraining` | `2d47a764f781392fa231ba92ebb77dfafb2038783334f55375e270fc21ad578a` | 0.030222 / 0.029999 | 0.286391 |

The corrected and retraining files are byte-identical by SHA-256. None of the three average-reward tests reproduces p=0.045. The author also checked the other available metrics. None of the performance metrics (cumulative/annualized return, volatility, Sharpe, or drawdown) produced p=0.045. RL turnover was substantially higher than Black–Litterman in all three files; the displayed p=0.000000 is rounded and should not be interpreted as an exact zero.

The two 25-seed files were also checked against every baseline. In both `legacy_original_per_seed.csv` and `crn_corrected_per_seed.csv`, RL beats Black–Litterman on average reward in 16/25 seeds, with no ties. RL beats each of Defensive Shift, Heuristic, Mean Variance, and Risk Parity in 25/25 seeds. Those 25/25 comparisons are against different baselines and do not change the Black–Litterman result or substantiate a 17/25 claim against it.

**Final RL assessment:** the available 180-episode datasets do not reproduce the manuscript's reported p=0.045, and the available 25-seed datasets do not reproduce its 17/25 RL-vs-Black–Litterman reward win count. The exact manuscript-era data/protocol underlying those two claims remains unidentified. Episode-level Mann–Whitney calculations are descriptive diagnostics only: repeated episodes may not be independent experimental units, so their p-values should not be treated as confirmatory inference without a justified sampling model. The archived paired seed-level analyses remain separately reported above. At the time of this 28 December audit, no manuscript content had yet been changed; see Section 13 for the subsequent corrected working copy.


## 13. Corrected manuscript synchronized to the CRN evidence (28 December 2026)

A separate corrected manuscript copy was prepared after the final local audit. The original source file was preserved byte-for-byte and was not overwritten.

- Original source: `Suitability_Aware_Portfolio_Advisory_Final (hReport).docx`
- Original SHA-256: `33e0cc53b947d19979231eb8ebbb3bf4388c8db12b44972dd434edcdcfb31957`
- Corrected working copy: `Suitability_Aware_Portfolio_Advisory_CORRECTED_AUDITED.docx`
- Corrected DOCX SHA-256: `bbf47793709442ca25e0e69a9255b5c10447f841b3161b39e06ee11445871d6d`
- Corrected review PDF SHA-256: `9f116782ddae82ad23697b0b30371d2c564dde2c3444ef862b9a869c51ada9fc`
- Render check: 28-page A4 PDF produced from the corrected DOCX.

### Primary RL result now reported in the corrected manuscript

The corrected manuscript selects the documented CRN-corrected 25-seed experiment as its primary multi-seed robustness analysis. The per-seed outcomes are paired within each seed because the policies share the seed-specific simulation randomness. The repository artifacts are:

- `results/rl/crn_corrected_per_seed.csv`
- `results/rl/crn_corrected_summary.csv`
- `results/rl/crn_corrected_tests.csv`

For RL versus Black–Litterman on average composite reward:

- RL has the higher reward in 16/25 seeds (64%; no ties).
- Mean paired difference (RL minus Black–Litterman): +0.0004745919864.
- 95% paired-bootstrap confidence interval: [0.0000661922, 0.0008687134].
- Paired Wilcoxon signed-rank p-value: 0.0421502.
- Holm-adjusted p-value across the five baseline comparisons: 0.0421502.

The corrected manuscript explicitly limits this inference to the composite reward. The CRN seed-level summary reports mean cumulative return 0.0479958 for RL versus 0.0511674 for Black–Litterman; mean Sharpe ratio −0.0262557 versus −0.0029475; and mean turnover 0.1646309 versus 0.0223059. These descriptive summaries do not support a claim of superior raw or risk-adjusted investment performance for RL.

### Manuscript sections and artwork updated

The corrected copy updates the abstract and highlights; Section 6.4.1 and a new Table 7A; Figure 14(a) from 17/8 to 16/9; the Figure 14 caption to distinguish CRN seed counts from the archived single-policy sensitivity panels; Section 6.6's inferential hierarchy; the single-run RL significance table caption (Table 11); the results interpretation, Hypothesis 3 discussion, limitations and conclusion. The original archived Q-table evaluation in Table 7 remains unchanged and is explicitly distinguished from the multi-seed CRN result.

The original 180-episode analysis remains a separate within-run comparison and is not treated as 180 independent training replications. The exact provenance of the original manuscript's 17/25 and p=0.045 claims was not recovered. The corrected copy does not pretend that the CRN experiment is the original manuscript-era run; it transparently replaces the unsupported claim with the best-documented corrected protocol in the repository.

**Synchronization status:** the corrected manuscript's RL claims now match the archived CRN seed-level files and the distinction between single-policy and multi-seed results is recorded here. The DOCX itself is retained as a separate author working artifact rather than added to the public code repository. The original manuscript remains preserved.


## 14. Full manuscript cross-check and audited review copy (28 December 2026)

The first corrected draft recorded in Section 13 was superseded by a broader manuscript-to-artifact cross-check. The original source manuscript remains preserved byte-for-byte.

- Original manuscript SHA-256: `33e0cc53b947d19979231eb8ebbb3bf4388c8db12b44972dd434edcdcfb31957`
- Audited review DOCX: `Suitability_Aware_Portfolio_Advisory_CORRECTED_FINAL_REVIEW.docx`
- Audited review DOCX SHA-256: `ca1ca4e7c124ac6c1bdf4701bc8be16e295446acbfd449d915aecff3e3ad5abb`
- Audited review PDF SHA-256: `c81860dc423a46523a3b6a57bd24e829d514bbdf47b888bc558bc0a1abf5a5f5`
- Render check: 28-page A4 PDF produced from the audited DOCX.

### Verified updates

1. **CRN seed-level RL result:** the manuscript's new Table 7A and abstract use the archived `crn_corrected_*.csv` outputs. RL exceeds Black–Litterman on mean composite reward in 16/25 seeds; mean paired difference +0.0004745919864; 95% paired-bootstrap CI [0.0000661922, 0.0008687134]; paired Wilcoxon p=0.0421502 and Holm-adjusted p=0.0421502. The paper explicitly does not claim higher cumulative return or Sharpe for RL.
2. **Cost sensitivity:** the unsupported earlier single-run slippage figures were removed. Section 6.4.2 now reports the two separate 10-seed 50-basis-point CRN variants from `cost50_eval_only_*.csv` and `cost50_retrained_*.csv`. Evaluation-only RL-vs-BL reward difference is -0.0009271 (95% CI [-0.0015912,-0.0001353], Wilcoxon p=0.0839844; 2/10 reward wins). Retrained reward difference is +0.0004231 (95% CI [-0.0000648,+0.0009230], p=0.1933594; 6/10 wins). Both variants show lower RL cumulative return and Sharpe than BL.
3. **Policy-choice table:** Table 8 now matches `results/rl/policy_by_profile_momentum.csv` for the canonical seed-42 run. Its columns are falling, flat and rising momentum; volatility and drawdown bins are pooled. The manuscript no longer presents these as bullish/sideways/bearish hidden regimes.
4. **Historical date range:** the committed `data/historical_snapshot/monthly_asset_returns.csv` contains 86 observations from 2019-02-01 through 2026-03-01. The manuscript's observation-period statements and Figure 15 caption were changed to February 2019–March 2026. The metadata still declares January 2019–April 2026; the two boundary months are absent from the CSV, and this metadata discrepancy is explicitly disclosed.
5. **Portfolio inference:** the manuscript's portfolio-comparison table was checked against `results/portfolio/portfolio_tests.csv`; the reported paired differences and confidence intervals align with the archived target-distance comparisons.
6. **Historical Table 9 provenance:** The corrected Table 9 is independently recalculated from the committed 86-observation monthly-return snapshot and `data/historical_snapshot/average_weights_by_profile.csv`. Its values match `results/historical/author_supplied_best_by_profile.csv` at the reported precision: aggressive/mean-variance (CAGR 0.1193, Sharpe 0.7709, drawdown magnitude 0.2192); balanced/risk parity (0.1048, 0.7321, 0.1814); conservative/risk parity (0.0691, 0.6702, 0.1218). The legacy `results/historical/summary.csv` is a distinct earlier pipeline output whose original input `data/raw/monthly_returns.csv` is absent; it is preserved but is not the source of corrected Table 9. The source-level discrepancy is now explicitly explained rather than treated as an unresolved Table 9 mismatch.
7. **Historical tests:** the monthly-return comparison table is consistent with `results/historical/tests.csv`; the Sharpe comparison values are also retained as a distinct part of that archived test output. They should not be interpreted as resolving the Table 9 summary conflict.
8. **Data availability:** the statement was updated to remove the obsolete Streamlit demo and root-level `requirements.txt` references and to point to the current `pyproject.toml` and archived data/result files.

### Remaining limits — not yet submission-ready

- The original 180-episode RL inferential input is not committed to the public repository. Local episode-detail files supplied during the audit do not reproduce the manuscript's original p=0.045; the episode-level table remains a within-run analysis and must not be treated as independent training replications.
- The original provenance for 17/25 and p=0.045 remains unidentified. The manuscript now reports the documented CRN result separately and does not claim that it is the original manuscript-era run.
- The legacy historical summary remains a separate unreproduced artifact because its original raw input is absent; corrected Table 9 itself is supported by the committed snapshot and average weights. The metadata now explicitly distinguishes the price-download window from the return-observation window.
- The original data behind the historical figure and the archived single-run RL figures are not all available as a single reproducible source bundle. Figure 14 was rebuilt from the CRN reward and turnover evidence; other figures still require source-data/visual reconciliation.
- References, DOI/URL validity, journal formatting, and every figure's underlying source data have not yet received a complete editorial audit.

**Status:** the audited review copy corrects the verifiable numerical and provenance issues found in this pass, but it is an author-review draft, not a submission-ready or fully reproducible manuscript. Do not overwrite the original manuscript or represent the remaining gaps as closed.


### Full manuscript-to-repository cross-check additions (28 December 2026)

The corrected working copy was further checked against the committed output files and updated beyond the RL section:

- **Historical input window:** the committed `data/historical_snapshot/monthly_asset_returns.csv` contains 86 observations, first dated 2019-02-01 and last dated 2026-03-01. Manuscript references and the evaluation-design figure were corrected from January 2019–April 2026 to February 2019–March 2026.
- **Historical summary table and figure:** Table 9 and Figure 15 were updated from `results/historical/summary.csv`. The reported highest-Sharpe methods are mean-variance (aggressive), risk parity (balanced), and risk parity (conservative). The corrected values are respectively CAGR/Sharpe/max-drawdown 0.1199/0.7817/0.2194, 0.1053/0.7456/0.1824, and 0.0695/0.6874/0.1224.
- **Policy-selection table:** Table 8 and the evaluation-design figure were reconciled to `results/rl/policy_by_profile_momentum.csv`. The table now labels falling, flat, and rising momentum bins and reports the archived top-policy shares; it no longer presents the old balanced/sideways 69% entry.
- **Historical inference notes:** the manuscript now flags rows where the paired-bootstrap interval and Wilcoxon test disagree at the 5% level rather than implying that the two procedures always agree.
- **RL methodology:** the methods section now distinguishes the original 180-episode single-policy evaluation from the primary 25-seed CRN robustness analysis. The episode-level comparison is supplementary and is not treated as 180 independent training replications.

The following repository outputs were checked directly: `results/rl/crn_corrected_summary.csv`, `results/rl/crn_corrected_tests.csv`, `results/rl/policy_by_profile_momentum.csv`, `results/historical/summary.csv`, `results/historical/tests.csv`, `results/portfolio/portfolio_summary.csv`, `results/portfolio/portfolio_tests.csv`, `results/SUMMARY.md`, and the committed historical monthly-return snapshot. The CRN result table reports the exact paired reward difference +0.0004745919864, 95% paired-bootstrap CI [0.0000661922, 0.0008687134], paired Wilcoxon p=0.0421502, and Holm-adjusted p=0.0421502.

**Remaining author checks before journal submission:** verify all reference metadata/DOIs and source-to-claim citations; confirm that all graphical artwork and equations are publication-ready at final Elsevier layout; and review the final submission files and declarations. This cross-check does not claim that every literature statement or external citation has been independently revalidated. The corrected manuscript is a working draft, not a guarantee of journal compliance or acceptance.
