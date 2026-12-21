# Manuscript-to-Code Reproducibility Audit

**Scope:** Comparison of the anonymized 36-page manuscript supplied for this audit with the repository on `main`. The manuscript itself was not modified.

**Overall assessment: PARTIAL REPRODUCIBILITY.** Passing repository tests and reproducing selected outputs does not establish that every manuscript experiment has been independently reproduced.

## 1. Title and authorship

Manuscript title:

> Suitability-aware portfolio advisory with investor profiling, portfolio optimization and constrained reinforcement learning

The repository citation metadata has been aligned to this title.

Authors supplied by the authors: Aditya Tiwari; Vedant Mohan Karare. The author names and order in `CITATION.cff` are consistent with that information.

## 2. Results with execution evidence

The following values were observed in the completed manuscript reproduction run recorded during repository preparation. They are evidence for the executed pipeline, not proof that every original experimental input or historical run has been recovered.

### Investor profiling

| Metric | Observed result |
|---|---:|
| Cross-validation macro-F1 mean | 0.773114 |
| Holdout accuracy | 0.8100 |
| Holdout macro-F1 | 0.8098 |
| Holdout balanced accuracy | 0.8117 |

### Feature ablation

| Configuration | Holdout macro-F1 | Balanced accuracy |
|---|---:|---:|
| All features | 0.8098 | 0.8117 |
| Without demographic | 0.8013 | 0.8017 |
| Without financial | 0.7868 | 0.7883 |
| Without investment | 0.7760 | 0.7750 |
| Without behavioral | 0.7693 | 0.7700 |

### Portfolio allocation

The 300-investor synthetic portfolio run completed. The winning methods observed were:

| Profile | Target-weight distance winner | Allocation-band midpoint distance winner |
|---|---|---|
| Aggressive | Mean-variance | Risk parity |
| Balanced | Heuristic | Heuristic |
| Conservative | Heuristic | Heuristic |

Observed winning distances:
- Target-weight distance: Aggressive 0.261731; Balanced 0.074261; Conservative 0.046915.
- Band-midpoint distance: Aggressive 0.235814; Balanced 0.247413; Conservative 0.182168.

### Archived Q-table evaluation

The archived Q-table evaluation produced:
- Cumulative return: 0.053479
- Sharpe ratio: 0.499815
- Average reward: 0.030407

These round to the manuscript Table 7 RL overall metrics (0.0535, 0.4998, 0.0304). This verifies evaluation of the archived Q-table under the restored evaluation path; it does **not** independently reproduce the original training procedure or seed-level robustness experiment.

### Automated tests

- Local test suite: 16 passed.
- GitHub Actions: Python 3.10 and Python 3.12 test jobs passed on the merged PR.

Tests validate implemented code paths. They do not independently validate all scientific claims.

## 3. Claims and experiments not yet independently reproduced

| Manuscript item / claim | Current evidence | Assessment |
|---|---|---|
| Table 8 policy-choice / decision-level analysis | Original decision-level logs not established as available | Not verified |
| Table 9 historical performance | Original monthly return inputs and complete original run not recovered | Not verified |
| Table 10 portfolio statistical tests | Original investor-level observations not established | Not verified |
| Table 11 RL statistical tests | Original episode-level observations not established | Not verified |
| Table 12 historical statistical tests | Original monthly return observations not established | Not verified |
| 25 independent RL training seeds, win count and Wilcoxon result | Original per-seed outputs not recovered; later archived configurations differ | Not verified |
| Transaction-cost / slippage sensitivity | Complete original experiment inputs and outputs not established | Not verified |
| Historical market-data return path (Jan 2019–Apr 2026) | Historical backtest code exists, but original data snapshot and matching run evidence are not established | Not verified |
| All publication figures | Some intermediate historical inputs are missing; figure-by-figure comparison not completed | Partially verified |

## 4. Important limitations

1. A fresh market-data download is not necessarily equivalent to the exact historical data snapshot used in the manuscript.
2. A saved Q-table evaluation is not the same as reproducing its original training process.
3. A statistical test script is not evidence that the manuscript's reported p-values were reproduced; the underlying observations and exact protocol are required.
4. Synthetic reproduction supports only the synthetic experiments actually executed with the documented generator and settings.
5. No missing results have been fabricated, and no manuscript text, tables, figures or claims have been changed as part of this audit.

## 5. Reproduction commands

From a clean environment with the project's documented development dependencies installed:

```bash
python scripts/run_manuscript_reproduction.py
python -m pytest -q
```

The runner writes outputs under `results/manuscript_reproduction/`. Historical market-data backtesting and raw-input statistical tests remain separate workflows and require their original inputs to support an exact reproduction claim.

## 6. Final conclusion

The repository currently supports reproducibility of the synthetic investor-profiling and ablation runs, the synthetic portfolio allocation runs, and evaluation of the archived Q-table metrics described above. The full 25-seed RL training/robustness experiment, historical market experiment, associated raw-input statistical tests, and all figure-level comparisons remain unverified.

**Do not describe the complete manuscript as fully reproduced until the missing original inputs, run-level outputs, and protocols have been recovered and independently rerun.**
