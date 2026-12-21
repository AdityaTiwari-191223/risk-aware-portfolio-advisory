# Reproducibility guide

## Environment

- Python: 3.10–3.12
- Install: `pip install -e ".[dev]"`
- Tests: `python -m pytest -q`

The project declares minimum dependency versions in `pyproject.toml`; it does not currently pin a complete cross-platform lockfile. For a strict reproduction, record the Python version, operating system and resolved package versions used for the run.

## Experiment commands

| Experiment | Command | Output |
|---|---|---|
| Profiling comparison and holdout | `python scripts/run_profiling.py` | `results/profiling/` |
| Label-rule / noise robustness | `python scripts/run_profiling.py --robustness` | `results/profiling/` |
| Portfolio suitability comparison | `python scripts/run_portfolio.py` | `results/portfolio/` |
| Profile misclassification | `python scripts/run_misclassification.py` | `results/misclassification/` |
| RL main and sensitivity protocols | `python scripts/run_rl.py` | `results/rl/` |
| Report assembly | `python scripts/make_report.py` | `results/SUMMARY.md` |
| Optional SCF profiling | `python scripts/run_real_data.py --download` | `results/real_data/` |
| Optional historical check | `python scripts/run_historical.py --download` | `results/historical/` |

Install the `market` extra for the historical download: `pip install -e ".[dev,market]"`.

## What has been validated for this package

- The 16 unit tests pass in the local validation environment.
- The package installs using the `pyproject.toml` src-layout configuration.
- Archived experiment CSV/JSON outputs are included for inspection.

The full multi-seed RL suite and the optional external-data downloads were not rerun as part of this cleanup. Do not claim that every archived output was freshly regenerated from a clean environment. The historical check uses fixed weights, without rebalancing or transaction costs, and its risk limits are illustrative.
