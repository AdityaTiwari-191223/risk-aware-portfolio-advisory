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

- The merged release-preparation change passed the CI matrix on Python 3.10 and Python 3.12, including the Streamlit demo smoke test.
- The CI workflow also regenerated the Figure 14 PNG and PDF successfully.
- The Streamlit demo can be started locally with `pip install -e ".[app]"` followed by `streamlit run demo/app.py`; the automated test checks that its core sections render.
- Archived experiment CSV/JSON outputs are included for inspection.
- The corrected Table 9 evidence uses the committed 86-observation monthly return snapshot and committed average portfolio weights under `data/historical_snapshot/`.

CI validates installation, the automated tests, the demo's basic rendering and Figure 14 generation. It does not regenerate every archived experiment or independently reproduce all manuscript tables. The original manuscript-era monthly return input is not available. The corrected Table 9 is a separate fixed-weight return-path calculation, without rebalancing or transaction costs; its risk limits are illustrative. Optional external-data downloads and the full multi-seed RL experiment are not part of the CI test run.
