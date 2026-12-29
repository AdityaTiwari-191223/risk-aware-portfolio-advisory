# Suitability-Aware Portfolio Advisory

Research implementation of a suitability-first portfolio advisory framework. The pipeline connects investor profiling, profile-conditioned portfolio construction, and a constrained reinforcement-learning (RL) layer that selects among pre-defined candidate policies.

> **Research prototype only.** The primary experiments use synthetic investors and a simulated market. The results are not evidence of live investment performance and the software does not provide investment advice.

## Research pipeline

1. **Investor profiling** — compare logistic regression, random forest, and RBF-SVM using 20 investor features.
2. **Portfolio construction** — compare heuristic, mean-variance, Black–Litterman, and risk-parity allocations against profile-specific suitability bands.
3. **Constrained policy selection** — tabular Q-learning selects among five vetted allocation policies; it does not generate unconstrained asset weights.
4. **Evaluation** — profile and allocation ablations, misclassification tests, multi-seed RL comparisons, sensitivity analyses, statistical inference, and optional external-data checks.

See [Architecture](docs/ARCHITECTURE.md) for the system overview and [Experimental protocol](docs/EXPERIMENTAL_PROTOCOL.md) for evaluation details and limitations.

## Quick start

Python 3.10–3.12 is supported (Python 3.13 is not yet in the tested support matrix).

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
python -m pytest -q
```

Run the main experiments:

```bash
python scripts/run_profiling.py
python scripts/run_profiling.py --robustness
python scripts/run_portfolio.py
python scripts/run_misclassification.py
python scripts/run_rl.py
python scripts/make_report.py
```

The RL experiments are computationally heavier. The main protocols use 25 seeds; sensitivity variants use fewer seeds to control runtime. Generated tables are written under `results/`.

## Interactive research demo

A local Streamlit walkthrough is available for exploring held-out synthetic investor examples, the profile classifier, and the four portfolio construction baselines.

```bash
pip install -e ".[app]"
streamlit run demo/app.py
```

The demo uses the repository's existing research functions. It does not provide live market data, personal financial advice, or live RL training/evaluation. All investor examples are synthetic; see the in-app limitations and the experimental protocol.

## Optional external-data checks

These checks are separate from the synthetic primary experiments and require internet access and additional dependencies.

```bash
pip install -e ".[dev,market]"
python scripts/run_real_data.py --download
python scripts/run_historical.py --download
```

The real-data profiling check uses the Survey of Consumer Finances (SCF). The historical-return check downloads monthly market data. Neither raw external dataset is bundled in this repository. Review [Data availability](docs/DATA_AVAILABILITY.md) before running either workflow. Do not interpret the SCF-derived label as an adviser-issued suitability classification.

## Repository structure

```text
.
├── demo/                       Streamlit synthetic research walkthrough
├── docs/                       Architecture, protocol, data and reproducibility notes
├── results/                    Archived experiment tables and summary
├── scripts/                    Reproducible experiment entry points
├── src/suitability_advisor/     Installable research package
├── src/{backtest,data_generation,figures,portfolio,profiling,rl}/  Manuscript-era compatibility modules
├── legacy/                     Preserved early prototype (not used)
├── tests/                      Unit tests
├── .github/workflows/ci.yml    Continuous integration
├── CITATION.cff
├── LICENSE
├── Makefile
└── pyproject.toml
```

## Selected findings and interpretation

The archived results show that conclusions depend on the suitability metric and experimental assumptions. The corrected 25-seed common-random-number (CRN) experiment reports higher mean composite reward for RL than Black–Litterman in 16/25 seeds (mean paired difference 0.000475; 95% paired-bootstrap CI 0.000066–0.000869; Holm-adjusted Wilcoxon p = 0.0422). This is a small reward-specific difference: RL's seed-averaged cumulative return and Sharpe ratio are lower than Black–Litterman's, and RL has materially higher turnover. The result is sensitive to reward design and transaction-cost assumptions. The state-coverage analysis also shows limited coverage of the discretized state space. Correctly annualized Sharpe ratios are near zero or slightly negative in the corrected protocol.

These caveats are part of the research result, not implementation details to be hidden. Consult [`results/SUMMARY.md`](results/SUMMARY.md) for the archived numerical tables and [Experimental protocol](docs/EXPERIMENTAL_PROTOCOL.md) for interpretation boundaries.

## Reproducibility and current validation

- GitHub Actions on the merged release-preparation change: **passed** on Python 3.10 and 3.12, including the demo smoke test and Figure 14 generation.
- Local validation previously reported **16 passed** (`PYTHONPATH=src python -m pytest -q`).
- Archived experiment outputs are included; a fresh full regeneration of every experiment has not been claimed as part of this package validation.
- A local Streamlit research walkthrough is available at `demo/app.py`; it uses synthetic examples and the current installable package. It does not provide live market data, personal financial advice, or live RL evaluation.
- External SCF and historical-market downloads require separate retrieval and are not bundled.

See [Reproducibility](docs/REPRODUCIBILITY.md) for exact commands and known gaps. The software repository's release checklist and research-evidence limitations are listed in [Repository release-readiness audit](docs/FINAL_SUBMISSION_READINESS_AUDIT.md). The manuscript-specific artifact mapping, corrected 25-seed CRN result, and historical Table 9 provenance are documented as research traceability notes in [Manuscript artifact recovery](docs/MANUSCRIPT_ARTIFACT_RECOVERY.md). The paper itself is intentionally not included in this repository; submit the manuscript and journal-required files separately. The separate ten-seed 50-bp RL evaluation-only and retrained experiments are documented in [RL transaction-cost sensitivity](docs/RL_TRANSACTION_COST_SENSITIVITY.md). The legacy historical summary is not the source of the corrected manuscript Table 9.

## Citation and licence

If you use this code, cite the project using [`CITATION.cff`](CITATION.cff). The software is released under the MIT licence; see [`LICENSE`](LICENSE).
