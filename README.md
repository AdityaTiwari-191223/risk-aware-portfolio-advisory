# Risk-Aware Portfolio Advisory with Investor Profiling, Black-Litterman Allocation, and Reinforcement Learning

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20943881.svg)](https://doi.org/10.5281/zenodo.20943881)

Code for the paper *"Risk-Aware Portfolio Advisory with Investor Profiling, Black-Litterman Allocation, and Reinforcement Learning."*

This repository links three stages that are usually studied separately:

1. **Investor profiling** — classify a synthetic investor into Conservative / Balanced / Aggressive from demographic, financial, behavioral, and investment-related features.
2. **Profile-aware portfolio construction** — compare four allocators (a suitability-first heuristic, mean-variance optimization, Black-Litterman, and risk parity) against profile-specific suitability targets.
3. **Reinforcement-learning policy selection** — a tabular Q-learning agent that picks among the four allocators (plus a defensive-shift policy) as simulated market regimes change, rather than generating unconstrained portfolio weights.

A short backtest then applies the resulting average allocations to **real historical market data** (VTI, VEA, BND, VNQ, GLD, BTC-USD, SHV; Jan 2019–Apr 2026) as a partial real-world check.

**Live demo:** [Streamlit app](https://risk-aware-portfolio-advisory-7bf3uyegwsnjynqtcdrbkf.streamlit.app/) — enter an investor profile, see the predicted risk class, compare the four allocations, and see what the trained RL policy recommends under a chosen market scenario.

---

## Honest scope (read this before the code)

- The **investor dataset is synthetic** — generated from a documented noisy latent-score model (`src/data_generation/generate_synthetic_investor_data.py`), not real survey or client data.
- The **market data in the backtest is real** (downloaded via `yfinance`).
- The **RL agent is tabular Q-learning** over a discretized state space, not deep RL.
- **Statistical robustness is not automatically reproduced by the main pipeline.** `statistical_robustness.py` is a separate analysis utility that requires raw per-investor, per-episode, and monthly-return CSV inputs. Its input paths are unconfigured by default, and those raw inputs/results are not currently committed in this repository. Do not treat the script's presence as evidence that a reviewer can reproduce the paper's reported confidence intervals or p-values from this checkout alone. The statistical claims in the manuscript must be checked against the actual analysis files and archived research version before submission.

This is a methodology research prototype, not a production advisory system. See the paper's Limitations section for the full list of what this does *not* establish.

---

## Repository structure

```
.
├── app.py                          # Streamlit demo
├── requirements.txt
├── data/generated/                 # synthetic_investor_profiles.csv lands here
├── results/                        # all pipeline outputs (CSV/JSON) land here
├── legacy/                         # an abandoned early prototype, kept for transparency
└── src/
    ├── data_generation/generate_synthetic_investor_data.py
    ├── profiling/
    │   ├── train_risk_model.py     # Stage I: classifier comparison + holdout eval
    │   └── run_ablation_study.py   # feature-group ablation
    ├── portfolio/portfolio_baselines.py   # Stage II: 4 allocators
    ├── rl/rl_trading_layer.py             # Stage III: Q-learning policy selection
    ├── backtest/historical_backtest.py    # real-market backtest
    └── figures/make_publication_figures.py
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Reproducing the results

Run from the repository root, in order:

```bash
# 1. Generate the synthetic investor dataset (3,000 rows, as used in the paper)
python src/data_generation/generate_synthetic_investor_data.py \
    --rows 3000 --seed 42 \
    --output-csv data/generated/synthetic_investor_profiles.csv \
    --output-meta data/generated/synthetic_investor_profiles_metadata.json

# 2. Train and evaluate the risk-profiling classifier
python src/profiling/train_risk_model.py \
    --dataset data/generated/synthetic_investor_profiles.csv \
    --output-dir results/synthetic_investor_profiles

# 3. Feature-group ablation study
python src/profiling/run_ablation_study.py

# 4. Portfolio construction baselines (300 investors, 4 methods)
python src/portfolio/portfolio_baselines.py \
    --dataset data/generated/synthetic_investor_profiles.csv \
    --output-dir results/portfolio_baselines \
    --sample-size 300 --seed 42

# 5. RL policy training + evaluation (paper uses 700 training episodes)
python src/rl/rl_trading_layer.py \
    --dataset data/generated/synthetic_investor_profiles.csv \
    --output-dir results/rl_trading \
    --episodes 700 --horizon 24 --seed 42 --sample-size 180

# 6. Historical backtest on real market data (requires internet access for yfinance)
python src/backtest/historical_backtest.py

# 7. Publication figures
python src/figures/make_publication_figures.py
```

Each script writes generated outputs to `results/<stage>/` (or the stage-specific path shown above). Most generated CSV/JSON outputs are excluded from Git by `.gitignore`; this checkout therefore does not contain the complete set of intermediate results needed to inspect every reported table. Random seeds are set for the synthetic generation and model simulations, but exact reproduction also depends on package versions, runtime behavior, and (for step 6) the historical data returned by `yfinance`. The repository currently specifies minimum dependency versions rather than a fully pinned environment. Treat reproducibility as requiring the same code version, dependency environment, configuration, and input data—not just the seed.

## Running the demo

```bash
streamlit run app.py
```

The demo trains the same logistic-regression profiler on the fly (fast, <1 second on 3,000 rows) and loads the actual trained Q-table from `results/rl_trading/q_table.json` so the RL recommendation reflects real training output, not a re-trained stand-in.

To deploy it publicly (e.g., on Streamlit Community Cloud or a Hugging Face Space), point the platform at `app.py` with `requirements.txt`; no GPU or external API keys are needed.

## Statistical testing

`statistical_robustness.py` is located at the repository root. It can calculate bootstrap confidence intervals and paired comparisons when supplied with the raw input CSVs described in its docstring. The current checkout does not include those input files, and the script's three input-path variables are `None` by default. Consequently, running it without configuring the paths will skip all analyses; it will not regenerate the paper's statistical results on its own.

## Citation

If you reference this work, please cite the archived code release:

```
Aditya Tiwari. (2026). Risk-Aware Portfolio Advisory with Investor Profiling,
Black-Litterman Allocation, and Reinforcement Learning (v1.0.2) [Code].
Zenodo. https://doi.org/10.5281/zenodo.20943881
```

A formal citation for the accompanying paper will be added once it is published/preprinted.

## License

MIT License — see [LICENSE](LICENSE). You're free to use, modify, and redistribute this code with attribution.
