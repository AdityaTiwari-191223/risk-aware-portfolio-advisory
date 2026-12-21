# Reproducibility and data availability

This document distinguishes what is present in the repository from what must be generated or obtained separately.

## Synthetic investor data

The synthetic investor dataset is generated locally by:

```bash
python src/data_generation/generate_synthetic_investor_data.py \
  --rows 3000 --seed 42 \
  --output-csv data/generated/synthetic_investor_profiles.csv \
  --output-meta data/generated/synthetic_investor_profiles_metadata.json
```

The generated CSV and metadata are excluded from Git. Preserve the command, seed and code version when regenerating it.

## Historical market data

The historical backtest retrieves market data through `yfinance` and therefore requires internet access. Data returned by an external provider can change over time. For an auditable replication, archive the downloaded input file, retrieval date, ticker list and date range in the research record.

The current backtest is a limited fixed-weight historical check. It does not implement a fully rebalanced, transaction-cost-aware live strategy.

## Statistical analysis

The root-level `statistical_robustness.py` file is a separate utility. Its input paths are `None` by default, and the raw per-investor, per-episode and monthly-return inputs it expects are not committed here. Running the file without configuring those inputs does not regenerate the reported confidence intervals or p-values.

Do not cite its presence as evidence that all statistical claims are independently reproducible from this repository.

## Generated outputs

Most generated CSV/JSON files are ignored by Git to keep the source repository compact. The Q-table at `results/rl_trading/q_table.json` is retained because the interactive demo loads it.

For a research release, archive the exact generated tables, figures, raw-data provenance, dependency environment and commit SHA used to prepare the manuscript.

## Environment

`requirements.txt` specifies minimum dependency versions, not a fully pinned lockfile. Exact numerical reproduction may therefore require recording the actual Python and package versions used for each run.
