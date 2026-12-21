# Architecture

```
            investor inputs (20 features, 4 groups)
                          |
                  [ Stage I  profiling ]            profiling/models.py
        logistic regression | random forest | RBF-SVM  -> Conservative / Balanced / Aggressive
                          |
                  [ Stage II portfolios ]           portfolio/allocators.py
   heuristic | mean-variance | Black-Litterman | risk parity   (7 asset classes, profile bands)
                          |   metrics.py: midpoint distance, target distance, band violation
                  [ Stage III RL control ]          rl/qlearning.py
   tabular Q-learning chooses one of 5 vetted policies (4 allocators + defensive shift)
                          |
        evaluation: simulation (25 seeds) + historical return path   backtest/historical.py
```

## Design choices

* **Package, not scripts.** All logic lives in `src/suitability_advisor`; `scripts/` only call it and write CSVs.
* **Defaults reproduce the original study.** The generator, allocators and RL defaults are the same logic as the
  original repository, so the numbers in the paper can be regenerated. New options are off by default.
* **Same random stream.** `generate(label_rule=..., label_noise_sd=...)` changes only the label, never the sampled features.
* **Suitability is measured three ways**, because the paper shows the ranking depends on the yardstick:
  midpoint distance (primary), target-weight distance (secondary) and band violation (inside/outside the profile's bands,
  covering equities, bonds, cash, alternatives and crypto).
* **Corrections are applied, not just mentioned.** `stats/inference.py` provides Holm and Benjamini-Hochberg.
* **Common random numbers** (`RLConfig.common_random_numbers=True`) give every policy identical investors, regimes and
  shocks, which removes evaluation noise from policy comparisons.

## Known limits (kept visible on purpose)

* Investors are synthetic and labels come from a known rule: Stage I scores measure recovery of that rule.
* The RL state is coarse: most decisions fall in one volatility bin and only part of the 81 states is visited.
* The historical check uses fixed weights, no rebalancing and no trading costs. Its risk limits are illustrative.
