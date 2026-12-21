"""Stage II results: four allocators, primary + secondary suitability metrics, band violations, tests."""
from pathlib import Path

import pandas as pd

from suitability_advisor import experiments as E
from suitability_advisor.data.generator import generate

OUT = Path("results/portfolio"); OUT.mkdir(parents=True, exist_ok=True)
df = generate()
detail = E.portfolio_comparison(df, per_profile=100)
detail.to_csv(OUT / "portfolio_detail.csv", index=False)
summ = E.portfolio_summary(detail); summ.to_csv(OUT / "portfolio_summary.csv", index=False)
print(summ.round(4).to_string(index=False))
tests = pd.concat([E.portfolio_tests(detail, m) for m in ("midpoint_distance", "target_distance", "band_violation")])
tests.to_csv(OUT / "portfolio_tests.csv", index=False)
print("\n", tests.round(4).to_string(index=False))
