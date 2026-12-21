"""Historical return-path check. Needs data/raw/monthly_returns.csv (columns = TICKERS, monthly returns).

Create it once with:  python scripts/run_historical.py --download     (needs `pip install -e .[market]` and internet)
"""
import sys
from pathlib import Path

import pandas as pd

from suitability_advisor.backtest import historical as H
from suitability_advisor.data.generator import generate

CSV = Path("data/raw/monthly_returns.csv"); OUT = Path("results/historical"); OUT.mkdir(parents=True, exist_ok=True)
if "--download" in sys.argv:
    H.download_returns().to_csv(CSV)
ret = pd.read_csv(CSV, index_col=0, parse_dates=True)
res = H.run(ret, generate())
for k, v in res.items():
    v.to_csv(OUT / f"{k}.csv", index=False); print(f"\n== {k}\n{v.round(4).to_string(index=False)}")
