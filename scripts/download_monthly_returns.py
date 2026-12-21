"""Patient downloader for the monthly returns used in the historical check.

Downloads one fund at a time, waits between funds, and retries when Yahoo Finance says "Too Many Requests".
Same settings as the original study: monthly prices, 2019-01-01 to 2026-04-01, dividends included (auto_adjust),
which gives 86 monthly returns. Result: data/raw/monthly_returns.csv
"""
import sys
import time
from pathlib import Path

import pandas as pd
import yfinance as yf

TICKERS = ["VTI", "VEA", "BND", "VNQ", "GLD", "BTC-USD", "SHV"]
START, END = "2019-01-01", "2026-04-01"
OUT = Path("data/raw/monthly_returns.csv")
WAITS = [20, 60, 120, 240, 300]            # seconds to wait after each failed try

prices = {}
for t in TICKERS:
    for attempt in range(len(WAITS) + 1):
        try:
            h = yf.Ticker(t).history(start=START, end=END, auto_adjust=True, interval="1mo")
            if len(h) > 50:
                s = h["Close"].copy()
                s.index = pd.to_datetime(s.index).tz_localize(None).to_period("M").to_timestamp()
                prices[t] = s
                print(f"{t}: ok ({len(s)} months)", flush=True)
                break
            raise RuntimeError("empty or too short answer")
        except Exception as e:
            if attempt == len(WAITS):
                print(f"{t}: FAILED after all tries ({e})", flush=True)
                break
            print(f"{t}: try {attempt + 1} failed ({type(e).__name__}); waiting {WAITS[attempt]} s ...", flush=True)
            time.sleep(WAITS[attempt])
    time.sleep(5)

missing = [t for t in TICKERS if t not in prices]
if missing:
    print("\nNot downloaded:", missing, "\nWait 30 minutes (or switch to a mobile hotspot) and run this file again.")
    sys.exit(1)
returns = pd.concat(prices, axis=1)[TICKERS].dropna().pct_change().dropna()
OUT.parent.mkdir(parents=True, exist_ok=True)
returns.to_csv(OUT)
print(f"\nSaved {len(returns)} monthly returns ({returns.index[0]:%b %Y} to {returns.index[-1]:%b %Y}) to {OUT}")
print("Expected about 86 rows. Now run:  python scripts/run_historical.py")
