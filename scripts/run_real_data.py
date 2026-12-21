"""Real-data profiling check on the Survey of Consumer Finances extract.   [--download to fetch the file]"""
import sys
from pathlib import Path

from suitability_advisor import experiments as E
from suitability_advisor.data import scf

if "--download" in sys.argv or not scf.DEFAULT_PATH.exists():
    print("downloaded", scf.download())
OUT = Path("results/real_data"); OUT.mkdir(parents=True, exist_ok=True)
for k, v in E.real_data_profiling().items():
    v.to_csv(OUT / f"{k}.csv", index=False); print(f"\n== {k}\n{v.round(4).to_string(index=False)}")
