"""Real-data check: Survey of Consumer Finances (SCF) 2007 panel.

The file is a pre-processed extract of the Federal Reserve's SCF 2007-2009 panel, published with the
case study "Investor Risk Tolerance and Robo-advisors" in tatsath/fin-ml. Download it with
``python scripts/run_real_data.py --download`` (or place it at ``data/raw/scf_input.csv``).

Important limits of this check
* The label is a REVEALED risk-tolerance proxy (share of risky assets in each household's portfolio,
  averaged over 2007 and 2009), not a suitability label given by an adviser.
* The SCF stores up to five imputed copies ("implicates") of each household. Treating them as separate rows
  leaks the same household into train and test (a random forest then scores about 0.98 macro-F1). ``load`` therefore
  collapses the file to ONE ROW PER HOUSEHOLD (copies are consecutive blocks of five row numbers; numeric values are averaged
  across the copies), which leaves 1,252 households.
* Terciles of that proxy are used as Conservative / Balanced / Aggressive, so classes are balanced by construction.
* The survey has no behavioural-bias or investment-experience items; the only behavioural item is the
  respondent's STATED willingness to take financial risk (RISK07, 1 = substantial risk ... 4 = none).
"""
from __future__ import annotations

import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

URL = ("https://raw.githubusercontent.com/tatsath/fin-ml/master/"
       + urllib.parse.quote("Chapter 5 - Sup. Learning - Regression and Time Series models/"
                            "Case Study 3 - Investor Risk Tolerance and Robo-advisors/InputData.csv"))
DEFAULT_PATH = Path("data/raw/scf_input.csv")

GROUPS = {
    "demographic": ["AGE07", "KIDS07", "MARRIED07", "LIFECL07", "EDCL07", "OCCAT107"],
    "financial": ["INCOME07", "NETWORTH07", "WSAVED07", "SPENDMOR07"],
    "behavioral_stated": ["RISK07"],
}
LABELS = ("Conservative", "Balanced", "Aggressive")


def download(path: Path = DEFAULT_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(urllib.request.urlopen(URL, timeout=60).read())
    return path


def _signed_log(x: pd.Series) -> pd.Series:
    return np.sign(x) * np.log1p(np.abs(x))


def load(path: Path = DEFAULT_PATH) -> tuple[pd.DataFrame, pd.Series]:
    raw = pd.read_csv(path)
    raw["household"] = raw["Unnamed: 0"] // 5          # implicates of one household share a block of five row numbers
    cols = [c for g in GROUPS.values() for c in g] + ["TrueRiskTol"]
    raw = raw.groupby("household")[cols].mean().reset_index(drop=True)
    for c in ("EDCL07", "OCCAT107", "LIFECL07", "RISK07", "WSAVED07", "SPENDMOR07", "MARRIED07", "KIDS07"):
        raw[c] = raw[c].round()                            # keep coded variables on their original scale
    X = raw[[c for g in GROUPS.values() for c in g]].copy()
    for c in ("INCOME07", "NETWORTH07"):      # heavy-tailed money variables
        X[c] = _signed_log(X[c])
    y = pd.qcut(raw["TrueRiskTol"], 3, labels=LABELS).astype(str)
    return X, y
