"""'Profile first' test: effect of a wrong profile, and profile-conditioned vs profile-free portfolios."""
from pathlib import Path

from suitability_advisor import experiments as E
from suitability_advisor.data.generator import generate

OUT = Path("results/misclassification"); OUT.mkdir(parents=True, exist_ok=True)
res = E.misclassification(generate())
for k, v in res.items():
    v.to_csv(OUT / f"{k}.csv", index=False)
    if k != "detail":
        print(f"\n== {k}\n{v.round(4).to_string(index=False)}")
