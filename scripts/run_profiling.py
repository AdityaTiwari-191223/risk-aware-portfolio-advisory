"""Stage I results: model comparison (holdout for all models), CI, ablation, label-rule robustness."""
import json
import sys
from pathlib import Path

from suitability_advisor import experiments as E
from suitability_advisor.data.generator import generate

OUT = Path("results/profiling"); OUT.mkdir(parents=True, exist_ok=True)
df = generate(); df.to_csv("data/raw/synthetic_investors.csv", index=False)
res = E.profiling_main(df)
for k, v in res.items():
    v.to_csv(OUT / f"{k}.csv", index=False); print(f"\n== {k}\n{v.round(4).to_string(index=False)}")
if "--robustness" in sys.argv:
    rb = E.label_robustness(); rb.to_csv(OUT / "label_robustness.csv", index=False)
    print("\n== label robustness (holdout macro-F1)\n", rb.pivot_table(index=["label_rule", "label_noise_sd"], columns="model", values="holdout_macro_f1").round(4).to_string())
    ab = E.ablation_nonlinear(); ab.to_csv(OUT / "ablation_nonlinear.csv", index=False); print("\n== ablation under nonlinear rule\n", ab.round(4).to_string(index=False))
