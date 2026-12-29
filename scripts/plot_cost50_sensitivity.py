#!/usr/bin/env python3
"""Generate the 50-bp transaction-cost sensitivity figure (10 paired seeds).

Run from the repository root:
    python scripts/plot_cost50_sensitivity.py

Outputs:
    results/figures/figure14_cost50_sensitivity.png
    results/figures/figure14_cost50_sensitivity.pdf
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "rl"
OUT = ROOT / "results" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

SETTINGS = [
    ("Evaluation-only", "cost50_eval_only_per_seed.csv", "cost50_eval_only_tests.csv"),
    ("Retrained", "cost50_retrained_per_seed.csv", "cost50_retrained_tests.csv"),
]


def load_setting(label, per_seed_name, tests_name):
    frame = pd.read_csv(RESULTS / per_seed_name)
    tests = pd.read_csv(RESULTS / tests_name)
    frame = frame[frame["method"].isin(["rl_policy", "black_litterman"])]
    pivot = frame.pivot(index="seed", columns="method")
    if pivot.isna().any().any() or len(pivot) != 10:
        raise ValueError(f"{label}: expected 10 complete paired seeds")
    test = tests.loc[tests["vs"] == "black_litterman"]
    if len(test) != 1:
        raise ValueError(f"{label}: expected one Black-Litterman test row")
    return pivot, test.iloc[0]


def main():
    loaded = [load_setting(*item) for item in SETTINGS]
    labels = [item[0] for item in SETTINGS]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3), constrained_layout=True)

    # (a) Paired mean reward differences and the archived paired-bootstrap CIs.
    ax = axes[0]
    for i, ((pivot, test), label) in enumerate(zip(loaded, labels)):
        mean, lo, hi = test["mean_diff"], test["ci_low"], test["ci_high"]
        ax.errorbar(mean, i, xerr=[[mean - lo], [hi - mean]], fmt="o",
                    capsize=4, markersize=6)
        ax.text(0.02, i + 0.17, f"Wilcoxon p={test['p_wilcoxon']:.3f}",
                transform=ax.get_yaxis_transform(), fontsize=8, va="bottom")
    ax.axvline(0, linewidth=0.9, linestyle="--")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Mean paired reward difference (RL − BL)")
    ax.set_title("(a) Reward difference")
    ax.grid(axis="x", alpha=0.25)

    # (b) Mean cumulative return by method and setting.
    ax = axes[1]
    methods = [("black_litterman", "Black–Litterman"), ("rl_policy", "RL policy")]
    x = range(len(labels))
    width = 0.34
    for j, (method, method_label) in enumerate(methods):
        vals = [p["cumulative_return"][method].mean() for p, _ in loaded]
        ax.bar([v + (j - 0.5) * width for v in x], vals, width, label=method_label)
    ax.set_xticks(list(x), labels, rotation=12)
    ax.set_ylabel("Mean cumulative return")
    ax.set_title("(b) Cumulative return")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, fontsize=8)

    # (c) Mean turnover by method and setting.
    ax = axes[2]
    for j, (method, method_label) in enumerate(methods):
        vals = [p["avg_turnover"][method].mean() for p, _ in loaded]
        ax.bar([v + (j - 0.5) * width for v in x], vals, width, label=method_label)
    ax.set_xticks(list(x), labels, rotation=12)
    ax.set_ylabel("Mean turnover")
    ax.set_title("(c) Portfolio turnover")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("50-bp transaction-cost sensitivity (10 paired seeds)", fontsize=12)
    for suffix, dpi in [("png", 300), ("pdf", None)]:
        path = OUT / f"figure14_cost50_sensitivity.{suffix}"
        if dpi:
            fig.savefig(path, dpi=dpi, bbox_inches="tight")
        else:
            fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUT / 'figure14_cost50_sensitivity.png'}")
    print(f"Wrote {OUT / 'figure14_cost50_sensitivity.pdf'}")


if __name__ == "__main__":
    main()
