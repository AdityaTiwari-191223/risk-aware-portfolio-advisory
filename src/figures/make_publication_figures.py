from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results"
FIG_DIR = PROJECT_ROOT / "docs" / "paper" / "figures"
TABLE_DIR = RESULTS_DIR / "tables"

MODEL_LABELS = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "svm_rbf": "SVM (RBF)",
}

METHOD_LABELS = {
    "heuristic_profile": "Heuristic",
    "mean_variance": "Mean-Variance",
    "black_litterman": "Black-Litterman",
    "risk_parity": "Risk Parity",
    "heuristic": "Heuristic",
    "defensive_shift": "Defensive Shift",
    "rl_policy": "RL Policy",
}


def ensure_dirs() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)


def save_figure(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=600, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_risk_model_comparison() -> None:
    df = pd.read_csv(RESULTS_DIR / "synthetic_investor_profiles" / "model_comparison.csv")
    df["model_label"] = df["model"].map(MODEL_LABELS)
    df[["model_label", "cv_macro_f1_mean", "cv_balanced_accuracy_mean"]].to_csv(
        TABLE_DIR / "risk-model-summary.csv", index=False
    )

    feat = pd.read_csv(RESULTS_DIR / "synthetic_investor_profiles" / "feature_importance.csv").head(8).copy()
    feat["feature"] = (
        feat["feature"]
        .str.replace("numeric__", "", regex=False)
        .str.replace("_", " ", regex=False)
        .str.title()
    )

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    sns.barplot(
        data=df,
        x="model_label",
        y="cv_macro_f1_mean",
        hue="model_label",
        dodge=False,
        legend=False,
        palette=["#1f4e79", "#5b9bd5", "#a5a5a5"],
        ax=axes[0],
    )
    axes[0].set_title("Risk Profiling Performance (5-Fold Cross-Validation)", fontsize=13)
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Macro F1 Score")
    axes[0].tick_params(axis="x", rotation=10)
    axes[0].set_ylim(0.70, 0.80)
    style_axes(axes[0])

    sns.barplot(
        data=feat,
        y="feature",
        x="importance_mean",
        hue="feature",
        dodge=False,
        legend=False,
        palette="Blues_r",
        ax=axes[1],
    )
    axes[1].set_title("Most Influential Classification Features", fontsize=13)
    axes[1].set_xlabel("Permutation Importance")
    axes[1].set_ylabel("")
    style_axes(axes[1])

    fig.tight_layout()
    save_figure(fig, "figure-1-risk-model-results")


def plot_portfolio_results() -> None:
    df = pd.read_csv(RESULTS_DIR / "portfolio_baselines" / "portfolio_method_summary.csv").copy()
    df["method_label"] = df["method"].map(METHOD_LABELS)
    best = pd.read_csv(RESULTS_DIR / "portfolio_baselines" / "best_method_by_profile.csv").copy()
    best["method_label"] = best["method"].map(METHOD_LABELS)
    best.to_csv(TABLE_DIR / "portfolio-best-methods.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))
    sns.barplot(
        data=df,
        x="Risk_Profile",
        y="allocation_distance",
        hue="method_label",
        palette="Set2",
        ax=axes[0],
    )
    axes[0].set_title("Portfolio Suitability by Investor Profile", fontsize=13)
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Allocation Distance (Lower Is Better)")
    style_axes(axes[0])
    axes[0].legend(title="Method", fontsize=8, title_fontsize=9, frameon=False)

    sns.barplot(
        data=df,
        x="Risk_Profile",
        y="sharpe",
        hue="method_label",
        palette="Set2",
        ax=axes[1],
    )
    axes[1].set_title("Sharpe Ratio by Investor Profile", fontsize=13)
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Sharpe Ratio")
    style_axes(axes[1])
    axes[1].legend_.remove()

    fig.tight_layout()
    save_figure(fig, "figure-2-portfolio-results")


def plot_rl_results() -> None:
    overall = pd.read_csv(RESULTS_DIR / "rl_trading" / "rl_policy_overall_summary.csv").copy()
    overall["method_label"] = overall["method"].map(METHOD_LABELS)
    by_profile = pd.read_csv(RESULTS_DIR / "rl_trading" / "rl_policy_summary.csv").copy()
    by_profile["method_label"] = by_profile["method"].map(METHOD_LABELS)
    overall.to_csv(TABLE_DIR / "rl-overall-summary.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))
    sns.barplot(
        data=overall,
        x="method_label",
        y="avg_reward",
        hue="method_label",
        dodge=False,
        legend=False,
        palette="rocket",
        ax=axes[0],
    )
    axes[0].set_title("Policy Comparison in Regime Simulation", fontsize=13)
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Average Reward")
    axes[0].tick_params(axis="x", rotation=18)
    style_axes(axes[0])

    rl_only = by_profile[by_profile["method"] == "rl_policy"]
    sns.barplot(
        data=rl_only,
        x="profile",
        y="sharpe",
        hue="profile",
        dodge=False,
        legend=False,
        palette=["#4c78a8", "#f58518", "#54a24b"],
        ax=axes[1],
    )
    axes[1].set_title("RL Policy Sharpe Ratio by Profile", fontsize=13)
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Sharpe Ratio")
    style_axes(axes[1])

    fig.tight_layout()
    save_figure(fig, "figure-3-rl-results")


def plot_ablation_results() -> None:
    df = pd.read_csv(RESULTS_DIR / "ablation" / "risk_model_ablation.csv").copy()
    df["experiment_label"] = (
        df["experiment"]
        .str.replace("all_features", "All Features", regex=False)
        .str.replace("without_", "Without ", regex=False)
        .str.replace("_", " ", regex=False)
        .str.title()
    )
    df.to_csv(TABLE_DIR / "risk-model-ablation.csv", index=False)

    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    sns.barplot(
        data=df,
        x="experiment_label",
        y="holdout_macro_f1",
        hue="experiment_label",
        dodge=False,
        legend=False,
        palette="viridis",
        ax=ax,
    )
    ax.set_title("Feature-Group Ablation for Investor Profiling", fontsize=13)
    ax.set_xlabel("")
    ax.set_ylabel("Holdout Macro F1")
    ax.tick_params(axis="x", rotation=15)
    ax.set_ylim(0.74, 0.82)
    style_axes(ax)

    fig.tight_layout()
    save_figure(fig, "figure-4-ablation-results")


def plot_historical_backtest_results() -> None:
    df = pd.read_csv(RESULTS_DIR / "historical_backtest" / "historical_backtest_summary.csv").copy()
    df["method_label"] = df["method"].map(METHOD_LABELS)
    df.to_csv(TABLE_DIR / "historical-backtest-summary.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))
    sns.barplot(
        data=df,
        x="profile",
        y="sharpe",
        hue="method_label",
        palette="Set2",
        ax=axes[0],
    )
    axes[0].set_title("Historical Backtest: Sharpe Ratio by Profile", fontsize=13)
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Sharpe Ratio")
    style_axes(axes[0])
    axes[0].legend(title="Method", fontsize=8, title_fontsize=9, frameon=False)

    sns.barplot(
        data=df,
        x="profile",
        y="cagr",
        hue="method_label",
        palette="Set2",
        ax=axes[1],
    )
    axes[1].set_title("Historical Backtest: CAGR by Profile", fontsize=13)
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Compound Annual Growth Rate")
    style_axes(axes[1])
    axes[1].legend_.remove()

    fig.tight_layout()
    save_figure(fig, "figure-5-historical-backtest")


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
        }
    )
    sns.set_theme(style="whitegrid")
    ensure_dirs()
    plot_risk_model_comparison()
    plot_portfolio_results()
    plot_rl_results()
    plot_ablation_results()
    plot_historical_backtest_results()
    print(f"Saved publication figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
