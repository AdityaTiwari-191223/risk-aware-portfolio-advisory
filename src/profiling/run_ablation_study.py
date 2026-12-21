import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

from train_risk_model import TARGET_COLUMN, build_preprocessor, load_dataset, select_features


FEATURE_GROUPS = {
    "demographic": ["Age", "Dependents"],
    "financial": ["Annual_Income", "Savings", "Savings_Rate", "Emergency_Fund_Months", "Debt_to_Income"],
    "behavioral": ["Risk_Tolerance", "Loss_Aversion", "Overconfidence", "Recency_Bias", "Liquidity_Needs"],
    "investment": [
        "Investment_Experience",
        "Investment_Horizon_Years",
        "Market_Knowledge",
        "Stock_Market_Exposure",
        "Crypto_Investment",
        "Real_Estate_Investment",
        "Alternative_Assets",
        "Portfolio_Diversification",
    ],
}


def evaluate_subset(X: pd.DataFrame, y: pd.Series, label: str) -> dict:
    model = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)
    pipeline = Pipeline([("preprocessor", build_preprocessor(X)), ("model", model)])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_validate(
        pipeline,
        X,
        y,
        cv=cv,
        scoring={"macro_f1": "f1_macro", "balanced_accuracy": "balanced_accuracy"},
    )

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)

    return {
        "experiment": label,
        "num_features": int(X.shape[1]),
        "cv_macro_f1_mean": round(float(scores["test_macro_f1"].mean()), 4),
        "cv_balanced_accuracy_mean": round(float(scores["test_balanced_accuracy"].mean()), 4),
        "holdout_macro_f1": round(float(f1_score(y_test, preds, average="macro")), 4),
        "holdout_balanced_accuracy": round(float(balanced_accuracy_score(y_test, preds)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run feature-group ablation for investor risk profiling.")
    parser.add_argument("--dataset", type=Path, required=True, help="Path to the investor dataset CSV.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for ablation outputs.")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    df = load_dataset(args.dataset)
    X, _ = select_features(df)
    y = df[TARGET_COLUMN]

    experiments = []
    experiments.append(evaluate_subset(X, y, "all_features"))

    for group_name, group_columns in FEATURE_GROUPS.items():
        remaining = X.drop(columns=[column for column in group_columns if column in X.columns])
        experiments.append(evaluate_subset(remaining, y, f"without_{group_name}"))

    ablation_df = pd.DataFrame(experiments).sort_values("holdout_macro_f1", ascending=False)
    ablation_df.to_csv(args.output_dir / "risk_model_ablation.csv", index=False)

    with (args.output_dir / "risk_model_ablation.json").open("w", encoding="utf-8") as file:
        json.dump(ablation_df.to_dict(orient="records"), file, indent=2)

    print(ablation_df.to_string(index=False))


if __name__ == "__main__":
    main()
