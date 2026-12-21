import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC


RANDOM_STATE = 42
TARGET_COLUMN = "Risk_Profile"
LEAKAGE_SUFFIXES = ("_Target_Weight",)


def load_dataset(dataset_path: Path) -> pd.DataFrame:
    df = pd.read_csv(dataset_path)
    df.columns = [column.strip() for column in df.columns]

    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Expected target column '{TARGET_COLUMN}' in {dataset_path}")

    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(str).str.strip().str.capitalize()
    return df


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_columns = X.select_dtypes(include="number").columns.tolist()
    categorical_columns = [column for column in X.columns if column not in numeric_columns]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_columns),
            ("categorical", categorical_pipeline, categorical_columns),
        ]
    )


def build_candidate_models() -> dict:
    return {
        "logistic_regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
        ),
        "svm_rbf": SVC(
            kernel="rbf",
            class_weight="balanced",
            probability=False,
            random_state=RANDOM_STATE,
        ),
    }


def evaluate_candidates(X: pd.DataFrame, y: pd.Series) -> list[dict]:
    preprocessor = build_preprocessor(X)
    cross_validator = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "accuracy": "accuracy",
        "balanced_accuracy": "balanced_accuracy",
        "macro_f1": "f1_macro",
        "weighted_f1": "f1_weighted",
    }

    rows = []
    for model_name, estimator in build_candidate_models().items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", estimator),
            ]
        )
        scores = cross_validate(
            pipeline,
            X,
            y,
            cv=cross_validator,
            scoring=scoring,
            n_jobs=None,
        )
        rows.append(
            {
                "model": model_name,
                "cv_accuracy_mean": scores["test_accuracy"].mean(),
                "cv_accuracy_std": scores["test_accuracy"].std(),
                "cv_balanced_accuracy_mean": scores["test_balanced_accuracy"].mean(),
                "cv_balanced_accuracy_std": scores["test_balanced_accuracy"].std(),
                "cv_macro_f1_mean": scores["test_macro_f1"].mean(),
                "cv_macro_f1_std": scores["test_macro_f1"].std(),
                "cv_weighted_f1_mean": scores["test_weighted_f1"].mean(),
                "cv_weighted_f1_std": scores["test_weighted_f1"].std(),
            }
        )

    rows.sort(key=lambda row: row["cv_macro_f1_mean"], reverse=True)
    return rows


def fit_best_model(X_train: pd.DataFrame, y_train: pd.Series, model_name: str) -> Pipeline:
    preprocessor = build_preprocessor(X_train)
    estimator = build_candidate_models()[model_name]
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", estimator),
        ]
    )
    pipeline.fit(X_train, y_train)
    return pipeline


def save_feature_importance(
    fitted_pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    output_path: Path,
) -> None:
    importance = permutation_importance(
        fitted_pipeline,
        X_test,
        y_test,
        n_repeats=10,
        random_state=RANDOM_STATE,
        scoring="f1_macro",
    )

    feature_names = fitted_pipeline.named_steps["preprocessor"].get_feature_names_out()
    feature_table = (
        pd.DataFrame(
            {
                "feature": feature_names,
                "importance_mean": importance.importances_mean,
                "importance_std": importance.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )
    feature_table.to_csv(output_path, index=False)


def summarize_dataset(df: pd.DataFrame) -> dict:
    target_distribution = df[TARGET_COLUMN].value_counts().to_dict()
    summary = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing_values": int(df.isna().sum().sum()),
        "class_distribution": target_distribution,
    }
    return summary


def select_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    leakage_columns = [
        column
        for column in df.columns
        if column != TARGET_COLUMN and any(column.endswith(suffix) for suffix in LEAKAGE_SUFFIXES)
    ]
    X = df.drop(columns=[TARGET_COLUMN, *leakage_columns])
    return X, leakage_columns


def save_metrics(
    y_test: pd.Series,
    predictions: np.ndarray,
    output_path: Path,
    best_model_name: str,
    dataset_summary: dict,
    excluded_columns: list[str],
) -> None:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test,
        predictions,
        labels=sorted(y_test.unique()),
        zero_division=0,
    )
    per_class_metrics = []
    for label, p, r, f, s in zip(sorted(y_test.unique()), precision, recall, f1, support):
        per_class_metrics.append(
            {
                "label": label,
                "precision": round(float(p), 4),
                "recall": round(float(r), 4),
                "f1_score": round(float(f), 4),
                "support": int(s),
            }
        )

    metrics = {
        "dataset_summary": dataset_summary,
        "selected_model": best_model_name,
        "excluded_columns": excluded_columns,
        "holdout_accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "holdout_balanced_accuracy": round(float(balanced_accuracy_score(y_test, predictions)), 4),
        "holdout_macro_f1": round(float(f1_score(y_test, predictions, average="macro")), 4),
        "holdout_weighted_f1": round(float(f1_score(y_test, predictions, average="weighted")), 4),
        "per_class_metrics": per_class_metrics,
        "classification_report": classification_report(y_test, predictions, output_dict=True, zero_division=0),
    }

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate investor risk profiling models.")
    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="Path to a CSV file containing investor features and a Risk_Profile target column.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where evaluation artefacts will be written.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of the dataset reserved for holdout evaluation.",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    df = load_dataset(args.dataset)
    dataset_summary = summarize_dataset(df)
    X, leakage_columns = select_features(df)
    y = df[TARGET_COLUMN]

    candidate_results = evaluate_candidates(X, y)
    candidate_df = pd.DataFrame(candidate_results)
    candidate_df.to_csv(args.output_dir / "model_comparison.csv", index=False)

    best_model_name = candidate_results[0]["model"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    fitted_pipeline = fit_best_model(X_train, y_train, best_model_name)
    predictions = fitted_pipeline.predict(X_test)

    labels = sorted(y.unique())
    confusion = confusion_matrix(y_test, predictions, labels=labels)
    confusion_df = pd.DataFrame(confusion, index=labels, columns=labels)
    confusion_df.to_csv(args.output_dir / "confusion_matrix.csv")

    save_metrics(
        y_test=y_test,
        predictions=predictions,
        output_path=args.output_dir / "metrics.json",
        best_model_name=best_model_name,
        dataset_summary=dataset_summary,
        excluded_columns=leakage_columns,
    )
    save_feature_importance(
        fitted_pipeline=fitted_pipeline,
        X_test=X_test,
        y_test=y_test,
        output_path=args.output_dir / "feature_importance.csv",
    )

    print(f"Dataset: {args.dataset}")
    print(f"Selected model: {best_model_name}")
    print(candidate_df.to_string(index=False))
    print("\nHoldout classification report:")
    print(classification_report(y_test, predictions, zero_division=0))


if __name__ == "__main__":
    main()
