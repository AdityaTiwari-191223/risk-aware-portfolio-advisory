"""Stage I: investor profiling (model comparison, holdout evaluation, ablation, intervals)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from ..data.generator import FEATURE_GROUPS, TARGET

SEED = 42


def features_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    leak = [c for c in df.columns if c.endswith("_Target_Weight")]
    return df.drop(columns=[TARGET, *leak]), df[TARGET].astype(str)


def preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num = X.select_dtypes(include="number").columns.tolist()
    cat = [c for c in X.columns if c not in num]
    return ColumnTransformer([
        ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num),
        ("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                  ("encoder", OneHotEncoder(handle_unknown="ignore"))]), cat),
    ])


def candidates() -> dict:
    return {
        "logistic_regression": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED),
        "random_forest": RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", random_state=SEED),
        "svm_rbf": SVC(kernel="rbf", class_weight="balanced", random_state=SEED),
    }


def make_pipeline(X: pd.DataFrame, name: str) -> Pipeline:
    return Pipeline([("preprocessor", preprocessor(X)), ("model", candidates()[name])])


def compare_models(X: pd.DataFrame, y: pd.Series, holdout_for_all: bool = True, test_size: float = 0.2) -> pd.DataFrame:
    """Cross-validated scores for every candidate and, optionally, holdout scores for every candidate."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=SEED, stratify=y)
    rows = []
    for name in candidates():
        s = cross_validate(make_pipeline(X, name), X, y, cv=cv,
                           scoring={"acc": "accuracy", "bal": "balanced_accuracy", "f1": "f1_macro"})
        row = {"model": name, "cv_macro_f1": s["test_f1"].mean(), "cv_macro_f1_sd": s["test_f1"].std(),
               "cv_balanced_accuracy": s["test_bal"].mean(), "cv_accuracy": s["test_acc"].mean()}
        if holdout_for_all:
            p = make_pipeline(X, name).fit(X_tr, y_tr).predict(X_te)
            row.update(holdout_macro_f1=f1_score(y_te, p, average="macro"),
                       holdout_balanced_accuracy=balanced_accuracy_score(y_te, p),
                       holdout_accuracy=accuracy_score(y_te, p))
        rows.append(row)
    return pd.DataFrame(rows).sort_values("cv_macro_f1", ascending=False).reset_index(drop=True)


def holdout_predictions(X: pd.DataFrame, y: pd.Series, name: str = "logistic_regression", test_size: float = 0.2):
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=SEED, stratify=y)
    model = make_pipeline(X, name).fit(X_tr, y_tr)
    return model, X_te, y_te, model.predict(X_te)


def bootstrap_macro_f1(y_true, y_pred, n_boot: int = 2000, seed: int = SEED) -> tuple[float, float, float]:
    """Point estimate and 95% bootstrap interval for holdout macro-F1."""
    rng = np.random.default_rng(seed)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    n = len(y_true)
    draws = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        draws[i] = f1_score(y_true[idx], y_pred[idx], average="macro")
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(f1_score(y_true, y_pred, average="macro")), float(lo), float(hi)


def repeated_holdout(X: pd.DataFrame, y: pd.Series, name: str = "logistic_regression", n_splits: int = 30) -> np.ndarray:
    """Macro-F1 over many random 80/20 splits, to show how much a single split can vary."""
    scores = []
    for s in range(n_splits):
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=1000 + s, stratify=y)
        scores.append(f1_score(y_te, make_pipeline(X, name).fit(X_tr, y_tr).predict(X_te), average="macro"))
    return np.array(scores)


def ablation(X: pd.DataFrame, y: pd.Series, name: str = "logistic_regression") -> pd.DataFrame:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []
    for label, drop in [("all_features", [])] + [(f"without_{g}", cols) for g, cols in FEATURE_GROUPS.items()]:
        Xs = X.drop(columns=[c for c in drop if c in X.columns])
        s = cross_validate(make_pipeline(Xs, name), Xs, y, cv=cv, scoring={"f1": "f1_macro", "bal": "balanced_accuracy"})
        _, _, y_te, p = holdout_predictions(Xs, y, name)
        rows.append({"experiment": label, "n_features": Xs.shape[1], "cv_macro_f1": s["test_f1"].mean(),
                     "holdout_macro_f1": f1_score(y_te, p, average="macro"),
                     "holdout_balanced_accuracy": balanced_accuracy_score(y_te, p)})
    return pd.DataFrame(rows)
