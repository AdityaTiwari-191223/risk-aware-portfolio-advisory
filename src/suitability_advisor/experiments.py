"""Experiment functions. Each returns tidy DataFrames; scripts/ call these and write CSVs."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from .data.generator import PROFILES, TARGET, generate
from .portfolio import allocators as A
from .portfolio import baselines as B
from .portfolio import metrics as M
from .profiling import models as P
from .rl import qlearning as R
from .stats import inference as S

SEED = 42


# ---------------------------------------------------------------- Stage I
def profiling_main(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    X, y = P.features_and_target(df)
    comparison = P.compare_models(X, y, holdout_for_all=True)
    model, X_te, y_te, pred = P.holdout_predictions(X, y)
    f1, lo, hi = P.bootstrap_macro_f1(y_te, pred)
    reps = P.repeated_holdout(X, y)
    per_class = pd.Series(f1_score(y_te, pred, average=None, labels=list(PROFILES)), index=PROFILES, name="f1")
    summary = pd.DataFrame([{"holdout_macro_f1": f1, "ci95_low": lo, "ci95_high": hi, "n_holdout": len(y_te),
                             "repeated_split_mean": reps.mean(), "repeated_split_sd": reps.std(),
                             "repeated_split_min": reps.min(), "repeated_split_max": reps.max()}])
    return {"model_comparison": comparison, "holdout_summary": summary,
            "class_f1": per_class.reset_index().rename(columns={"index": "profile"}), "ablation": P.ablation(X, y)}


def label_robustness(noise_levels=(0.25, 0.55, 0.9, 1.3), n_rows: int = 3000) -> pd.DataFrame:
    """Does the 'simple model wins' result survive a different label rule and different noise?"""
    rows = []
    for rule in ("linear", "nonlinear"):
        for sd in noise_levels:
            df = generate(n_rows=n_rows, seed=SEED, label_rule=rule, label_noise_sd=sd)
            X, y = P.features_and_target(df)
            comp = P.compare_models(X, y, holdout_for_all=True)
            for _, r in comp.iterrows():
                rows.append({"label_rule": rule, "label_noise_sd": sd, "model": r["model"],
                             "cv_macro_f1": r["cv_macro_f1"], "holdout_macro_f1": r["holdout_macro_f1"]})
    return pd.DataFrame(rows)


def ablation_nonlinear() -> pd.DataFrame:
    df = generate(label_rule="nonlinear", label_noise_sd=0.55)
    X, y = P.features_and_target(df)
    return P.ablation(X, y)


# ---------------------------------------------------------------- Stage II
def balanced_sample(df: pd.DataFrame, per_profile: int = 100, seed: int = SEED) -> pd.DataFrame:
    return pd.concat([g.sample(min(len(g), per_profile), random_state=seed) for _, g in df.groupby(TARGET)],
                     ignore_index=True)


def portfolio_comparison(df: pd.DataFrame, per_profile: int = 100) -> pd.DataFrame:
    sample = balanced_sample(df, per_profile)
    rows = []
    for i, r in sample.iterrows():
        prof = r[TARGET]
        for name, fn in A.ALLOCATORS.items():
            w = fn(r)
            viol, flag = M.band_violation(w, prof)
            m = A.portfolio_metrics(w)
            rows.append({"investor": i, "profile": prof, "method": name,
                         "target_distance": M.target_distance(w, r), "midpoint_distance": M.midpoint_distance(w, prof),
                         "band_violation": viol, "violates_band": flag, "crypto_weight": float(w[5]),
                         "expected_return": m["expected_return"], "volatility": m["volatility"], "sharpe": m["sharpe"]})
    return pd.DataFrame(rows)


def portfolio_summary(detail: pd.DataFrame) -> pd.DataFrame:
    return (detail.groupby(["profile", "method"])[["target_distance", "midpoint_distance", "band_violation",
                                                  "violates_band", "crypto_weight", "expected_return", "volatility", "sharpe"]]
            .mean().reset_index())


def portfolio_tests(detail: pd.DataFrame, metric: str = "midpoint_distance") -> pd.DataFrame:
    """Paired comparison of every method against the best one in each profile, with Holm correction."""
    rows = []
    for prof, g in detail.groupby("profile"):
        means = g.groupby("method")[metric].mean()
        best = means.idxmin()
        piv = g.pivot(index="investor", columns="method", values=metric)
        for other in piv.columns:
            if other == best:
                continue
            d, lo, hi, p = S.bootstrap_mean_diff(piv[best], piv[other], paired=True)
            rows.append({"profile": prof, "metric": metric, "best": best, "other": other, "mean_diff": d,
                         "ci_low": lo, "ci_high": hi, "p_bootstrap": p, "p_wilcoxon": S.wilcoxon_p(piv[best], piv[other])})
    out = pd.DataFrame(rows)
    out["p_wilcoxon_holm"] = S.holm(out["p_wilcoxon"])
    out["p_wilcoxon_bh"] = S.benjamini_hochberg(out["p_wilcoxon"])
    out["significant_holm"] = out["p_wilcoxon_holm"] < 0.05
    return out


# ---------------------------------------------------- 'profile first' tests
def misclassification(df: pd.DataFrame, n_per_profile: int = 120) -> dict[str, pd.DataFrame]:
    """What does a wrong profile do to the portfolio, and does profiling beat a single risk number?

    Predictions are out-of-fold (5-fold), so every investor is scored by a model that never saw them.
    Every portfolio is judged against the investor's TRUE profile bands.
    """
    X, y = P.features_and_target(df)
    pred = cross_val_predict(P.make_pipeline(X, "logistic_regression"), X, y,
                             cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
    d = df.copy()
    d["Assigned_Profile"] = pred
    sample = pd.concat([g.sample(n_per_profile, random_state=SEED) for _, g in d.groupby(TARGET)], ignore_index=True)
    single = B.single_gamma_weights()
    rows = []
    for i, r in sample.iterrows():
        true, asg = r[TARGET], r["Assigned_Profile"]
        r_asg = r.copy(); r_asg[TARGET] = asg
        arms = {"oracle_true_profile": A.mean_variance_weights(r),
                "classifier_assigned_profile": A.mean_variance_weights(r_asg),
                "one_size_balanced_for_all": B.one_size_weights(r),
                "single_risk_number": single}
        for arm, w in arms.items():
            viol, flag = M.band_violation(w, true)
            m = A.portfolio_metrics(w)
            rows.append({"investor": i, "true_profile": true, "assigned_profile": asg, "correct": true == asg,
                         "arm": arm, "midpoint_distance": M.midpoint_distance(w, true), "band_violation": viol,
                         "violates_band": flag, "crypto_weight": float(w[5]), "volatility": m["volatility"],
                         "expected_return": m["expected_return"],
                         "equity": M.group_sum(w, "equity") if hasattr(M, "group_sum") else A.group_sum(w, "equity")})
    detail = pd.DataFrame(rows)
    arms_summary = detail.groupby("arm")[["midpoint_distance", "band_violation", "violates_band", "volatility",
                                          "expected_return"]].mean().reset_index()
    cls = detail[detail.arm == "classifier_assigned_profile"]
    by_pair = (cls.groupby(["true_profile", "assigned_profile"])
               .agg(n=("investor", "count"), midpoint_distance=("midpoint_distance", "mean"),
                    band_violation=("band_violation", "mean"), violates_band=("violates_band", "mean"),
                    volatility=("volatility", "mean"), equity=("equity", "mean")).reset_index())
    acc = cls.groupby("correct")[["midpoint_distance", "band_violation", "violates_band", "volatility"]].mean().reset_index()
    return {"arms": arms_summary, "by_true_assigned": by_pair, "correct_vs_wrong": acc, "detail": detail}


# ---------------------------------------------------------------- Stage III
def rl_multi_seed(df: pd.DataFrame, cfg: R.RLConfig, seeds) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Repeat the full RL protocol over several seeds. Returns per-seed reward table and overall summary."""
    per_seed = []
    for s in seeds:
        q, detail, _ = R.run_once(df, cfg, seed=int(s))
        o = R.overall(detail)
        for m, row in o.iterrows():
            per_seed.append({"seed": int(s), "method": m, **row.to_dict()})
    ps = pd.DataFrame(per_seed)
    return ps, ps.groupby("method").mean(numeric_only=True).drop(columns="seed").sort_values("avg_reward", ascending=False)


def rl_seed_tests(per_seed: pd.DataFrame) -> pd.DataFrame:
    piv = per_seed.pivot(index="seed", columns="method", values="avg_reward")
    wins = piv.idxmax(axis=1).value_counts().to_dict()
    rows = []
    for other in [c for c in piv.columns if c != "rl_policy"]:
        d, lo, hi, p = S.bootstrap_mean_diff(piv["rl_policy"], piv[other], paired=True)
        rows.append({"vs": other, "mean_diff": d, "ci_low": lo, "ci_high": hi, "p_bootstrap": p,
                     "p_wilcoxon": S.wilcoxon_p(piv["rl_policy"], piv[other]),
                     "rl_first_seeds": wins.get("rl_policy", 0), "n_seeds": len(piv)})
    out = pd.DataFrame(rows)
    out["p_wilcoxon_holm"] = S.holm(out["p_wilcoxon"])
    out["p_wilcoxon_bh"] = S.benjamini_hochberg(out["p_wilcoxon"])
    return out


# ---------------------------------------------------------------- real-data check (SCF)
def real_data_profiling(path=None) -> dict[str, pd.DataFrame]:
    """Does the profiling stage work on a real household survey? (see data/scf.py for the limits)."""
    from .data import scf
    X, y = scf.load(path) if path else scf.load()
    comparison = P.compare_models(X, y, holdout_for_all=True)
    best = comparison.iloc[0]["model"]
    _, X_te, y_te, pred = P.holdout_predictions(X, y, best)
    f1, lo, hi = P.bootstrap_macro_f1(y_te, pred)
    reps = P.repeated_holdout(X, y, best)
    summary = pd.DataFrame([{"best_model": best, "n": len(y), "holdout_macro_f1": f1, "ci95_low": lo, "ci95_high": hi,
                             "repeated_split_mean": reps.mean(), "repeated_split_sd": reps.std(),
                             "chance_macro_f1": 1 / 3}])
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    rows = []
    for label, drop in [("all_features", [])] + [(f"without_{g}", cols) for g, cols in scf.GROUPS.items()]:
        Xs = X.drop(columns=drop)
        s = P.cross_validate(P.make_pipeline(Xs, best), Xs, y, cv=cv, scoring={"f1": "f1_macro"})
        rows.append({"experiment": label, "n_features": Xs.shape[1], "cv_macro_f1": s["test_f1"].mean()})
    single = []
    for c in X.columns:   # one feature at a time (random forest, so non-linear effects are allowed)
        sc = P.cross_validate(P.make_pipeline(X[[c]], "random_forest"), X[[c]], y, cv=cv, scoring={"f1": "f1_macro"})
        single.append({"feature": c, "cv_macro_f1": sc["test_f1"].mean()})
    single = pd.DataFrame(single).sort_values("cv_macro_f1", ascending=False)
    return {"model_comparison": comparison, "holdout_summary": summary, "ablation": pd.DataFrame(rows),
            "single_feature": single}
