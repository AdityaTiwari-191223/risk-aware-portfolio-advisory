import numpy as np
import pandas as pd
import pytest

from suitability_advisor.backtest import historical as H
from suitability_advisor.data.generator import FEATURE_GROUPS, PROFILES, TARGET, generate
from suitability_advisor.portfolio import allocators as A
from suitability_advisor.portfolio import baselines as B
from suitability_advisor.portfolio import metrics as M
from suitability_advisor.rl import qlearning as R
from suitability_advisor.stats import inference as S


@pytest.fixture(scope="module")
def df():
    return generate(n_rows=300, seed=7)


def test_generator_is_deterministic_and_balanced(df):
    again = generate(n_rows=300, seed=7)
    pd.testing.assert_frame_equal(df, again)
    assert set(df[TARGET]) == set(PROFILES)
    assert df[TARGET].value_counts().min() >= 99          # terciles -> balanced classes


def test_generator_switches_change_labels_not_features():
    a = generate(n_rows=200, seed=3)
    b = generate(n_rows=200, seed=3, label_rule="nonlinear")
    c = generate(n_rows=200, seed=3, label_noise_sd=1.2)
    feat = [col for g in FEATURE_GROUPS.values() for col in g]
    pd.testing.assert_frame_equal(a[feat], b[feat])        # same random stream for features
    pd.testing.assert_frame_equal(a[feat], c[feat])
    assert (a[TARGET] != b[TARGET]).any() and (a[TARGET] != c[TARGET]).any()


def test_feature_groups_cover_all_inputs(df):
    inputs = [c for c in df.columns if c not in (TARGET,) and not c.endswith("_Target_Weight")]
    assert sorted(inputs) == sorted(c for g in FEATURE_GROUPS.values() for c in g)


@pytest.mark.parametrize("name", list(A.ALLOCATORS))
def test_allocators_return_valid_weights(df, name):
    for _, r in df.sample(9, random_state=1).iterrows():
        w = A.ALLOCATORS[name](r)
        assert w.shape == (7,) and np.isclose(w.sum(), 1.0) and (w >= -1e-9).all()


def test_constrained_methods_stay_inside_bands(df):
    for _, r in df.sample(12, random_state=2).iterrows():
        for fn in (A.mean_variance_weights, A.black_litterman_weights):
            _, violated = M.band_violation(fn(r), r[TARGET])
            assert not violated


def test_midpoint_and_violation_metrics():
    prof = "Balanced"
    w = np.array([0.30, 0.15, 0.30, 0.07, 0.05, 0.03, 0.10])   # equity .52, bonds .30, cash .10
    assert M.midpoint_distance(w, prof) == pytest.approx(abs(.52 - .525) + abs(.30 - .30) + abs(.10 - .085))
    assert M.band_violation(w, prof) == (0.0, False)
    bad = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0])
    total, flag = M.band_violation(bad, prof)
    assert flag and total > 1


def test_profile_free_baselines(df):
    w = B.single_gamma_weights()
    assert np.isclose(w.sum(), 1.0)
    assert np.isclose(B.one_size_weights(df.iloc[0]).sum(), 1.0)


def test_defensive_shift_moves_weight_out_of_equity():
    w = np.array([0.4, 0.2, 0.2, 0.05, 0.05, 0.02, 0.08]); w = w / w.sum()
    s = R.defensive_shift(w, "Conservative")
    assert np.isclose(s.sum(), 1.0) and s[0] + s[1] < w[0] + w[1] and s[2] > w[2] and s[6] > w[6]


def test_rl_runs_end_to_end_and_is_reproducible(df):
    cfg = R.RLConfig(episodes=20, eval_episodes=6, horizon=6, sample_size=30, common_random_numbers=True)
    q1, d1, _ = R.run_once(df, cfg, seed=1)
    q2, d2, _ = R.run_once(df, cfg, seed=1)
    pd.testing.assert_frame_equal(d1, d2)
    assert set(d1["method"]) == set(R.ACTION_NAMES) | {"rl_policy"}


def test_annualization_modes():
    assert R._annualize(1.05, 24, "legacy") == pytest.approx(0.05)
    assert R._annualize(1.05, 24, "corrected") == pytest.approx(1.05 ** 0.5 - 1)


def test_multiple_comparison_corrections():
    p = np.array([0.01, 0.04, 0.03, 0.20])
    assert np.allclose(S.holm(p), [0.04, 0.09, 0.09, 0.20])
    bh = S.benjamini_hochberg(p)
    assert (bh >= p - 1e-12).all() and bh.max() <= 1


def test_historical_helpers_on_synthetic_returns(df):
    rng = np.random.default_rng(0)
    idx = pd.date_range("2019-01-31", periods=60, freq="ME")
    ret = pd.DataFrame(rng.normal(0.006, 0.04, (60, 7)), index=idx, columns=H.TICKERS)
    out = H.run(ret, df, bootstrap_samples=100)
    assert {"summary", "compliance", "tests"} <= set(out)
    assert out["summary"]["max_drawdown"].between(0, 1).all()


def test_scf_loader_collapses_implicates(tmp_path):
    from suitability_advisor.data import scf
    rows = []
    for hh in range(6):                     # 6 households x 5 implicates, consecutive row numbers
        for k in range(5):
            rows.append({"Unnamed: 0": hh * 5 + k, "AGE07": 40 + hh, "EDCL07": 3, "MARRIED07": 1, "KIDS07": 1,
                         "LIFECL07": 3, "OCCAT107": 1, "INCOME07": 1e5 + k, "RISK07": 2, "WSAVED07": 2, "SPENDMOR07": 3,
                         "NETWORTH07": 5e5 + k, "TrueRiskTol": 1.0 + hh + 0.1 * k})
    path = tmp_path / "scf.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    X, y = scf.load(path)
    assert len(X) == 6 and len(y) == 6      # one row per household, not 30
    assert set(y) <= set(scf.LABELS)
