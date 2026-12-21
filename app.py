"""
Streamlit demo for the Risk-Aware Portfolio Advisory pipeline.

Lets a user enter investor characteristics, see which risk profile a
logistic-regression model (trained on the project's synthetic dataset)
assigns them, compare the four candidate portfolio-construction methods,
and see which action the trained Q-learning policy would pick under a
chosen market scenario.

IMPORTANT: this app is trained entirely on SYNTHETIC data (see
data_generation/generate_synthetic_investor_data.py) and is a research
demo, not financial advice.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.data_generation.generate_synthetic_investor_data import sample_population
from src.profiling.train_risk_model import build_preprocessor, select_features, TARGET_COLUMN
from src.portfolio.portfolio_baselines import (
    ASSETS,
    heuristic_weights,
    mean_variance_weights,
    black_litterman_weights,
    risk_parity_weights,
    group_sum,
)
from src.rl.rl_trading_layer import discretize_state, defensive_shift, ACTION_NAMES, parse_state_key

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

st.set_page_config(page_title="Risk-Aware Portfolio Advisory — Demo", layout="wide")

METHOD_LABELS = {
    "heuristic_profile": "Heuristic",
    "heuristic": "Heuristic",
    "mean_variance": "Mean-Variance",
    "black_litterman": "Black-Litterman",
    "risk_parity": "Risk Parity",
    "defensive_shift": "Defensive Shift",
}


@st.cache_resource
def get_trained_classifier():
    """Train the logistic-regression risk-profiling model on synthetic data (cheap, <1s)."""
    df = sample_population(n_rows=3000, seed=42)
    X, _ = select_features(df)
    y = df[TARGET_COLUMN]
    model = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)
    pipeline = Pipeline([("preprocessor", build_preprocessor(X)), ("model", model)])
    pipeline.fit(X, y)
    return pipeline, X.columns.tolist()


@st.cache_resource
def get_q_table():
    path = Path(__file__).resolve().parent / "results" / "rl_trading" / "q_table.json"
    if not path.exists():
        return {}
    with path.open() as f:
        raw = json.load(f)
    return {parse_state_key(k): np.array(v) for k, v in raw.items()}


def clip01(x: float) -> float:
    return float(np.clip(x, 0.0, 1.0))


def derive_target_weights(risk_tolerance, stock_market_exposure, liquidity_needs, loss_aversion):
    """Deterministic core of the synthetic generator's target-weight formula (noise-free)."""
    equity = clip01(0.22 + 0.42 * risk_tolerance + 0.18 * stock_market_exposure - 0.12 * liquidity_needs)
    bonds = clip01(0.55 - 0.32 * risk_tolerance + 0.10 * loss_aversion)
    cash = clip01(1 - equity - bonds)
    total = equity + bonds + cash
    return equity / total, bonds / total, cash / total


st.title("Risk-Aware Portfolio Advisory — Interactive Demo")
st.caption(
    "Companion demo for *Risk-Aware Portfolio Advisory with Investor Profiling, "
    "Black-Litterman Allocation, and Reinforcement Learning*. "
    "Trained entirely on synthetic investor data — research demo, not financial advice."
)

pipeline, feature_columns = get_trained_classifier()
q_table = get_q_table()

st.header("1. Investor Profile")
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Demographics & Finances")
    age = st.slider("Age", 21, 70, 38)
    dependents = st.slider("Dependents", 0, 4, 1)
    annual_income = st.number_input("Annual income ($)", 25000, 300000, 95000, step=1000)
    savings = st.number_input("Total savings ($)", 2000, 1200000, 60000, step=1000)
    savings_rate = st.slider("Savings rate", 0.0, 1.0, 0.20)
    emergency_fund_months = st.slider("Emergency fund (months of expenses)", 0.0, 24.0, 5.0)
    debt_to_income = st.slider("Debt-to-income ratio", 0.0, 1.0, 0.25)

with col2:
    st.subheader("Behavioral Profile")
    risk_tolerance = st.slider("Risk tolerance", 0.0, 1.0, 0.5)
    loss_aversion = st.slider("Loss aversion", 0.0, 1.0, 0.5)
    overconfidence = st.slider("Overconfidence", 0.0, 1.0, 0.3)
    recency_bias = st.slider("Recency bias", 0.0, 1.0, 0.5)
    liquidity_needs = st.slider("Liquidity needs", 0.0, 1.0, 0.3)

with col3:
    st.subheader("Investment Profile")
    investment_experience = st.slider("Investment experience (years)", 0, 35, 8)
    investment_horizon_years = st.slider("Investment horizon (years)", 1.0, 35.0, 12.0)
    market_knowledge = st.slider("Market knowledge (0-10)", 0.0, 10.0, 5.0)
    stock_market_exposure = st.slider("Stock market exposure", 0.0, 1.0, 0.4)
    crypto_investment = st.slider("Crypto interest", 0.0, 1.0, 0.1)
    real_estate_investment = st.slider("Real estate interest", 0.0, 1.0, 0.15)
    alternative_assets = st.slider("Alternative assets interest", 0.0, 1.0, 0.1)
    portfolio_diversification = st.slider("Current diversification", 0.0, 1.0, 0.4)

st.header("2. Market Scenario (for the RL policy)")
mcol1, mcol2, mcol3 = st.columns(3)
with mcol1:
    momentum = st.select_slider("Recent momentum", options=[-0.03, -0.01, 0.0, 0.01, 0.03], value=0.0)
with mcol2:
    volatility = st.select_slider("Recent realized volatility", options=[0.02, 0.04, 0.06, 0.08, 0.10], value=0.06)
with mcol3:
    drawdown = st.select_slider("Current drawdown from peak", options=[0.0, 0.03, 0.06, 0.10, 0.15], value=0.0)

if st.button("Get Recommendation", type="primary"):
    raw_row = {
        "Age": age,
        "Annual_Income": annual_income,
        "Savings": savings,
        "Savings_Rate": savings_rate,
        "Emergency_Fund_Months": emergency_fund_months,
        "Debt_to_Income": debt_to_income,
        "Dependents": dependents,
        "Investment_Experience": investment_experience,
        "Investment_Horizon_Years": investment_horizon_years,
        "Market_Knowledge": market_knowledge,
        "Risk_Tolerance": risk_tolerance,
        "Loss_Aversion": loss_aversion,
        "Overconfidence": overconfidence,
        "Recency_Bias": recency_bias,
        "Liquidity_Needs": liquidity_needs,
        "Stock_Market_Exposure": stock_market_exposure,
        "Crypto_Investment": crypto_investment,
        "Real_Estate_Investment": real_estate_investment,
        "Alternative_Assets": alternative_assets,
        "Portfolio_Diversification": portfolio_diversification,
    }
    X_input = pd.DataFrame([raw_row])[feature_columns]
    predicted_profile = pipeline.predict(X_input)[0]
    proba = pipeline.predict_proba(X_input)[0]
    classes = pipeline.named_steps["model"].classes_

    st.header("3. Predicted Risk Profile")
    pcol1, pcol2 = st.columns([1, 2])
    with pcol1:
        st.metric("Predicted profile", predicted_profile)
    with pcol2:
        proba_df = pd.DataFrame({"Profile": classes, "Probability": proba}).set_index("Profile")
        st.bar_chart(proba_df)

    eq_t, bond_t, cash_t = derive_target_weights(risk_tolerance, stock_market_exposure, liquidity_needs, loss_aversion)
    portfolio_row = pd.Series({
        **raw_row,
        "Risk_Profile": predicted_profile,
        "Equity_Target_Weight": eq_t,
        "Bond_Target_Weight": bond_t,
        "Cash_Target_Weight": cash_t,
    })

    st.header("4. Candidate Portfolio Allocations")
    methods = {
        "heuristic_profile": heuristic_weights,
        "mean_variance": mean_variance_weights,
        "black_litterman": black_litterman_weights,
        "risk_parity": risk_parity_weights,
    }
    alloc_table = {}
    for name, fn in methods.items():
        w = fn(portfolio_row)
        alloc_table[METHOD_LABELS[name]] = w
    alloc_df = pd.DataFrame(alloc_table, index=ASSETS)
    st.bar_chart(alloc_df)
    st.dataframe(alloc_df.style.format("{:.1%}"))

    st.info(
        "Per the paper's significance-tested results: for **Balanced** and **Conservative** "
        "profiles, the Heuristic allocator is robustly the best fit (p < 0.0001 vs. every "
        "alternative). For **Aggressive** profiles, Mean-Variance has a modest edge that does "
        "not robustly clear the 95% significance threshold."
    )

    st.header("5. RL Policy Recommendation (trained Q-table)")
    bl_weights = methods["black_litterman"](portfolio_row)
    candidate_weights = [
        methods["heuristic_profile"](portfolio_row),
        methods["mean_variance"](portfolio_row),
        bl_weights,
        methods["risk_parity"](portfolio_row),
        defensive_shift(bl_weights, predicted_profile),
    ]
    state = discretize_state(momentum, volatility, drawdown, predicted_profile)
    if state in q_table:
        action_idx = int(np.argmax(q_table[state]))
        st.success(f"Learned policy selects: **{METHOD_LABELS.get(ACTION_NAMES[action_idx], ACTION_NAMES[action_idx])}**")
        q_values = pd.DataFrame({
            "Policy": [METHOD_LABELS.get(a, a) for a in ACTION_NAMES],
            "Learned Q-value": q_table[state],
        }).set_index("Policy")
        st.bar_chart(q_values)
    else:
        st.warning(
            "This exact (profile, momentum, volatility, drawdown) state was never visited during "
            "training, so the learned Q-table has no preference here. This is an honest limitation "
            "of a small tabular Q-learning agent over a discretized state space (see the paper's "
            "Limitations section) — a deeper/continuous-state RL agent would generalize across states "
            "rather than requiring each one to be visited explicitly."
        )

st.divider()
st.caption(
    "Source: github.com/AdityaTiwari-191223/risk-aware-portfolio-advisory · "
    "Investor data is fully synthetic. Market scenario uses a simulated regime model, not live prices."
)