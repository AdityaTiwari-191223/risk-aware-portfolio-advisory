# Experimental protocol

## Scope

The primary study is a controlled research prototype built around synthetic investor profiles and a simulated market. Its results measure behaviour under the implemented generator, allocation assumptions, reward function and simulated environment. They should not be generalized to live portfolios or treated as evidence of investment returns.

## Stage I — investor profiling

The package compares logistic regression, random forest and RBF-SVM. Evaluation includes cross-validation, a held-out test split, feature-group ablations, label-noise sweeps and a non-linear label-rule sensitivity check. Because the synthetic labels are generated from a known rule, these experiments assess recovery of that rule rather than agreement with an independently observed adviser suitability decision.

The optional SCF check uses household financial data and a portfolio-based proxy for risk tolerance. That proxy is not an adviser-issued suitability label. The SCF file contains multiple imputations; household-level grouping is required to avoid placing imputations of the same household across train and test partitions.

## Stage II — portfolio construction

The framework compares heuristic, mean-variance, Black–Litterman and risk-parity allocators. Suitability is evaluated using profile-conditioned target bands and multiple metrics, including distance to band midpoint, distance to target weights and band violations. A ranking under one metric must not be presented as universal superiority under all suitability definitions.

## Stage III — constrained RL selection

Tabular Q-learning selects among five pre-defined candidate policies. It does not directly optimize unconstrained asset weights. The main protocol uses multiple random seeds and common random numbers so competing policies are evaluated under matched investors, regimes and shocks. Sensitivity experiments vary transaction costs, retraining assumptions, switching thresholds, risk penalties, turnover penalties and diversification rewards.

The discretized state space is only partially visited. The archived state-coverage result reports 38 of 81 states visited, with decisions concentrated in the lowest volatility bin. This limits claims about generalization to unvisited states.

## Statistical analysis

The analysis includes bootstrap intervals, paired Wilcoxon tests and Holm / Benjamini–Hochberg adjustments where implemented. Report effect sizes and uncertainty alongside p-values. A small p-value does not establish practical significance, live-market validity or robustness to a different reward specification.

## Historical-return check

The historical check is a separate path-level analysis using fixed portfolio weights. It does not model periodic rebalancing or transaction costs. The risk limits are illustrative and require a defensible calibration before they can support a substantive suitability claim.
