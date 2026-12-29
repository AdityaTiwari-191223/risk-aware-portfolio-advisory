# Repository release-readiness audit

**Audit date:** 30 December 2026  
**Branch:** `main` (PR #6 merged)  
**Release-preparation commit:** `936e3541cff1ebff715d644e25e3f70ddbc33884`

## Executive decision

**Repository software package: CI-verified; versioned archival release still pending. The manuscript is intentionally out of scope and is not included in this code repository.**

This document assesses only the code, data/evidence artifacts, documentation, tests, demo, and release packaging in this repository. The manuscript, title page, cover letter, and journal upload files are maintained and submitted separately; they are not expected in this repository. Where earlier audit text conflicts with current evidence, use `MANUSCRIPT_ARTIFACT_RECOVERY.md` for research traceability. A green CI run does not establish full scientific reproduction.

## 1. Repository and CI

GitHub Actions completed successfully on the merged release-preparation commit `936e3541cff1ebff715d644e25e3f70ddbc33884`. The Python 3.10 and 3.12 matrix jobs passed, including the Streamlit demo smoke test; the transaction-cost figure-generation job also passed. The declared support range is Python 3.10–3.12. This verifies installation, automated tests and figure generation only; it does not rerun every experiment or validate every manuscript number.

## 2. Historical Table 9

The corrected manuscript values are supported by the committed 86-observation monthly-return snapshot (February 2019–March 2026) and committed average portfolio weights:

| Profile | Best method | CAGR | Sharpe | Maximum drawdown |
|---|---|---:|---:|---:|
| Aggressive | Mean-variance | 0.1193 | 0.7709 | 0.2192 |
| Balanced | Risk parity | 0.1048 | 0.7321 | 0.1814 |
| Conservative | Risk parity | 0.0691 | 0.6702 | 0.1218 |

The snapshot is a separate, committed evidence source. It is not the missing legacy `data/raw/monthly_returns.csv`. The legacy `results/historical/summary.csv` is preserved and must not be cited as the source of these corrected values. The metadata distinguishes the price-download window (January 2019 to the exclusive April 2026 boundary) from the return-observation window (February 2019 to March 2026).

**Boundary:** this supports the corrected return-path metrics, not a claim that every historical statistical test or the original manuscript-era historical pipeline has been independently reproduced.

## 3. Reinforcement-learning evidence

Keep these experiments distinct:

- **Table 7:** archived single-Q-table evaluation. The saved Q-table is present. The exact original episode-level log is not available in the repository; the manuscript-era result is therefore archived evidence with partial supporting reproduction, not a fully regenerated experiment.
- **Table 7A / corrected CRN analysis:** separate 25-seed paired experiment. RL has higher mean composite reward in 16/25 seeds; mean paired reward difference 0.000475; 95% paired-bootstrap CI 0.000066–0.000869; Holm-adjusted Wilcoxon p = 0.04215. The reward advantage is small and does not establish superior cumulative return or Sharpe; turnover is materially higher.
- The earlier 17/25 and p = 0.045 claim is not a verified current result and must not be restored to the submission manuscript.


## 4. Transaction-cost sensitivity: 50-bp experiments

The repository contains two distinct ten-seed experiments under `results/rl/`: evaluation-only (the archived policy is evaluated with 50-bp slippage and is not retrained) and retrained (the policy is retrained under the 50-bp assumption). These are not the archived single-run Table 7 and are not the 25-seed CRN Table 7A.

| Metric | Evaluation-only RL | Evaluation-only Black–Litterman | Retrained RL | Retrained Black–Litterman |
|---|---:|---:|---:|---:|
| Mean reward | 0.02852 | 0.02944 | 0.02987 | 0.02944 |
| Mean cumulative return | 0.0235419 | 0.0477207 | 0.0308461 | 0.0477207 |
| Mean Sharpe | -0.2101 | -0.0296 | -0.1603 | -0.0296 |
| Mean turnover | 0.1874984 | 0.0223696 | 0.1344597 | 0.0223696 |

For evaluation-only, RL has higher reward in 2/10 seeds; mean paired reward difference (RL minus Black–Litterman) is -0.0009271140, 95% paired-bootstrap CI [-0.0015911789, -0.0001352922], and paired Wilcoxon p = 0.08398. For retrained, RL has higher reward in 6/10 seeds; mean paired difference is +0.0004231224, 95% paired-bootstrap CI [-0.0000647961, 0.0009229726], and paired Wilcoxon p = 0.19336. The evaluation-only bootstrap interval and Wilcoxon test do not give the same inferential signal; report this method dependence rather than making an unqualified significance claim. Neither setting establishes a reliable RL reward advantage, and neither supports investment-performance superiority: RL has lower mean cumulative return and Sharpe and substantially higher turnover in both settings.

**Required manuscript action:** replace the older single-seed Section 6.4.2 narrative and Figure 14 only if the authors select these 10-seed experiments as the manuscript's transaction-cost analysis. Figure 14 should then show (a) paired reward differences and 95% paired-bootstrap intervals for the two settings, (b) mean cumulative return, and (c) mean turnover. Keep the 10-seed experiment separate from Table 7 and Table 7A. The source files are `cost50_eval_only_summary.csv`, `cost50_eval_only_tests.csv`, `cost50_retrained_summary.csv`, `cost50_retrained_tests.csv`, and their two per-seed CSV files.

## 5. Repository release checklist

The following are repository-release tasks, not manuscript-upload requirements:

- [x] Merge the cleanup and demo changes into `main`.
- [x] Keep a clear project description, research-only disclaimer, installation instructions, experiment commands, and demo instructions in the README.
- [x] Keep citation metadata (`CITATION.cff`), licence, tests, CI workflow, source, scripts, documentation, and research result evidence in the repository.
- [x] Preserve the archived historical and RL evidence, and document the limitations of reproduction.
- [x] Remove byte-identical duplicate cost-50 CSV copies and unused empty-directory placeholders without deleting canonical evidence.
- [x] Add a local synthetic-data Streamlit demo with a CI smoke test.
- [ ] Create a versioned GitHub release and verify its source archive against the intended release commit.
- [ ] Optionally deposit the exact release archive in Zenodo and add the DOI only after the deposit exists.
- [ ] Re-run CI on the final release commit and record the release tag and commit in the README.

A GitHub repository URL is useful for source access but is not itself a versioned archival DOI. Do not invent or imply a DOI before a deposit has been created.

## 6. Scope boundary

The paper is not part of this repository and should not be added. The manuscript, title page, figures intended for journal upload, cover letter, and other journal-specific submission documents should be submitted separately through the journal's submission system. This repository should contain only the software and research artifacts needed to understand, cite, and reproduce the work, subject to the documented data-availability restrictions.

The numerical evidence notes in Sections 2–4 remain because they explain what the committed result files support and where reproduction is partial. They are research traceability documentation, not a request to upload the paper into GitHub.

## 7. Repository readiness decision

The repository is a cleaned, CI-verified research codebase with a local synthetic-data demo. It is not yet a fully archived versioned release until the release checklist above is completed. Do not describe it as fully reproducible for every experiment: the full regeneration of all archived experiments has not been established, and the limitations in Sections 2–4 must remain visible.
