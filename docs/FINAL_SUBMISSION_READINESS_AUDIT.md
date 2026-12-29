# Final submission-readiness audit

**Audit date:** 29 December 2026  
**Branch:** `main`  
**Audited commit:** `d4cca130d14a5722ea27b148f35eec4077428d80`

## Executive decision

**Repository software package: CI-verified. Manuscript/submission package: not yet certified ready for journal upload.**

This document is the current consolidated readiness record. Where earlier audit text conflicts with the current evidence, use the current evidence mapping in `MANUSCRIPT_ARTIFACT_RECOVERY.md` and the explicit limitations below. A green CI run does not establish scientific reproduction or journal compliance.

## 1. Repository and CI

GitHub Actions run 52547286951 completed successfully on the audited commit. Both matrix jobs passed:
- Python 3.10: dependency installation and `python -m pytest -q`.
- Python 3.12: dependency installation and `python -m pytest -q`.

The declared support range is Python 3.10–3.12. This verifies the automated test suite only; it does not rerun every experiment or validate every manuscript number.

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

## 5. Remaining submission blockers

The latest accessible files in the Library include an anonymised manuscript and a title page with the following unresolved issues. They require actual source-document revision or author confirmation; this repository cannot resolve them by documentation alone.

1. **Authoritative manuscript version:** confirm the exact latest author manuscript and matching anonymised copy. A file named `Suitability_Aware_Portfolio_Advisory_CORRECTED_FINAL_REVIEW.docx` is referenced in older audit notes but was not available in the accessible Library results during this audit. Do not treat an older file as final without confirming version identity.
2. **Historical Table 9:** ensure the actual upload candidate contains the corrected snapshot-derived values above, not the legacy `summary.csv` values.
3. **RL transaction-cost sensitivity:** reconcile Section 6.4.2 and Figure 14 with the selected experiment and its source files. The accessible older manuscript narrative describes a single-seed slippage analysis; repository outputs also include separate 10-seed cost-50-basis-point evaluation-only and retrained experiments. Do not silently substitute one for the other.
4. **Statistical hierarchy:** distinguish episode-level exploratory comparisons from the paired 25-seed CRN inference, and identify the experimental unit for each test.
5. **Profiling Table 3 note:** reconcile the statement about holdout use with the archived model-comparison workflow, which reports holdout metrics for all candidate models.
6. **Double anonymisation:** the accessible anonymised DOCX has an author-identifying running header ("A. Tiwari and V. M. Karare") and identifying `lastModifiedBy` metadata. Remove names/initials from headers and footers and scrub DOCX properties, comments and custom properties. Inspect figure text and supplementary files too.
7. **References:** the accessible manuscript uses numbered bracket citations and a numbered bibliography. The journal's author instructions require APA author–date citations and an alphabetically ordered reference list. Full metadata/DOI verification of all references remains outstanding.
8. **Figures:** Figure 1 is only 511 × 523 px. Regenerate diagrams/charts from source as vector PDF/EPS or at appropriate publication resolution; do not merely upscale. Verify all 16 figure files, captions, callouts and final-size legibility.
9. **Title page and declarations:** placeholders remain for the full institutional postal address, corresponding-author confirmation, acknowledgements, funding and generative-AI disclosure. Both authors must confirm these factual statements, plus author order, CRediT roles, competing interests and email addresses.
10. **Data statement/deposit:** confirm the final public GitHub/Zenodo version and DOI, and ensure the deposited materials correspond exactly to the final manuscript and figures.
11. **Demo claim:** verify that any browser-demo claim in the manuscript points to a live, matching version; otherwise remove or qualify it because the current repository's supported interface is the command-line pipeline.

## 6. Submission gate

Do not label the full ESWA package submission-ready until:
- one authoritative author manuscript and one matching anonymised manuscript are identified;
- all manuscript results and figures are reconciled to the repository evidence above;
- anonymisation and APA reference conversion are complete;
- publication-quality separate figure files are supplied;
- all title-page declarations and data links are confirmed by the authors; and
- the final ZIP is rebuilt and checked against the exact files intended for upload.

Preserve original manuscripts and archived results. Record corrections as new versions; do not overwrite historical evidence or silently replace unsupported claims.
