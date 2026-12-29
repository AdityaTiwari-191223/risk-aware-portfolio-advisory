# Repository hygiene audit

**Audit branch:** `cleanup/repository-hygiene`  
**Base:** `main`  
**Scope:** dependency-aware cleanup and demo readiness  
**Status:** initial cleanup implemented; research evidence preserved

## Executive decision

Do not remove files solely because they appear old or duplicated. The repository contains two code paths with different purposes:

- `src/suitability_advisor/` is the installable package used by the current experiment scripts and unit tests.
- The older top-level modules under `src/data_generation/`, `src/profiling/`, `src/portfolio/`, and `src/rl/` are called directly by `scripts/run_manuscript_reproduction.py`. They therefore remain part of a documented manuscript-era reproduction workflow.

The `legacy/portfolio_optimization_original.py` file is explicitly described as an unfinished, unused prototype. It is a cleanup candidate, but should be retained as archived development history unless the project owners choose to remove that history.

## Findings and actions

| Area | Finding | Safe action |
|---|---|---|
| Current package | `src/suitability_advisor/` is imported by current scripts and tests. | Keep as canonical package. |
| Manuscript-era modules | `scripts/run_manuscript_reproduction.py` directly executes the older generator, profiling, ablation, portfolio, and RL modules. | Keep until the reproduction workflow is migrated and verified. |
| Legacy prototype | `legacy/portfolio_optimization_original.py` documents itself as unfinished and unused. | Archive or remove only by an explicit project decision; no evidence of runtime dependency. |
| Cost-50 CSVs | Six nested sensitivity copies were byte-identical to the canonical files under `results/rl/`. | Removed only the six exact duplicates; canonical result files remain under `results/rl/`. |
| Historical results | Legacy and corrected historical outputs serve different evidentiary purposes. | Keep both; label the legacy result as non-reproducing and the corrected snapshot-derived result separately. |
| Documentation | Multiple audit and reproducibility documents cover overlapping but distinct questions. | Keep the evidence records; improve README navigation and mark superseded status rather than deleting audit history. |
| Empty-directory placeholders | `data/generated/.gitkeep` and `results/.gitkeep` had no references or content. | Removed from the cleanup branch. |
| Streamlit extra | The `app` extra now installs the local demo dependency. | `demo/app.py` and a CI smoke test are implemented. |

## Demo implementation

A local Streamlit application now provides a browser-based walkthrough of the synthetic profiling and portfolio-construction stages. It uses the package's existing functions and clearly states its research-only limitations.

Implemented demo scope:

1. Generate a clearly labelled synthetic investor profile.
2. Display the profile classification and the input factors used.
3. Compare the supported portfolio baseline methods using the research package.
4. Show allocation weights and suitability-band checks.
5. Explain that the RL component selects among pre-defined candidate policies; it does not create unconstrained asset weights.
6. Display explicit research-only, synthetic-data, and no-investment-advice notices.

The demo must not imply live market connectivity, validated real-world investment outcomes, or personalized financial advice. It should use the same package functions as the research pipeline rather than reimplementing model logic.

## Verification status

- [x] Confirmed that the manuscript-reproduction entry point imports the older source modules; retained those dependencies.
- [x] Compared the six nested cost-50 CSV copies with canonical files and removed exact duplicates only.
- [x] Removed two unreferenced empty-directory placeholders.
- [x] Added the Streamlit demo and AppTest smoke test.
- [x] Updated README setup instructions and research-only limitations.
- [x] CI passed on Python 3.10 and 3.12, including the Streamlit smoke test; the transaction-cost figure job also passed.
- [x] Review and merge the cleanup PR after CI passed.

## Current status

This is a bounded repository cleanup, not a claim that every archived experiment has been regenerated or that a versioned archival release has been published. The manuscript is intentionally maintained and submitted separately; it is not expected in this repository. The branch preserves historical result evidence, the archived Q-table, the legacy prototype, and older modules still required by the manuscript-reproduction script. A broader removal or migration of these components requires separate reproduction work.
