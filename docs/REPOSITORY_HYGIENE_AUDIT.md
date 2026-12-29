# Repository hygiene audit

**Audit branch:** `cleanup/repository-hygiene`  
**Base:** `main`  
**Scope:** dependency-aware cleanup and demo readiness  
**Status:** audit in progress; no research evidence deleted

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
| Cost-50 CSVs | Cost-50 results exist both in `results/rl/` and `results/rl/sensitivity/cost50/`. | Compare exact bytes, references, and provenance before consolidation. Do not delete based on matching numeric rows alone. |
| Historical results | Legacy and corrected historical outputs serve different evidentiary purposes. | Keep both; label the legacy result as non-reproducing and the corrected snapshot-derived result separately. |
| Documentation | Multiple audit and reproducibility documents cover overlapping but distinct questions. | Keep the evidence records; improve README navigation and mark superseded status rather than deleting audit history. |
| Generated-data placeholder | `data/generated/.gitkeep` has no demonstrated runtime role. | Candidate for removal after checking references. |
| Streamlit extra | `pyproject.toml` declares an `app` extra, but the repository has no application entry point. | Implement a real demo before advertising this extra as a supported app. |

## Demo gap

The repository currently documents a command-line research pipeline, not a browser demo. The declared Streamlit dependency extra does not itself constitute a working application.

Recommended demo scope:

1. Generate a clearly labelled synthetic investor profile.
2. Display the profile classification and the input factors used.
3. Compare the supported portfolio baseline methods using the research package.
4. Show allocation weights and suitability-band checks.
5. Explain that the RL component selects among pre-defined candidate policies; it does not create unconstrained asset weights.
6. Display explicit research-only, synthetic-data, and no-investment-advice notices.

The demo must not imply live market connectivity, validated real-world investment outcomes, or personalized financial advice. It should use the same package functions as the research pipeline rather than reimplementing model logic.

## Verification gates before cleanup can be merged

- [ ] Confirm all manuscript-reproduction entry points and their dependencies.
- [ ] Compare duplicate-looking CSVs byte-for-byte and trace documentation references.
- [ ] Check all scripts, CI workflows, Makefile targets, and docs for references before deleting or moving files.
- [ ] Consolidate only proven redundant artifacts; preserve original evidence and provenance.
- [ ] Run the full test suite and relevant manuscript-reproduction smoke tests.
- [ ] Add a Streamlit demo and verify its startup and core interactions in CI or a reproducible local run.
- [ ] Update README structure, installation, demo instructions, screenshots, and limitations.
- [ ] Re-run the final repository and manuscript consistency audit against the final commit.

## Current status

This document records an initial audit, not a declaration of repository readiness. No research data, result tables, archived Q-tables, or manuscript evidence have been removed by this audit.
