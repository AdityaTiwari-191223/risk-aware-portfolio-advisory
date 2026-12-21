# Applying this repository to GitHub `main`

This folder is the consolidated research-code repository. It is not a Git repository and does not contain Git history.

1. Keep a backup of the current GitHub repository and do not delete branches yet.
2. In a local clone, create a new branch from the latest `main`:
   `git switch main && git pull && git switch -c submission/final-research-repo`
3. Copy the contents of this folder into the clone, replacing existing files. Delete tracked legacy files that are not present in this package. Do **not** delete the clone's `.git` directory.
4. Review `git status` and the diff. Run:
   `pip install -e ".[dev]"`
   `python -m pytest -q`
5. Commit and push the branch, then open a pull request to `main`. Merge only after CI passes and the manuscript's methods, tables and claims have been checked against this exact code/results version.

## Important deployment note

The old repository's Streamlit `app.py` imports the previous `src/data_generation`, `src/profiling`, `src/portfolio` and `src/rl` modules. Those legacy modules are deliberately not part of this consolidated research package. If the Streamlit Community Cloud deployment still points to this repository's `main` branch, merging this package as a full replacement will break that old demo. Keep the old demo on a separate branch/repository or port it to the new package before merging if the live demo must remain operational.

## Validation boundary

The local unit-test run passed 16 tests. A fresh full run of all multi-seed experiments and optional external-data downloads was not performed during this cleanup. Archived result tables are included, and their claims must be reconciled with the submitted manuscript before journal submission.
