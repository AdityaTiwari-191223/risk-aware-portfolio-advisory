.PHONY: realdata install test profiling robustness portfolio misclassification rl historical report all
install:
	pip install -e ".[dev]"
test:
	python -m pytest -q
profiling:
	python scripts/run_profiling.py
robustness:
	python scripts/run_profiling.py --robustness
portfolio:
	python scripts/run_portfolio.py
misclassification:
	python scripts/run_misclassification.py
rl:
	python scripts/run_rl.py
realdata:
	python scripts/run_real_data.py --download
historical:
	python scripts/run_historical.py --download
report:
	python scripts/make_report.py
all: test robustness portfolio misclassification rl report
