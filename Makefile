.PHONY: help fetch reproduce train evaluate test report notebooks clean

help:
	@echo "Targets:"
	@echo "  fetch       download UCI AI4I 2020 into data/raw (hash-verified)"
	@echo "  reproduce   fetch + full training protocol (E1-E11) + locked-test evaluation"
	@echo "  train       run scripts/train.py (primary sequential regime)"
	@echo "  evaluate    locked-test evaluation on both split regimes"
	@echo "  report      regenerate reports/model_report.md from artifacts/metrics"
	@echo "  notebooks   execute notebooks/01 and 02 with outputs"
	@echo "  test        run the test suite (schema, rules, splits, round-trip, smoke)"
	@echo "  clean       remove generated artifacts and caches"

fetch:
	python scripts/fetch_data.py

train:
	MPLCONFIGDIR=$${MPLCONFIGDIR:-/tmp/mpl} python scripts/train.py

evaluate:
	MPLCONFIGDIR=$${MPLCONFIGDIR:-/tmp/mpl} python scripts/evaluate.py

report:
	python scripts/generate_report.py

test:
	python -m pytest

notebooks:
	MPLCONFIGDIR=$${MPLCONFIGDIR:-/tmp/mpl} jupyter nbconvert --to notebook --inplace --execute notebooks/01_eda.ipynb
	MPLCONFIGDIR=$${MPLCONFIGDIR:-/tmp/mpl} jupyter nbconvert --to notebook --inplace --execute notebooks/02_rules_and_leakage_ablation.ipynb

reproduce: fetch train evaluate report

clean:
	rm -rf artifacts data/processed .pytest_cache
	find . -type d -name __pycache__ -exec rm -rf {} +
