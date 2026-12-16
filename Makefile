.PHONY: install install-dev lint typecheck test generate audit eval golden extract-demo \
        extract-eval extract-eval-live gate faults all check clean

# Override on platforms without a `python3` launcher:  make all PYTHON=python
PYTHON ?= python3

install:
	$(PYTHON) -m pip install -e .

install-dev:
	$(PYTHON) -m pip install -e ".[dev]"

lint:
	$(PYTHON) -m ruff check .

typecheck:
	$(PYTHON) -m mypy

# Unit tests: engine rules, triage, extraction parsing, LLM-failure handling.
# Offline (mock client); needs no generated data.
test:
	$(PYTHON) -m pytest -q

generate:
	$(PYTHON) -m invoice_audit.generate_invoices

# --strict: a record that could not be audited fails the run instead of scoring
# as an invoice with nothing wrong.
audit:
	$(PYTHON) -m invoice_audit.run_audit --strict

eval:
	$(PYTHON) -m invoice_audit.evaluate

# Independent oracle: run the real engine against a hand-labeled golden set whose
# expected dollars are literals (not the engine's own formula). Exits nonzero on drift.
golden:
	$(PYTHON) -m invoice_audit.evaluate_golden

# Show one invoice go structured -> messy text -> LLM extraction -> audit
extract-demo:
	$(PYTHON) -m invoice_audit.extract

# Score the text front-end on every rendering variant. Offline this is the regex
# baseline; with ANTHROPIC_API_KEY set it scores the real model (and costs money).
extract-eval:
	$(PYTHON) -m invoice_audit.evaluate_extraction

# The real-model run that docs/real-model-run.md publishes. Needs ANTHROPIC_API_KEY
# and the data from `make generate`. About 1,700 model calls.
extract-eval-live:
	$(PYTHON) -m invoice_audit.evaluate_extraction --workers 8 --out docs/results/real-model-run.json

# The CI quality gate, runnable locally. Reads the reports the evals wrote.
gate:
	$(PYTHON) -m invoice_audit.check_gate

# Plant deliberate bugs in a scratch copy and report which net notices each one:
# the unit tests, the golden oracle, or the synthetic scorecard. Several minutes;
# offline. Not part of `make all`.
faults:
	$(PYTHON) -m invoice_audit.fault_injection

# Full pipeline: synthetic data -> audit -> scorecard -> independent golden check
all: generate audit eval golden

# Everything CI runs, in CI's order.
check: lint typecheck test all extract-eval gate

clean:
	rm -f synthetic_invoices.jsonl answer_keys.jsonl audits.jsonl eval_report.json extraction_report.json golden_report.json findings.csv
