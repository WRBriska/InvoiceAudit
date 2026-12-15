.PHONY: install install-dev test generate audit eval golden extract-demo extract-eval gate faults all clean

# Override on platforms without a `python3` launcher:  make all PYTHON=python
PYTHON ?= python3

install:
	$(PYTHON) -m pip install -r requirements.txt

install-dev:
	$(PYTHON) -m pip install -r requirements-dev.txt

# Unit tests: engine rules, triage, extraction parsing, LLM-failure handling.
# Offline (mock client); needs no generated data.
test:
	$(PYTHON) -m pytest -q

generate:
	$(PYTHON) generate_invoices.py

# --strict: a record that could not be audited fails the run instead of scoring
# as an invoice with nothing wrong.
audit:
	$(PYTHON) run_audit.py --strict

eval:
	$(PYTHON) evaluate.py

# Independent oracle: run the real engine against a hand-labeled golden set whose
# expected dollars are literals (not the engine's own formula). Exits nonzero on drift.
golden:
	$(PYTHON) evaluate_golden.py

# Show one invoice go structured -> messy text -> LLM extraction -> audit
extract-demo:
	$(PYTHON) extract.py

# Measure LLM recall of the text extraction front-end
extract-eval:
	$(PYTHON) evaluate_extraction.py

# The CI quality gate, runnable locally. Reads the reports the evals wrote.
gate:
	$(PYTHON) check_gate.py

# Plant deliberate bugs in a scratch copy and report which net notices each one:
# the unit tests, the golden oracle, or the synthetic scorecard. Several minutes;
# offline. Not part of `make all`.
faults:
	$(PYTHON) fault_injection.py

# Full pipeline: synthetic data -> audit -> scorecard -> independent golden check
all: generate audit eval golden

clean:
	rm -f synthetic_invoices.jsonl answer_keys.jsonl audits.jsonl eval_report.json extraction_report.json golden_report.json
