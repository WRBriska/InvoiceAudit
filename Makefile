.PHONY: install install-dev test generate audit eval golden extract-demo extract-eval gate all clean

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

audit:
	$(PYTHON) run_audit.py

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

# Full pipeline: synthetic data -> audit -> scorecard -> independent golden check
all: generate audit eval golden

clean:
	rm -f synthetic_invoices.jsonl answer_keys.jsonl audits.jsonl eval_report.json extraction_report.json golden_report.json
