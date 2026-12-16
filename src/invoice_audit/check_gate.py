"""
check_gate.py — the quality gate CI enforces, runnable locally (`make gate`).

Reads the reports the eval scripts wrote and exits nonzero if any threshold is
missed. Lives in a file rather than inline in the workflow so the gate that runs
in CI is exactly the one a contributor can run before pushing.

The extraction threshold applies only to the offline MockClient, where the answer
is deterministic and anything short of 1.0 is a regression in the parser or the
harness. A real model's extraction score is a measurement, not a gate.
"""

import json
import sys

# report file -> [(metric, comparison, threshold)]
# ">= 1.0" means every one: the scorers never round a ratio UP to 1.0 (evaluate.share).
GATES = {
    "eval_report.json": [
        ("confident_precision", ">=", 1.0),
        ("confident_recall", ">=", 1.0),
        ("false_positives_on_decoys", "<=", 0),
        ("diagnosis_accuracy", ">=", 1.0),
    ],
    "golden_report.json": [
        ("golden_line_accuracy", ">=", 1.0),
    ],
}
MOCK_EXTRACTION_GATES = [
    ("line_recall", ">=", 1.0),
    ("line_full_accuracy", ">=", 1.0),
]


def _load(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def passes(got, op, want):
    """One threshold. A metric the report doesn't carry is not a pass."""
    return got is not None and (got >= want if op == ">=" else got <= want)


def _check(report_name, report, gates):
    ok = True
    for metric, op, want in gates:
        got = report.get(metric)
        passed = passes(got, op, want)
        print(f"{'PASS' if passed else 'FAIL'}  {report_name}: {metric} = {got} (want {op} {want})")
        ok = ok and passed
    return ok


def main():
    ok = True
    for path, gates in GATES.items():
        report = _load(path)
        if report is None:
            print(f"FAIL  {path}: missing — run `make all` first")
            ok = False
            continue
        ok = _check(path, report, gates) and ok

    extraction = _load("extraction_report.json")
    if extraction is None:
        print("SKIP  extraction_report.json: not present (run `make extract-eval` to gate it)")
    elif extraction.get("client") == "MockClient":
        ok = _check("extraction_report.json", extraction, MOCK_EXTRACTION_GATES) and ok
    else:
        print(f"INFO  extraction_report.json: scored by {extraction.get('client')} — "
              f"line_full_accuracy = {extraction.get('line_full_accuracy')} (measured, not gated)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
