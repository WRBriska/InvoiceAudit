"""The quality gate is the last thing between a regression and a green build, so
it is tested like anything else that can be wrong: a gate that cannot fail is
worse than no gate, because people stop looking."""

import json

import pytest

from invoice_audit import check_gate

GOOD_EVAL = {"confident_precision": 1.0, "confident_recall": 1.0,
             "false_positives_on_decoys": 0, "diagnosis_accuracy": 1.0}
GOOD_GOLDEN = {"golden_line_accuracy": 1.0}
GOOD_EXTRACTION = {"client": "MockClient", "line_recall": 1.0, "line_full_accuracy": 1.0}


@pytest.fixture
def reports(tmp_path, monkeypatch):
    """Write the report files the gate reads into an empty working directory.
    Pass None for a report to leave it out."""
    monkeypatch.chdir(tmp_path)

    def write(scorecard=GOOD_EVAL, golden=GOOD_GOLDEN, extraction=GOOD_EXTRACTION):
        for name, body in (("eval_report.json", scorecard), ("golden_report.json", golden),
                           ("extraction_report.json", extraction)):
            if body is not None:
                (tmp_path / name).write_text(json.dumps(body), encoding="utf-8")
    return write


def test_perfect_reports_pass(reports):
    reports()
    assert check_gate.main() == 0


@pytest.mark.parametrize("metric, value", [
    ("confident_precision", 0.999),
    ("confident_recall", 0.992),
    ("false_positives_on_decoys", 1),
    ("diagnosis_accuracy", 0.984),
])
def test_any_one_scorecard_regression_fails_the_gate(reports, metric, value):
    reports(scorecard={**GOOD_EVAL, metric: value})
    assert check_gate.main() == 1


def test_golden_drift_fails_the_gate(reports):
    reports(golden={"golden_line_accuracy": 0.982})
    assert check_gate.main() == 1


@pytest.mark.parametrize("missing", ["scorecard", "golden"])
def test_a_report_that_was_never_written_fails_rather_than_passing_by_default(reports, missing, capsys):
    reports(**{missing: None})
    assert check_gate.main() == 1
    assert "missing" in capsys.readouterr().out


def test_a_metric_absent_from_its_report_fails(reports, capsys):
    # e.g. a scorer that stopped reporting diagnosis accuracy: no number is not a pass
    scorecard = {k: v for k, v in GOOD_EVAL.items() if k != "diagnosis_accuracy"}
    reports(scorecard=scorecard)
    assert check_gate.main() == 1
    assert "FAIL  eval_report.json: diagnosis_accuracy = None" in capsys.readouterr().out


def test_one_failing_report_does_not_hide_another(reports, capsys):
    reports(scorecard={**GOOD_EVAL, "confident_recall": 0.5},
            golden={"golden_line_accuracy": 0.9})
    assert check_gate.main() == 1
    out = capsys.readouterr().out
    assert "FAIL  eval_report.json: confident_recall = 0.5 (want >= 1.0)" in out
    assert "FAIL  golden_report.json: golden_line_accuracy = 0.9 (want >= 1.0)" in out
    assert "PASS  eval_report.json: confident_precision = 1.0 (want >= 1.0)" in out


def test_extraction_report_is_optional(reports, capsys):
    reports(extraction=None)
    assert check_gate.main() == 0
    assert "SKIP  extraction_report.json" in capsys.readouterr().out


@pytest.mark.parametrize("metric", ["line_recall", "line_full_accuracy"])
def test_offline_extraction_baseline_is_gated_at_exactly_one(reports, metric):
    # the mock parser is deterministic: anything short of 1.0 is a regression
    reports(extraction={**GOOD_EXTRACTION, metric: 0.998})
    assert check_gate.main() == 1


def test_a_real_models_extraction_score_is_reported_not_gated(reports, capsys):
    # a model's recall is a measurement; holding it to 1.0 would only teach people
    # to stop running the measurement
    reports(extraction={"client": "AnthropicClient", "line_recall": 0.91,
                        "line_full_accuracy": 0.88})
    assert check_gate.main() == 0
    out = capsys.readouterr().out
    assert "scored by AnthropicClient" in out and "measured, not gated" in out
    assert "0.88" in out


def test_a_real_models_score_does_not_excuse_a_scorecard_failure(reports):
    reports(scorecard={**GOOD_EVAL, "confident_precision": 0.9},
            extraction={"client": "AnthropicClient", "line_recall": 1.0,
                        "line_full_accuracy": 1.0})
    assert check_gate.main() == 1
