"""The golden set checks the engine. This checks the golden set.

Every linehaul figure in golden_truth.jsonl is recomputed here from the rate table
by a second implementation — Decimal arithmetic, its own weight-break lookup, its
own ISO-week lookup — that imports NOTHING from pricing.py or generate_invoices.py.
So a typo in a hand-derived literal, or a rate-table edit that quietly invalidates
the set, fails here instead of being "fixed" by bending the engine to match.

The last tests turn it around and check that the oracle itself bites: a truth
entry with the wrong type, cause or dollars must be reported, not waved through.
"""

import copy
import json
import os
import shutil
from datetime import date
from decimal import ROUND_HALF_UP, Decimal

import pytest

from invoice_audit import evaluate_golden
from invoice_audit.paths import DATA_DIR

ROOT = DATA_DIR


def _read(name, **kwargs):
    with open(os.path.join(ROOT, name), encoding="utf-8") as f:
        return [json.loads(line, **kwargs) for line in f.read().splitlines() if line.strip()]


# Decimal views (for arithmetic) and plain views (for running the real pipeline).
with open(os.path.join(ROOT, "rate_table.json"), encoding="utf-8") as _f:
    RATES = json.load(_f, parse_float=Decimal)
INVOICES = {inv["invoice_id"]: inv for inv in _read("golden_invoices.jsonl", parse_float=Decimal)}
TRUTHS = {t["invoice_id"]: t for t in _read("golden_truth.jsonl", parse_float=Decimal)}
PLAIN_INVOICES = {inv["invoice_id"]: inv for inv in _read("golden_invoices.jsonl")}
PLAIN_TRUTHS = {t["invoice_id"]: t for t in _read("golden_truth.jsonl")}

CENT = Decimal("0.01")
CASES = sorted(TRUTHS)


def money(value):
    return Decimal(value).quantize(CENT, rounding=ROUND_HALF_UP)


def contract_linehaul(inv, line):
    """What the contract says this linehaul costs. Written to share nothing with
    the engine: Decimal, break chosen by walking the floors, fuel added on."""
    weight = Decimal(line["stated_weight_lb"])
    floors = sorted((b["min_lb"], code) for code, b in RATES["tariff"]["weight_breaks"].items()
                    if not code.startswith("_"))
    code = [c for floor, c in floors if weight >= floor][-1]
    base = weight / 100 * RATES["tariff"]["lanes"][inv["lane"]][line["stated_class"]][code]
    base = max(base, RATES["tariff"]["minimum_charge"])
    net = base - base * RATES["customers"][inv["customer_id"]]["linehaul_discount_pct"]
    year, week, _ = date.fromisoformat(inv["ship_date"]).isocalendar()
    return money(net + net * RATES["fuel_surcharge_schedule"][f"{year}-W{week:02d}"])


def test_the_two_files_describe_the_same_invoices():
    assert set(INVOICES) == set(TRUTHS)
    assert len(TRUTHS) == len(_read("golden_truth.jsonl"))        # no id used twice


@pytest.mark.parametrize("case", CASES)
def test_every_line_is_asserted_and_nothing_else(case):
    refs = [line["ref"] for line in INVOICES[case]["lines"]]
    assert len(refs) == len(set(refs))
    assert set(TRUTHS[case]["lines"]) - {"INVOICE"} == set(refs)


@pytest.mark.parametrize("case", CASES)
def test_linehaul_literals_match_an_independent_recompute(case):
    inv, truth = INVOICES[case], TRUTHS[case]["lines"]
    seen = set()
    for line in inv["lines"]:
        if line["type"] != "linehaul":
            continue
        want = truth[line["ref"]]
        if inv["lane"] not in RATES["tariff"]["lanes"]:
            # no tariff entry, so no contract price can be stated at all
            assert want["outcome"] == "deferred" and want["expected"] is None
            continue
        shipment = (line["stated_class"], line["stated_weight_lb"])
        if shipment in seen:
            # the same freight a second time: nothing is due on the repeat
            assert want["outcome"] == "deferred" and want["expected"] == 0
            assert money(want["dollar_impact"]) == money(line["amount"])
            continue
        seen.add(shipment)
        contract = contract_linehaul(inv, line)
        if want["outcome"] == "clean":
            assert money(line["amount"]) == contract
        else:
            assert money(want["expected"]) == contract
            assert money(want["dollar_impact"]) == money(line["amount"]) - contract


@pytest.mark.parametrize("case", CASES)
def test_accessorial_literals_follow_from_the_contract(case):
    inv, truth = INVOICES[case], TRUTHS[case]["lines"]
    customer = RATES["customers"][inv["customer_id"]]
    for line in inv["lines"]:
        want = truth[line["ref"]]
        if line["type"] != "accessorial" or want.get("expected") is None:
            continue                # clean, or held with no price stated
        entry = RATES["accessorials"].get(line["code"])
        billable = max(0, line["units"] - customer["free_allowances"].get(line["code"], 0))
        kind = want["type"]
        if kind == "phantom_accessorial":
            assert entry is None and want["expected"] == 0
        elif kind == "waived_charge_violation":
            assert line["code"] in customer["waived_accessorials"] and want["expected"] == 0
        elif kind == "unauthorized_accessorial":
            assert entry is not None and line["code"] not in customer["waived_accessorials"]
            assert want["expected"] == 0
        elif kind == "duplicate_charge":
            assert want["expected"] == 0
        elif entry["basis"] == "flat":
            assert kind in ("excess_units", "accessorial_overcharge")
            assert money(want["expected"]) == money(entry["rate"] if billable else 0)
        else:
            assert kind == "accessorial_overcharge"
            assert money(want["expected"]) == money(entry["rate"] * billable)
        assert money(want["dollar_impact"]) == money(line["amount"]) - money(want["expected"])


@pytest.mark.parametrize("case", CASES)
def test_printed_total_agrees_with_the_lines_unless_that_is_the_point(case):
    inv, truth = INVOICES[case], TRUTHS[case]["lines"]
    line_sum = money(sum(Decimal(line["amount"]) for line in inv["lines"]))
    total = money(inv["invoice_total"])
    if "INVOICE" in truth:
        assert truth["INVOICE"]["type"] == "total_mismatch"
        assert money(truth["INVOICE"]["expected"]) == line_sum
        assert money(truth["INVOICE"]["dollar_impact"]) == total - line_sum != 0
    else:
        assert total == line_sum


# ---- the oracle bites ------------------------------------------------------ #

def judge(rt, case, **changes):
    """Run the real pipeline on one golden invoice against a doctored truth."""
    truth = copy.deepcopy(PLAIN_TRUTHS[case])
    for ref, fields in changes.items():
        truth["lines"][ref].update(fields)
    return evaluate_golden.check_invoice(rt, PLAIN_INVOICES[case], truth)


def test_the_real_truth_passes(rt):
    for case in ("GOLD-005", "GOLD-023", "GOLD-026", "GOLD-027"):
        assert judge(rt, case) == []


def test_right_dollars_under_the_wrong_type_fail(rt):
    # a waived charge and a phantom charge both expect $0.00; they are not the
    # same finding, and a dollars-only oracle could not tell them apart
    [fail] = judge(rt, "GOLD-005", A1={"type": "phantom_accessorial"})
    assert "waived_charge_violation" in fail and "phantom_accessorial" in fail


def test_half_of_a_compound_cause_fails(rt):
    [fail] = judge(rt, "GOLD-023", L1={"cause": "discount_error"})
    assert "discount_error+fuel_surcharge_error" in fail
    # the parts are the claim, not the order they are written in
    assert judge(rt, "GOLD-023", L1={"cause": "fuel_surcharge_error+discount_error"}) == []


def test_a_price_on_a_line_that_has_none_fails(rt):
    [fail] = judge(rt, "GOLD-026", L1={"expected": 223.07})
    assert "no value" in fail


def test_dollars_one_cent_out_fail(rt):
    [fail] = judge(rt, "GOLD-023", L1={"expected": 298.79})
    assert "$298.78" in fail and "$298.79" in fail
    [fail] = judge(rt, "GOLD-023", L1={"dollar_impact": 87.41})
    assert "$87.42" in fail and "$87.41" in fail


def test_the_wrong_bucket_fails(rt):
    # held for review where the truth wants a claim, and passed where it wants a hold
    assert any("deferred to review" in f
               for f in judge(rt, "GOLD-027", INVOICE={"outcome": "confident"}))
    assert any("not flagged at all" in f
               for f in judge(rt, "GOLD-031", A1={"outcome": "deferred"}))
    # and a claim where the truth wants the line left alone
    assert any("expected CLEAN" in f for f in judge(rt, "GOLD-005", A1={"outcome": "clean"}))


# ---- the script itself ------------------------------------------------------- #

def run_oracle(tmp_path, monkeypatch, cases, doctored=None):
    """evaluate_golden.main over a few real golden cases, in a scratch directory:
    it reads the rate table from, and writes its report to, wherever it is run."""
    shutil.copy(os.path.join(ROOT, "rate_table.json"), tmp_path / "rate_table.json")
    truths = [copy.deepcopy(PLAIN_TRUTHS[case]) for case in cases]
    for truth in truths:
        for ref, fields in (doctored or {}).get(truth["invoice_id"], {}).items():
            truth["lines"][ref].update(fields)
    (tmp_path / "invoices.jsonl").write_text(
        "".join(json.dumps(PLAIN_INVOICES[case]) + "\n" for case in cases), encoding="utf-8")
    (tmp_path / "truth.jsonl").write_text(
        "\n" + "".join(json.dumps(truth) + "\n" for truth in truths), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    code = evaluate_golden.main("invoices.jsonl", "truth.jsonl")
    with open(tmp_path / "golden_report.json", encoding="utf-8") as f:
        return code, json.load(f)


THREE_CASES = ["GOLD-005", "GOLD-023", "GOLD-026"]      # 2 + 1 + 3 asserted lines


def test_the_script_passes_cases_that_match_and_counts_every_line(tmp_path, monkeypatch, capsys):
    code, report = run_oracle(tmp_path, monkeypatch, THREE_CASES)
    assert code == 0
    assert report == {"golden_line_accuracy": 1.0, "lines_passed": 6, "lines_total": 6,
                      "invoices": 3, "failures": []}
    out = capsys.readouterr().out
    assert out.count("  ok    GOLD-") == 3 and "FAIL" not in out
    assert "golden line accuracy   1.000  (6/6 lines)" in out
    assert "All golden lines match" in out


def test_the_script_fails_on_drift_and_says_where(tmp_path, monkeypatch, capsys):
    code, report = run_oracle(tmp_path, monkeypatch, THREE_CASES,
                              doctored={"GOLD-026": {"A2": {"dollar_impact": 96.00}}})
    assert code == 1
    # an invoice with anything wrong on it contributes none of its lines
    assert report == {"golden_line_accuracy": 0.5, "lines_passed": 3, "lines_total": 6,
                      "invoices": 3,
                      "failures": ["GOLD-026 A2: engine impact $95.00, hand-derived truth is $96.00"]}
    out = capsys.readouterr().out
    assert out.count("  ok    GOLD-") == 2 and "  FAIL  GOLD-026" in out
    assert "          - A2: engine impact $95.00, hand-derived truth is $96.00" in out
    assert "golden line accuracy   0.500  (3/6 lines)" in out
    assert "1 mismatch(es)" in out and "All golden lines match" not in out


def test_every_way_a_line_can_land_in_the_wrong_bucket_is_named(rt):
    # GOLD-026: L1 is held (no tariff for the lane), A1 is clean, A2 is a confident claim
    assert judge(rt, "GOLD-026", L1={"outcome": "clean"}) == [
        "L1: engine UNEXPECTEDLY deferred this line; truth says 'clean'",
        "L1: expected CLEAN but engine deferred it to review"]
    assert judge(rt, "GOLD-026", A2={"outcome": "clean"}) == [
        "A2: engine raised an UNEXPECTED confident unauthorized_accessorial (+$95.00); "
        "truth says 'clean'",
        "A2: expected CLEAN but engine flagged it confidently"]
    assert judge(rt, "GOLD-026", A2={"outcome": "deferred"}) == [
        "A2: engine raised an UNEXPECTED confident unauthorized_accessorial (+$95.00); "
        "truth says 'deferred'",
        "A2: expected DEFERRAL to review but it was flagged confidently"]
    assert judge(rt, "GOLD-026", L1={"outcome": "confident"}) == [
        "L1: engine UNEXPECTEDLY deferred this line; truth says 'confident'",
        "L1: expected a CONFIDENT finding but it was deferred to review"]
    assert judge(rt, "GOLD-026", A1={"outcome": "confident"}) == [
        "A1: expected a CONFIDENT finding but it was not flagged at all"]
    assert judge(rt, "GOLD-026", A1={"outcome": "deferred"}) == [
        "A1: expected DEFERRAL to review but it was not flagged at all"]
    assert judge(rt, "GOLD-026", A1={"outcome": "probably fine"}) == [
        "A1: golden_truth has unknown outcome 'probably fine'"]


def test_a_finding_on_a_line_the_truth_never_mentions_fails(rt):
    truth = copy.deepcopy(PLAIN_TRUTHS["GOLD-026"])
    del truth["lines"]["A2"], truth["lines"]["L1"]
    assert evaluate_golden.check_invoice(rt, PLAIN_INVOICES["GOLD-026"], truth) == [
        "A2: engine raised an UNEXPECTED confident unauthorized_accessorial (+$95.00); "
        "truth says 'no such line'",
        "L1: engine UNEXPECTEDLY deferred this line; truth says 'no such line'"]


def test_a_cause_the_engine_did_not_give_is_not_the_cause_the_truth_wants(rt):
    # an accessorial finding carries no cause at all; a truth entry asking for one fails
    [fail] = judge(rt, "GOLD-026", A2={"cause": "rate_overcharge"})
    assert fail == "A2: engine diagnosed none, hand-labeled truth is rate_overcharge"
