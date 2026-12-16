"""The synthetic set is the eval's ground truth. If the generator drifts, every
score drifts with it and nothing else would notice — so it is tested too."""

import json
import os

import pytest

from invoice_audit import evaluate, pricing
from invoice_audit import generate_invoices as gen
from invoice_audit.audit_graph import run_one

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(autouse=True)
def in_repo_root(monkeypatch):
    monkeypatch.chdir(ROOT)        # the generator reads rate_table.json by relative path


def discrepancies(keys):
    return [d for k in keys for d in k["discrepancies"]]


def test_generation_is_deterministic():
    _, invoices, keys = gen.generate(n=40, n_multi=10)
    _, again, keys_again = gen.generate(n=40, n_multi=10)
    assert invoices == again and keys == keys_again


def test_the_two_discrepancy_block_leaves_the_first_block_untouched():
    # the second block draws from its own generator, so adding it (or resizing
    # it) cannot shift a single random number in the first
    _, base, base_keys = gen.generate(n=60, n_multi=0)
    _, both, both_keys = gen.generate(n=60, n_multi=15)
    assert both[:60] == base and both_keys[:60] == base_keys
    assert [i["invoice_id"] for i in both[60:]] == [f"INV-2026-{n:05d}" for n in range(60, 75)]


def test_first_block_plants_at_most_one_error_per_invoice():
    _, _, keys = gen.generate(n=150, n_multi=0)
    assert max(len(k["discrepancies"]) for k in keys) == 1
    assert not any("+" in d["type"] for d in discrepancies(keys))


def test_every_invoice_in_the_second_block_carries_two():
    _, invoices, keys = gen.generate(n=0, n_multi=80)
    compound = {"+".join(sorted(pair, key=gen.LINEHAUL_ORDER.index)) for pair in gen.COMPOUND_PAIRS}
    shapes = set()
    for inv, k in zip(invoices, keys):
        kinds = [d["type"] for d in k["discrepancies"]]
        on_one_line = len(kinds) == 1 and kinds[0] in compound
        on_two_lines = len(kinds) == 2 and not any("+" in t for t in kinds)
        assert on_one_line or on_two_lines, kinds
        shapes.add("one line" if on_one_line else "two lines")
        assert len({d["line_ref"] for d in k["discrepancies"]}) == len(kinds)
        assert k["has_discrepancy"] is True
        # the printed total is rebuilt after the errors go in
        assert inv["invoice_total"] == round(sum(l["amount"] for l in inv["lines"]), 2)
    assert shapes == {"one line", "two lines"}        # both shapes actually occur


def test_a_compound_line_prints_the_percentages_the_carrier_used():
    # a real invoice states its discount and fuel; that is what lets an auditor
    # tell a wrong discount from a wrong base rate
    rt, invoices, keys = gen.generate(n=0, n_multi=80)
    checked = 0
    for inv, k in zip(invoices, keys):
        contract = rt["customers"][inv["customer_id"]]["linehaul_discount_pct"]
        schedule = set(rt["fuel_surcharge_schedule"].values())
        for d in k["discrepancies"]:
            line = next(l for l in inv["lines"] if l["ref"] == d["line_ref"])
            if "discount_error" in d["type"].split("+"):
                assert 0 <= line["applied_discount_pct"] < contract
                checked += 1
            if "fuel_surcharge_error" in d["type"].split("+"):
                assert 0 <= line["applied_fuel_pct"] < 1
                assert line["applied_fuel_pct"] not in schedule
                checked += 1
    assert checked > 20


def test_every_planted_error_is_large_enough_to_be_seen():
    # an error inside the engine's $0.50 tolerance would be an answer-key entry
    # no auditor could be expected to flag
    _, _, keys = gen.generate()
    impacts = [abs(d["dollar_impact"]) for d in discrepancies(keys)]
    assert len(impacts) == 128 and min(impacts) > pricing.TOLERANCE


def test_overbilled_total_never_nets_an_undercharge():
    _, _, keys = gen.generate()
    assert any(d["dollar_impact"] < 0 for d in discrepancies(keys))   # the set has undercharges
    for k in keys:
        assert k["total_overbilled"] == round(
            sum(max(d["dollar_impact"], 0.0) for d in k["discrepancies"]), 2)
        assert k["total_overbilled"] >= 0


def test_flat_accessorial_is_one_fee_however_many_units():
    rt = gen.load_rates()
    ctx = {"origin": {"dock": True, "limited_access": False},
           "dest": {"dock": False, "residential": False, "limited_access": False},
           "shipment": {"failed_first_attempt": False, "inside_requested": False}}
    assert gen.accessorial_expected(rt, "GLOBEX-1002", "LIFTGATE", 2, ctx) == 95.00   # flat
    assert gen.accessorial_expected(rt, "GLOBEX-1002", "DETENTION", 2, ctx) == 85.00  # 2 * 42.50
    assert gen.accessorial_expected(rt, "ACME-1001", "DETENTION", 2, ctx) == 42.50    # 1 free


def test_clean_invoices_reconcile_to_the_generators_own_formula():
    rt, invoices, keys = gen.generate()
    assert len(invoices) == 240
    assert gen.self_check(rt, invoices, keys) == 0


def test_the_engine_resolves_a_small_generated_batch(tmp_path):
    # The whole loop in miniature — generate, audit, score — so a regression in
    # any of the three shows up in the unit tests, not only in `make all`.
    rt = pricing.load_rates()
    _, invoices, keys = gen.generate(n=40, n_multi=20)
    paths = {}
    for name, rows in (("keys", keys), ("audits", [run_one(rt, inv) for inv in invoices])):
        paths[name] = tmp_path / f"{name}.jsonl"
        paths[name].write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    r = evaluate.evaluate(str(paths["keys"]), str(paths["audits"]))
    # every planted error is either claimed or knowingly held; none is lost
    assert r["true_positives"] + r["deferred_to_review"] == len(discrepancies(keys))
    assert r["true_positives"] >= 30
    assert (r["confident_precision"], r["confident_recall"]) == (1.0, 1.0)
    assert (r["false_positives"], r["false_negatives"]) == (0, 0)
    assert r["diagnosis_accuracy"] == 1.0 and r["misdiagnoses"] == []
    assert r["multi_discrepancy"] == {"invoices": 20, "resolved": 20}
