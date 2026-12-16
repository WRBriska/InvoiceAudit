"""The contract table is read on trust thousands of times a batch, so it is
checked once, at load. A hole in it should be a sentence at startup, not a crash
or a wrong verdict halfway through a run."""

import json

import pytest

from invoice_audit import pricing


def test_the_shipped_table_is_valid(rt):
    assert pricing.validate_rates(rt) == []


def _drop_tariff(rt):
    del rt["tariff"]


def _drop_break_rate(rt):
    del rt["tariff"]["lanes"]["CHI-DEN"]["class_85"]["1M"]


def _set(path, value):
    """A damage function: set rt[path[0]][path[1]]... = value."""
    def damage(rt):
        node = rt
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value
    return damage


DEFECTS = {
    "a lane with no rate for one weight break": (
        _drop_break_rate, "lane CHI-DEN class_85: no positive rate for weight break 1M"),
    "a rate of zero": (
        _set(("tariff", "lanes", "CHI-DEN", "class_85", "5C"), 0),
        "lane CHI-DEN class_85: no positive rate for weight break 5C"),
    "a rate for a break that does not exist": (
        _set(("tariff", "lanes", "CHI-DEN", "class_85", "2M"), 30.0),
        "lane CHI-DEN class_85: rate for unknown weight break 2M"),
    "a gap between weight breaks": (
        _set(("tariff", "weight_breaks", "5C", "min_lb"), 600),
        "weight breaks L5C and 5C are not contiguous (L5C ends at 499 lb, 5C starts at 600 lb)"),
    "a negative minimum charge": (
        _set(("tariff", "minimum_charge"), -1), "tariff.minimum_charge"),
    "a fuel week that is not an ISO week": (
        _set(("fuel_surcharge_schedule", "May wk 1"), 0.29), "fuel week 'May wk 1'"),
    "fuel entered as a percentage, not a fraction": (
        _set(("fuel_surcharge_schedule", "2026-W19"), 29.2),
        "fuel surcharge for 2026-W19 must be a fraction"),
    "a validity rule the engine cannot check": (
        _set(("accessorials", "LIFTGATE", "valid_for"), ["no_dock_anywhere"]),
        "accessorial LIFTGATE: unknown validity rule 'no_dock_anywhere'"),
    "no validity rule at all": (
        _set(("accessorials", "LIFTGATE", "valid_for"), []),
        "accessorial LIFTGATE: valid_for must list at least one rule"),
    "an unknown billing basis": (
        _set(("accessorials", "LIFTGATE", "basis"), "per_mile"),
        "accessorial LIFTGATE: basis must be one of flat, per_unit"),
    "an accessorial rate that is text": (
        _set(("accessorials", "LIFTGATE", "rate"), "95.00"),
        "accessorial LIFTGATE: rate must be a non-negative number"),
    # The one that matters most: a typo here silently switches the waiver OFF,
    # and every waived charge billed to that customer then audits as valid.
    "a waiver for a misspelled code": (
        _set(("customers", "ACME-1001", "waived_accessorials"), ["RESIDENTAL"]),
        "customer ACME-1001: waived accessorial 'RESIDENTAL' is not in the catalog"),
    "a free allowance for a misspelled code": (
        _set(("customers", "ACME-1001", "free_allowances"), {"DETENSION": 1}),
        "customer ACME-1001: free allowance for 'DETENSION'"),
    "a discount entered as a percentage": (
        _set(("customers", "ACME-1001", "linehaul_discount_pct"), 62),
        "customer ACME-1001: linehaul_discount_pct"),
    "no customers": (_set(("customers",), {}), "customers is missing or empty"),
    "no tariff": (_drop_tariff, "tariff.weight_breaks is missing or empty"),
    "a weight break whose bound is text": (
        _set(("tariff", "weight_breaks", "5C", "max_lb"), "999"),
        "weight break 5C: min_lb and max_lb must be numbers with 0 <= min_lb <= max_lb"),
    "a weight break that ends before it starts": (
        _set(("tariff", "weight_breaks", "5C", "max_lb"), 400),
        "weight break 5C: min_lb and max_lb must be numbers with 0 <= min_lb <= max_lb"),
    "no lanes": (_set(("tariff", "lanes"), {}), "tariff.lanes is missing or empty"),
    "a lane with no freight classes": (
        _set(("tariff", "lanes", "CHI-DEN"), {}), "lane CHI-DEN has no freight classes"),
    "no fuel schedule": (
        _set(("fuel_surcharge_schedule",), {}), "fuel_surcharge_schedule is missing or empty"),
    "no accessorials": (_set(("accessorials",), None), "accessorials is missing"),
    # must be a sentence, not a TypeError from iterating over nothing
    "a validity rule list that is null": (
        _set(("accessorials", "LIFTGATE", "valid_for"), None),
        "accessorial LIFTGATE: valid_for must list at least one rule"),
    "a discount of 100%": (
        _set(("customers", "ACME-1001", "linehaul_discount_pct"), 1.0),
        "customer ACME-1001: linehaul_discount_pct must be a fraction from 0 up to (not including) 1"),
    "waivers given as one string, not a list": (
        _set(("customers", "ACME-1001", "waived_accessorials"), "RESIDENTIAL"),
        "customer ACME-1001: waived_accessorials must be a list"),
    "a waiver entry that is not text": (
        _set(("customers", "ACME-1001", "waived_accessorials"), [7]),
        "customer ACME-1001: waived accessorial 7 is not in the catalog"),
    "free allowances given as a list": (
        _set(("customers", "ACME-1001", "free_allowances"), ["DETENTION"]),
        "customer ACME-1001: free_allowances must be an object"),
    "a negative free allowance": (
        _set(("customers", "ACME-1001", "free_allowances"), {"DETENTION": -1}),
        "customer ACME-1001: free allowance for DETENTION must be a non-negative number"),
    "a free allowance written as a word": (
        _set(("customers", "ACME-1001", "free_allowances"), {"DETENTION": "one"}),
        "customer ACME-1001: free allowance for DETENTION must be a non-negative number"),
}


def _list_breaks_backwards(rt):
    breaks = rt["tariff"]["weight_breaks"]
    rt["tariff"]["weight_breaks"] = dict(reversed(list(breaks.items())))


# Unusual is not invalid. Each of these is a table a real contract could be, and
# refusing it would be the validator being wrong, loudly, at startup.
def _one_pound_break(rt):
    breaks = rt["tariff"]["weight_breaks"]
    breaks["L5C"].update(min_lb=0, max_lb=0)        # a break that is exactly one weight
    breaks["5C"]["min_lb"] = 1


LEGAL = {
    "weight breaks listed heaviest first": _list_breaks_backwards,
    "a weight break one pound wide": _one_pound_break,
    "no minimum charge": _set(("tariff", "minimum_charge"), 0),
    "a rate under a dollar per hundredweight": _set(
        ("tariff", "lanes", "CHI-DEN", "class_85", "5M"), 0.85),
    "a week with no fuel surcharge": _set(("fuel_surcharge_schedule", "2026-W19"), 0),
    "a week with a 100% fuel surcharge": _set(("fuel_surcharge_schedule", "2026-W19"), 1),
    "an accessorial that costs nothing": _set(("accessorials", "INSIDE", "rate"), 0),
    "a customer with no discount": _set(("customers", "ACME-1001", "linehaul_discount_pct"), 0),
    "a free allowance of zero units": _set(
        ("customers", "ACME-1001", "free_allowances"), {"DETENTION": 0}),
}


@pytest.mark.parametrize("change", LEGAL.values(), ids=LEGAL.keys())
def test_unusual_but_legal_tables_are_accepted(rt, change):
    change(rt)
    assert pricing.validate_rates(rt) == []


@pytest.mark.parametrize("damage, complaint", DEFECTS.values(), ids=DEFECTS.keys())
def test_each_defect_is_named(rt, damage, complaint):
    damage(rt)
    problems = pricing.validate_rates(rt)
    assert any(complaint in p for p in problems), problems


@pytest.mark.parametrize("not_a_table", [None, [], "rates", 3])
def test_something_that_is_not_a_table(not_a_table):
    assert pricing.validate_rates(not_a_table) == ["the rate table is not a JSON object"]


def test_load_reports_every_problem_at_once(rt, tmp_path):
    rt["tariff"]["minimum_charge"] = None
    rt["customers"]["ACME-1001"]["waived_accessorials"] = ["RESIDENTAL"]
    path = tmp_path / "rates.json"
    path.write_text(json.dumps(rt), encoding="utf-8")
    with pytest.raises(pricing.RateTableError) as raised:
        pricing.load_rates(str(path))
    assert "minimum_charge" in str(raised.value) and "RESIDENTAL" in str(raised.value)


def test_load_rejects_a_file_that_is_not_json(tmp_path):
    path = tmp_path / "rates.json"
    path.write_text('{"tariff": ', encoding="utf-8")
    with pytest.raises(pricing.RateTableError, match="not valid JSON"):
        pricing.load_rates(str(path))


def test_why_the_waiver_check_exists(rt, invoice):
    # The engine itself cannot see the typo: with the waiver misspelled, ACME's
    # waived residential charge audits as a perfectly valid one.
    rt["customers"]["ACME-1001"]["waived_accessorials"] = ["RESIDENTAL"]
    inv = invoice(customer_id="ACME-1001")
    inv["dest"]["residential"] = True
    inv["lines"] = [{"ref": "A1", "type": "accessorial", "code": "RESIDENTIAL",
                     "units": 1, "amount": 48.00}]
    assert pricing.audit_invoice(rt, inv)["findings"] == []     # the miss...
    assert pricing.validate_rates(rt)                           # ...that validation prevents
