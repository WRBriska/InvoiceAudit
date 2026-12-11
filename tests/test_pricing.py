"""Unit tests for the deterministic engine. Expected dollars are hand-derived
literals (arithmetic in the comments), never computed by calling pricing.py."""

import pricing


def acc(ref, code, amount, units=1):
    return {"ref": ref, "type": "accessorial", "code": code, "units": units, "amount": amount}


def only(findings, ref):
    hits = [f for f in findings if f["line_ref"] == ref]
    assert len(hits) == 1, f"expected exactly one finding on {ref}, got {hits}"
    return hits[0]


# ---- weight breaks -------------------------------------------------------- #

def test_weight_break_boundaries(rt):
    assert pricing.weight_break_for(rt, 499) == "L5C"
    assert pricing.weight_break_for(rt, 500) == "5C"
    assert pricing.weight_break_for(rt, 999) == "5C"
    assert pricing.weight_break_for(rt, 1000) == "1M"


def test_fractional_weight_does_not_fall_between_breaks(rt):
    # 499.5 lb sits in the gap between L5C's max (499) and 5C's min (500)
    assert pricing.weight_break_for(rt, 499.5) == "L5C"
    assert pricing.weight_break_for(rt, 999.9) == "5C"


def test_weight_beyond_every_break_is_none(rt):
    assert pricing.weight_break_for(rt, 250000) is None


# ---- linehaul ------------------------------------------------------------- #

def test_clean_invoice_has_no_findings(rt, invoice):
    out = pricing.audit_invoice(rt, invoice())
    assert out["findings"] == []
    assert out["total_overbilled"] == 0.0


def test_minimum_charge_floor(rt, invoice):
    # 100 lb class_50 CHI-DEN: 1.0 * 38.50 = 38.50 -> floored to 95.00
    # 95.00 * 0.45 = 42.75 ; * 1.292 = 55.233 -> 55.23
    inv = invoice()
    inv["lines"][0].update(stated_class="class_50", stated_weight_lb=100, amount=55.23)
    assert pricing.audit_invoice(rt, inv)["findings"] == []


def test_variance_inside_tolerance_is_not_flagged(rt, invoice):
    inv = invoice()
    inv["lines"][0]["amount"] = 223.07 + 0.50
    assert pricing.audit_invoice(rt, inv)["findings"] == []


# ---- root-cause diagnosis ------------------------------------------------- #

def test_diagnoses_weight_break_error(rt, invoice):
    # 880 lb rated at L5C (52.75) instead of 5C: 8.8*52.75 = 464.20
    # * 0.45 = 208.89 ; * 1.292 = 269.88588 -> 269.89
    inv = invoice()
    inv["lines"][0]["amount"] = 269.89
    f = only(pricing.audit_invoice(rt, inv)["findings"], "L1")
    assert f["type"] == "linehaul_overcharge"
    assert f["cause"] == "weight_break_error"
    assert f["expected"] == 223.07
    assert f["dollar_impact"] == 46.82
    assert "L5C" in f["explanation"] and "5C" in f["explanation"]


def test_diagnoses_missing_discount(rt, invoice):
    # no discount at all: 383.68 * 1.292 = 495.71456 -> 495.71
    inv = invoice()
    inv["lines"][0]["amount"] = 495.71
    f = only(pricing.audit_invoice(rt, inv)["findings"], "L1")
    assert f["cause"] == "discount_error"
    assert "0%" in f["explanation"] and "55%" in f["explanation"]


def test_diagnoses_discount_the_carrier_printed(rt, invoice):
    # carrier states a 45% discount: 383.68 * 0.55 = 211.024 ; * 1.292 = 272.643 -> 272.64
    inv = invoice()
    inv["lines"][0].update(amount=272.64, applied_discount_pct=0.45)
    f = only(pricing.audit_invoice(rt, inv)["findings"], "L1")
    assert f["cause"] == "discount_error"
    assert "45%" in f["explanation"]


def test_diagnoses_wrong_fuel_week(rt, invoice):
    # W21's 30.1% applied to a W19 shipment: 172.656 * 1.301 = 224.625 -> 224.63
    inv = invoice()
    inv["lines"][0]["amount"] = 224.63
    f = only(pricing.audit_invoice(rt, inv)["findings"], "L1")
    assert f["cause"] == "fuel_surcharge_error"
    assert "2026-W21" in f["explanation"]
    assert f["dollar_impact"] == 1.56


def test_unexplained_overcharge_is_a_rate_overcharge(rt, invoice):
    inv = invoice()
    inv["lines"][0]["amount"] = 251.00   # reproduces under no single-parameter swap
    f = only(pricing.audit_invoice(rt, inv)["findings"], "L1")
    assert f["cause"] == "rate_overcharge"
    assert f["dollar_impact"] == 27.93


def test_undercharge_is_informational_and_not_counted(rt, invoice):
    inv = invoice()
    inv["lines"][0]["amount"] = 200.00
    out = pricing.audit_invoice(rt, inv)
    f = only(out["findings"], "L1")
    assert f["type"] == "linehaul_undercharge"
    assert f["dollar_impact"] == -23.07
    assert out["total_overbilled"] == 0.0


# ---- unverifiable lines: review, never a crash or a guess ------------------ #

def unverifiable(rt, inv, ref="L1"):
    out = pricing.audit_invoice(rt, inv)
    f = only(out["findings"], ref)
    assert f["type"] == "unverifiable_line"
    assert f["confidence"] == "low"
    assert f["expected"] is None and f["dollar_impact"] == 0.0
    assert out["total_overbilled"] == 0.0
    return f


def test_unknown_lane_is_unverifiable(rt, invoice):
    assert "lane" in unverifiable(rt, invoice(lane="NYC-MIA"))["explanation"]


def test_missing_class_is_unverifiable(rt, invoice):
    inv = invoice()
    del inv["lines"][0]["stated_class"]
    assert "class" in unverifiable(rt, inv)["explanation"]


def test_missing_weight_is_unverifiable(rt, invoice):
    inv = invoice()
    del inv["lines"][0]["stated_weight_lb"]
    assert "weight" in unverifiable(rt, inv)["explanation"]


def test_ship_date_outside_fuel_schedule_is_unverifiable(rt, invoice):
    assert "fuel" in unverifiable(rt, invoice(ship_date="2026-09-01"))["explanation"]


def test_malformed_ship_date_is_unverifiable(rt, invoice):
    assert "ship date" in unverifiable(rt, invoice(ship_date="5/4/26"))["explanation"]


def test_unknown_customer_is_unverifiable(rt, invoice):
    assert "contract" in unverifiable(rt, invoice(customer_id="NOBODY-9"))["explanation"]


def test_missing_amount_is_unverifiable(rt, invoice):
    inv = invoice()
    del inv["lines"][0]["amount"]
    f = unverifiable(rt, inv)
    assert f["charged"] is None


def test_unknown_line_type_is_unverifiable(rt, invoice):
    inv = invoice()
    inv["lines"].append({"ref": "X1", "type": "mystery", "amount": 10.0})
    unverifiable(rt, inv, ref="X1")


def test_missing_context_only_blocks_lines_that_need_it(rt, invoice):
    # DETENTION is valid for any shipment; LIFTGATE needs the dock flags.
    inv = invoice()
    del inv["origin"], inv["dest"]
    inv["lines"] += [acc("A1", "DETENTION", 85.00, units=2), acc("A2", "LIFTGATE", 95.00)]
    out = pricing.audit_invoice(rt, inv)
    assert [f["line_ref"] for f in out["findings"]] == ["A2"]
    assert out["findings"][0]["type"] == "unverifiable_line"


# ---- accessorials --------------------------------------------------------- #

def test_valid_accessorial_is_clean(rt, invoice):
    inv = invoice()
    inv["lines"].append(acc("A1", "DETENTION", 85.00, units=2))   # 2 * 42.50
    assert pricing.audit_invoice(rt, inv)["findings"] == []


def test_unauthorized_liftgate_when_both_ends_have_docks(rt, invoice):
    inv = invoice()
    inv["lines"].append(acc("A1", "LIFTGATE", 95.00))
    f = only(pricing.audit_invoice(rt, inv)["findings"], "A1")
    assert f["type"] == "unauthorized_accessorial"
    assert f["dollar_impact"] == 95.00


def test_waived_charge_violation(rt, invoice):
    inv = invoice(customer_id="ACME-1001")
    inv["dest"]["residential"] = True
    inv["lines"] = [acc("A1", "RESIDENTIAL", 48.00)]
    f = only(pricing.audit_invoice(rt, inv)["findings"], "A1")
    assert f["type"] == "waived_charge_violation"


def test_phantom_accessorial(rt, invoice):
    inv = invoice()
    inv["lines"].append(acc("A1", "MISC", 35.00))
    f = only(pricing.audit_invoice(rt, inv)["findings"], "A1")
    assert f["type"] == "phantom_accessorial" and f["confidence"] == "high"


def test_free_allowance_reduces_expected(rt, invoice):
    # ACME gets 1 free detention unit: 3 units -> 2 billable -> 85.00, billed 127.50
    inv = invoice(customer_id="ACME-1001")
    inv["lines"] = [acc("A1", "DETENTION", 127.50, units=3)]
    f = only(pricing.audit_invoice(rt, inv)["findings"], "A1")
    assert f["type"] == "accessorial_overcharge"
    assert f["expected"] == 85.00 and f["dollar_impact"] == 42.50


def test_repeat_of_a_valid_charge_is_deferred_not_asserted(rt, invoice):
    inv = invoice()
    inv["lines"] += [acc("A1", "DETENTION", 42.50), acc("A2", "DETENTION", 42.50)]
    out = pricing.audit_invoice(rt, inv)
    f = only(out["findings"], "A2")
    assert f["type"] == "duplicate_charge" and f["confidence"] == "low"
    assert out["total_overbilled"] == 0.0     # low-confidence dollars are not claimed


def test_repeat_of_a_waived_charge_is_asserted_both_times(rt, invoice):
    # A waived charge is wrong on every line it appears on — the second copy is
    # not an "ambiguous duplicate" to be parked in review.
    inv = invoice(customer_id="ACME-1001")
    inv["dest"]["residential"] = True
    inv["lines"] = [acc("A1", "RESIDENTIAL", 48.00), acc("A2", "RESIDENTIAL", 48.00)]
    out = pricing.audit_invoice(rt, inv)
    assert [f["type"] for f in out["findings"]] == ["waived_charge_violation"] * 2
    assert all(f["confidence"] == "high" for f in out["findings"])
    assert out["total_overbilled"] == 96.00


# ---- invoice total reconciliation ----------------------------------------- #

def test_matching_invoice_total_is_silent(rt, invoice):
    assert pricing.audit_invoice(rt, invoice(invoice_total=223.07))["findings"] == []


def test_total_above_line_sum_goes_to_review(rt, invoice):
    out = pricing.audit_invoice(rt, invoice(invoice_total=301.07))
    f = only(out["findings"], pricing.INVOICE_REF)
    assert f["type"] == "total_mismatch" and f["confidence"] == "low"
    assert f["dollar_impact"] == 78.00
    assert out["total_overbilled"] == 0.0


def test_total_not_reconciled_when_a_line_amount_is_unreadable(rt, invoice):
    # the sum is known to be incomplete, so a mismatch would be noise
    inv = invoice(invoice_total=500.00)
    del inv["lines"][0]["amount"]
    types = [f["type"] for f in pricing.audit_invoice(rt, inv)["findings"]]
    assert types == ["unverifiable_line"]
