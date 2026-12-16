"""Unit tests for the deterministic engine. Expected dollars are hand-derived
literals (arithmetic in the comments), never computed by calling pricing.py."""

from datetime import date

import pytest

from invoice_audit import pricing


def acc(ref, code, amount, units=1):
    return {"ref": ref, "type": "accessorial", "code": code, "units": units, "amount": amount}


def only(findings, ref):
    hits = [f for f in findings if f["line_ref"] == ref]
    assert len(hits) == 1, f"expected exactly one finding on {ref}, got {hits}"
    return hits[0]


def linehaul_finding(rt, inv):
    return only(pricing.audit_invoice(rt, inv)["findings"], "L1")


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


def test_tolerance_is_the_same_fifty_cents_on_every_line(rt, invoice):
    # ACME CHI-DEN class_50 336 lb: 3.36 * 38.50 = 129.36 ; * 0.38 = 49.1568
    # * 1.292 = 63.5105856 -> 63.51. Billed 64.01 is exactly 50 cents over, like the
    # line above — but in binary floating point 64.01 - 63.51 is 0.5000000000000071,
    # and compared raw this line was flagged while that one passed.
    inv = invoice(customer_id="ACME-1001")
    inv["lines"][0].update(stated_class="class_50", stated_weight_lb=336, amount=64.01)
    assert pricing.audit_invoice(rt, inv)["findings"] == []
    inv["lines"][0]["amount"] = 63.01                       # 50 cents under: the same
    assert pricing.audit_invoice(rt, inv)["findings"] == []
    inv["lines"][0]["amount"] = 64.02                       # 51 cents is over, on any line
    f = linehaul_finding(rt, inv)
    assert f["type"] == "linehaul_overcharge" and f["dollar_impact"] == 0.51
    assert f["cause"] == "rate_overcharge"                  # small, but still an overcharge
    inv["lines"][0]["amount"] = 63.00
    f = linehaul_finding(rt, inv)
    assert f["type"] == "linehaul_undercharge" and f["dollar_impact"] == -0.51


def test_expected_linehaul_is_a_whole_cent_figure_with_its_working(rt):
    # 8.8 cwt * 43.60 = 383.68 ; * 0.45 = 172.656 ; * 1.292 = 223.071552 -> 223.07.
    # Every finding is measured from this number, so it is cents, not 223.072.
    total, trace = pricing.expected_linehaul(
        rt, "GLOBEX-1002", "CHI-DEN", "class_85", 880, date(2026, 5, 4))
    assert total == 223.07
    assert trace == {"weight_break": "5C", "cwt_rate": 43.60, "discount_pct": 0.55,
                     "fuel_pct": 0.292, "fuel_week": "2026-W19"}


def test_expected_linehaul_rounds_to_the_nearest_cent(rt):
    # ACME CHI-ATL class_125 2900 lb, 2026-05-20 (W21): 29 * 53.40 = 1548.60
    # * 0.38 = 588.468 ; * 1.301 = 765.596868 -> 765.60 (up, not cut to 765.59)
    total, trace = pricing.expected_linehaul(
        rt, "ACME-1001", "CHI-ATL", "class_125", 2900, date(2026, 5, 20))
    assert total == 765.60
    assert trace["weight_break"] == "1M" and trace["fuel_week"] == "2026-W21"


def test_one_pound_shipment_is_rated_at_the_minimum_charge(rt, invoice):
    # 1 lb class_85: 0.01 cwt * 52.75 = 0.53 -> floored to 95.00
    # 95.00 * 0.45 = 42.75 ; * 1.292 = 55.233 -> 55.23
    inv = invoice()
    inv["lines"][0].update(stated_weight_lb=1, amount=55.23)
    assert pricing.audit_invoice(rt, inv)["findings"] == []


# ---- root-cause diagnosis: one term --------------------------------------- #

def test_diagnoses_weight_break_error(rt, invoice):
    # 880 lb rated at L5C (52.75) instead of 5C: 8.8*52.75 = 464.20
    # * 0.45 = 208.89 ; * 1.292 = 269.88588 -> 269.89
    inv = invoice()
    inv["lines"][0]["amount"] = 269.89
    f = linehaul_finding(rt, inv)
    assert f["type"] == "linehaul_overcharge"
    assert f["cause"] == "weight_break_error"
    assert f["expected"] == 223.07
    assert f["dollar_impact"] == 46.82
    assert "L5C" in f["explanation"] and "5C" in f["explanation"]


def test_reproduction_within_two_cents_counts_on_either_side(rt, invoice):
    # The wrong-break figure is 269.89. A carrier's own rounding can land a cent or
    # two either side of it, and both sides must read the same: in binary floating
    # point 269.91 - 269.89 is a hair over 0.02 and 269.89 - 269.87 a hair under,
    # so a raw comparison named the cause for one and not for the other.
    for billed in (269.87, 269.88, 269.90, 269.91):
        inv = invoice()
        inv["lines"][0]["amount"] = billed
        assert linehaul_finding(rt, inv)["cause"] == "weight_break_error", billed
    for billed in (269.86, 269.92):                 # three cents off is not a reproduction
        inv = invoice()
        inv["lines"][0]["amount"] = billed
        assert linehaul_finding(rt, inv)["cause"] == "rate_overcharge", billed


def test_note_inside_a_rate_row_is_not_mistaken_for_a_weight_break(rt, invoice):
    # The table's convention is that a key starting with "_" is a note. One inside
    # a rate row is legal, and the search for a wrong break must step over it.
    rt["tariff"]["lanes"]["CHI-DEN"]["class_85"]["_note"] = "rates effective 2026-04-01"
    assert pricing.validate_rates(rt) == []
    inv = invoice()
    inv["lines"][0]["amount"] = 269.89
    f = linehaul_finding(rt, inv)
    assert f["cause"] == "weight_break_error" and "L5C" in f["explanation"]


def test_diagnoses_missing_discount(rt, invoice):
    # no discount at all: 383.68 * 1.292 = 495.71456 -> 495.71
    inv = invoice()
    inv["lines"][0]["amount"] = 495.71
    f = linehaul_finding(rt, inv)
    assert f["cause"] == "discount_error"
    assert "0%" in f["explanation"] and "55%" in f["explanation"]


def test_diagnoses_discount_the_carrier_printed(rt, invoice):
    # carrier states a 45% discount: 383.68 * 0.55 = 211.024 ; * 1.292 = 272.643 -> 272.64
    inv = invoice()
    inv["lines"][0].update(amount=272.64, applied_discount_pct=0.45)
    f = linehaul_finding(rt, inv)
    assert f["cause"] == "discount_error"
    assert "45%" in f["explanation"] and "as printed on the invoice" in f["explanation"]


def test_a_printed_zero_discount_is_the_carriers_statement_not_an_inference(rt, invoice):
    # The no-discount bill again (495.71), but the carrier printed the 0% it used.
    # Zero is a percentage like any other: it is quoted as printed, not guessed at.
    inv = invoice()
    inv["lines"][0].update(amount=495.71, applied_discount_pct=0.0)
    f = linehaul_finding(rt, inv)
    assert f["cause"] == "discount_error"
    assert "0% discount" in f["explanation"] and "as printed on the invoice" in f["explanation"]


def test_a_printed_zero_fuel_surcharge_is_quoted_as_printed(rt, invoice):
    # no fuel at all, printed as 0%: 172.656 * 1.0 = 172.656 -> 172.66, 50.41 under
    inv = invoice()
    inv["lines"][0].update(amount=172.66, applied_fuel_pct=0.0)
    f = linehaul_finding(rt, inv)
    assert f["type"] == "linehaul_undercharge" and f["cause"] == "fuel_surcharge_error"
    assert f["dollar_impact"] == -50.41
    assert "fuel at 0%" in f["explanation"] and "as printed on the invoice" in f["explanation"]


@pytest.mark.parametrize("field, value", [
    ("applied_discount_pct", 1.0),          # a 100% discount would make the freight free
    ("applied_discount_pct", 45),           # a percent where a fraction belongs
    ("applied_discount_pct", -0.1),
    ("applied_discount_pct", "45%"),
    ("applied_discount_pct", True),
    ("applied_discount_pct", float("nan")),
    ("applied_fuel_pct", 29.2),
    ("applied_fuel_pct", None),
])
def test_printed_percentage_that_is_not_a_usable_fraction_is_never_quoted(rt, invoice, field, value):
    # Same 300.00 bill as the printed-45% case below. A percentage the engine
    # can't use is not evidence, so the line is diagnosed as if nothing were
    # printed: 300.00 / (0.45 * 1.292) = 516.00 of base over 8.8 cwt = 58.64/cwt.
    inv = invoice()
    inv["lines"][0].update({"amount": 300.00, field: value})
    f = linehaul_finding(rt, inv)
    assert f["cause"] == "rate_overcharge" and f["dollar_impact"] == 76.93
    assert "prints" not in f["explanation"] and "as printed" not in f["explanation"]
    assert "$58.64/cwt" in f["explanation"]


def test_diagnoses_wrong_fuel_week(rt, invoice):
    # W21's 30.1% applied to a W19 shipment: 172.656 * 1.301 = 224.625 -> 224.63
    inv = invoice()
    inv["lines"][0]["amount"] = 224.63
    f = linehaul_finding(rt, inv)
    assert f["cause"] == "fuel_surcharge_error"
    assert "2026-W21" in f["explanation"]
    assert "as printed" not in f["explanation"]        # inferred, and it doesn't claim otherwise
    assert f["dollar_impact"] == 1.56


def test_printed_fuel_that_matches_another_week_says_both(rt, invoice):
    # the same bill, but this time the carrier printed the 30.1% it used
    inv = invoice()
    inv["lines"][0].update(amount=224.63, applied_fuel_pct=0.301)
    f = linehaul_finding(rt, inv)
    assert f["cause"] == "fuel_surcharge_error"
    assert "2026-W21" in f["explanation"] and "as printed on the invoice" in f["explanation"]


def test_undercharge_from_a_printed_fuel_rate_is_diagnosed_too(rt, invoice):
    # carrier prints 25.2% fuel (schedule 29.2%): 172.656 * 1.252 = 216.165 -> 216.17
    inv = invoice()
    inv["lines"][0].update(amount=216.17, applied_fuel_pct=0.252)
    f = linehaul_finding(rt, inv)
    assert f["type"] == "linehaul_undercharge" and f["cause"] == "fuel_surcharge_error"
    assert f["dollar_impact"] == -6.90


def test_unexplained_overcharge_is_a_rate_overcharge(rt, invoice):
    # Nothing reproduces 251.00, so what is left is the base rate — and the
    # explanation says which rate: 251.00 / (0.45 * 1.292) = 431.72 of base over
    # 8.8 cwt = 49.06/cwt, against the tariff's 43.60.
    inv = invoice()
    inv["lines"][0]["amount"] = 251.00
    f = linehaul_finding(rt, inv)
    assert f["cause"] == "rate_overcharge"
    assert f["dollar_impact"] == 27.93
    assert "$49.06/cwt" in f["explanation"] and "$43.60/cwt" in f["explanation"]


def test_rate_overcharge_on_a_minimum_charge_line_is_stated_as_a_base_charge(rt, invoice):
    # 100 lb is floored at the 95.00 minimum (contract 55.23, see above). Billed
    # 70.00 implies a base of 70.00 / (0.45 * 1.292) = 120.40 — a per-cwt rate
    # would be meaningless on a line the minimum governs.
    inv = invoice()
    inv["lines"][0].update(stated_class="class_50", stated_weight_lb=100, amount=70.00)
    f = linehaul_finding(rt, inv)
    assert f["cause"] == "rate_overcharge" and f["dollar_impact"] == 14.77
    assert "$120.40" in f["explanation"] and "$95.00 minimum charge" in f["explanation"]


def test_undercharge_is_informational_and_not_counted(rt, invoice):
    inv = invoice()
    inv["lines"][0]["amount"] = 200.00
    out = pricing.audit_invoice(rt, inv)
    f = only(out["findings"], "L1")
    assert f["type"] == "linehaul_undercharge"
    assert f["cause"] == "unexplained"       # no term reproduces it; it is not called a "rate overcharge"
    assert f["dollar_impact"] == -23.07
    assert out["total_overbilled"] == 0.0


# ---- root-cause diagnosis: two terms on one line -------------------------- #

def test_diagnoses_wrong_break_and_missing_discount_together(rt, invoice):
    # rated at L5C AND no discount: 8.8 * 52.75 = 464.20 ; * 1.292 = 599.7464 -> 599.75
    # neither error alone gets there (break only 269.89, no discount only 495.71)
    inv = invoice()
    inv["lines"][0]["amount"] = 599.75
    f = linehaul_finding(rt, inv)
    assert f["cause"] == "weight_break_error+discount_error"
    assert f["expected"] == 223.07 and f["dollar_impact"] == 376.68
    assert "L5C" in f["explanation"] and "0% discount" in f["explanation"]


def test_diagnoses_two_printed_terms_together(rt, invoice):
    # carrier prints a 45% discount and 34% fuel:
    # 383.68 * 0.55 = 211.024 ; * 1.34 = 282.77216 -> 282.77
    inv = invoice()
    inv["lines"][0].update(amount=282.77, applied_discount_pct=0.45, applied_fuel_pct=0.34)
    f = linehaul_finding(rt, inv)
    assert f["cause"] == "discount_error+fuel_surcharge_error"
    assert f["dollar_impact"] == 59.70
    assert f["explanation"].count("as printed on the invoice") == 2


def test_what_the_carrier_printed_outranks_a_coincidental_inference(rt, invoice):
    # A printed 45.555% discount rates to 383.68 * 0.54445 * 1.292 = 269.89 —
    # the same bill as the wrong-weight-break case above. Both stories reproduce
    # it; the printed percentage is the carrier's own statement, the break is a
    # guess, so the discount is named and the result is not "ambiguous".
    inv = invoice()
    inv["lines"][0].update(amount=269.89, applied_discount_pct=0.45555)
    f = linehaul_finding(rt, inv)
    assert f["cause"] == "discount_error"
    assert "as printed on the invoice" in f["explanation"]


def test_two_stories_that_fit_equally_well_are_reported_as_ambiguous(rt, invoice):
    # Move the L5C rate to where "wrong break" and "no discount" collide:
    # 8.8 * 96.89 = 852.632 ; * 0.45 * 1.292 = 495.72, a cent from no-discount's
    # 495.71. Nothing favors either, so neither is named.
    rt["tariff"]["lanes"]["CHI-DEN"]["class_85"]["L5C"] = 96.89
    inv = invoice()
    inv["lines"][0]["amount"] = 495.72
    f = linehaul_finding(rt, inv)
    assert f["cause"] == "ambiguous"
    assert "weight_break_error" in f["explanation"] and "discount_error" in f["explanation"]
    assert f["dollar_impact"] == 272.65       # the dollars never depended on the diagnosis


def test_printed_discount_that_leaves_a_remainder_names_the_base_rate_too(rt, invoice):
    # The printed 45% rates to 272.64. Billed 300.00 leaves 27.36 that only the
    # base rate can carry: 300.00 / (0.55 * 1.292) / 8.8 = 47.97/cwt, tariff 43.60.
    inv = invoice()
    inv["lines"][0].update(amount=300.00, applied_discount_pct=0.45)
    f = linehaul_finding(rt, inv)
    assert f["cause"] == "rate_overcharge+discount_error"
    assert f["dollar_impact"] == 76.93
    for said in ("$272.64", "$27.36", "$47.97/cwt", "$43.60/cwt"):
        assert said in f["explanation"]


def test_bill_within_tolerance_of_the_printed_terms_is_put_down_to_them(rt, invoice):
    # The printed 45% rates to 272.64. Billed 272.90 is not an exact reproduction
    # (26 cents off) but is inside the 50-cent tolerance: the printed discount is
    # the whole story, and no base-rate remainder is claimed on top of it.
    inv = invoice()
    inv["lines"][0].update(amount=272.90, applied_discount_pct=0.45)
    f = linehaul_finding(rt, inv)
    assert f["cause"] == "discount_error" and f["dollar_impact"] == 49.83
    assert "$272.64" in f["explanation"] and "within $0.26 of the bill" in f["explanation"]


def test_a_base_rate_remainder_is_claimed_only_beyond_the_tolerance(rt, invoice):
    inv = invoice()
    inv["lines"][0].update(amount=273.14, applied_discount_pct=0.45)    # 272.64 + 0.50
    assert linehaul_finding(rt, inv)["cause"] == "discount_error"
    inv["lines"][0]["amount"] = 273.15                                    # 272.64 + 0.51
    f = linehaul_finding(rt, inv)
    assert f["cause"] == "rate_overcharge+discount_error"
    assert "the remaining $0.51" in f["explanation"]


def test_bill_below_the_carriers_own_printed_terms_still_names_the_discount(rt, invoice):
    # Billed 250.00: over contract (223.07) but 22.64 UNDER the 272.64 the
    # printed 45% gives. The wrong discount is still the only cause on record.
    inv = invoice()
    inv["lines"][0].update(amount=250.00, applied_discount_pct=0.45)
    f = linehaul_finding(rt, inv)
    assert f["cause"] == "discount_error"
    assert "$22.64 more than was billed" in f["explanation"]


def test_three_wrong_terms_are_beyond_the_search_and_it_says_so(rt, invoice, monkeypatch):
    # L5C AND no discount AND W21's fuel: 464.20 * 1.301 = 603.9242 -> 603.92.
    # The search stops at two terms on purpose (every extra hypothesis is another
    # way to be wrong by coincidence), so this is reported as the remainder...
    inv = invoice()
    inv["lines"][0]["amount"] = 603.92
    f = linehaul_finding(rt, inv)
    assert f["cause"] == "rate_overcharge"
    assert "up to 2 of" in f["explanation"]
    # ...and MAX_SWAPS is the one dial that decides it.
    monkeypatch.setattr(pricing, "MAX_SWAPS", 3)
    assert linehaul_finding(rt, inv)["cause"] == \
        "weight_break_error+discount_error+fuel_surcharge_error"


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


def test_weight_beyond_every_break_is_unverifiable_and_says_which_weight(rt, invoice):
    inv = invoice()
    inv["lines"][0]["stated_weight_lb"] = 250000
    assert "250000 lb falls outside every tariff weight break" in unverifiable(rt, inv)["explanation"]


def test_rate_missing_from_a_table_that_skipped_validation_is_unverifiable(rt, invoice):
    # load_rates refuses a table with a hole in it; a table built in memory can
    # still have one, and the line is then held, not crashed on.
    del rt["tariff"]["lanes"]["CHI-DEN"]["class_85"]["5C"]
    why = unverifiable(rt, invoice())["explanation"]
    assert "no rate for class_85 at weight break 5C on lane CHI-DEN" in why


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


def test_accessorial_with_nothing_to_identify_it_is_unverifiable(rt, invoice):
    inv = invoice()
    inv["lines"].append({"ref": "A1", "type": "accessorial", "units": 1, "amount": 50.00})
    assert "no accessorial code" in unverifiable(rt, inv, ref="A1")["explanation"]


def test_line_an_earlier_stage_could_not_read_is_not_judged(rt, invoice):
    # Without the marker this line is a confident $35 phantom. With it, the
    # engine repeats what it was told instead of auditing a guess.
    inv = invoice()
    inv["lines"].append(dict(acc("A1", "MISC", 35.00), unread_reason="the model call failed"))
    f = unverifiable(rt, inv, ref="A1")
    assert "the model call failed" in f["explanation"] and f["charged"] == 35.00


def test_missing_context_only_blocks_lines_that_need_it(rt, invoice):
    # DETENTION is valid for any shipment; LIFTGATE needs the dock flags.
    inv = invoice()
    del inv["origin"], inv["dest"]
    inv["lines"] += [acc("A1", "DETENTION", 85.00, units=2), acc("A2", "LIFTGATE", 95.00)]
    out = pricing.audit_invoice(rt, inv)
    assert [f["line_ref"] for f in out["findings"]] == ["A2"]
    assert out["findings"][0]["type"] == "unverifiable_line"


# ---- shipment context: unknown is not false -------------------------------- #

def test_null_flag_is_reviewed_not_read_as_false(rt, invoice):
    # "residential": null does not mean "not residential"
    inv = invoice()
    inv["dest"]["residential"] = None
    inv["lines"].append(acc("A1", "RESIDENTIAL", 48.00))
    assert "dest.residential" in unverifiable(rt, inv, ref="A1")["explanation"]


@pytest.mark.parametrize("value", ["false", "true", "no", 0, 1, [], {}])
def test_flag_that_is_not_a_real_boolean_is_unknown(rt, invoice, value):
    # "false" is a truthy string and 0 is a falsy number; neither is an answer
    inv = invoice()
    inv["dest"]["dock"] = value
    inv["lines"].append(acc("A1", "LIFTGATE", 95.00))
    assert "dest.dock" in unverifiable(rt, inv, ref="A1")["explanation"]


def test_one_definite_basis_outweighs_an_unknown_one(rt, invoice):
    # LIFTGATE needs a dock missing at EITHER end; the destination settles it
    inv = invoice()
    inv["origin"]["dock"], inv["dest"]["dock"] = None, False
    inv["lines"].append(acc("A1", "LIFTGATE", 95.00))
    assert pricing.audit_invoice(rt, inv)["findings"] == []


def test_unknown_basis_with_no_definite_one_names_what_is_missing(rt, invoice):
    inv = invoice()
    inv["origin"]["dock"], inv["dest"]["dock"] = None, True
    inv["lines"].append(acc("A1", "LIFTGATE", 95.00))
    why = unverifiable(rt, inv, ref="A1")["explanation"]
    assert "origin.dock" in why and "dest.dock" not in why


def test_limited_access_at_either_end(rt, invoice):
    inv = invoice()
    inv["lines"].append(acc("A1", "LIMITED", 88.00))
    inv["origin"]["limited_access"], inv["dest"]["limited_access"] = None, True
    assert pricing.audit_invoice(rt, inv)["findings"] == []
    inv["dest"]["limited_access"] = False
    unverifiable(rt, inv, ref="A1")
    inv["origin"]["limited_access"] = False
    assert only(pricing.audit_invoice(rt, inv)["findings"], "A1")["type"] == "unauthorized_accessorial"


def test_validity_rule_the_engine_does_not_know_is_reviewed_not_guessed(rt, invoice):
    # load_rates refuses a table like this; one built in memory must still not be
    # read as "no rule holds, so the charge is unauthorized".
    rt["accessorials"]["LIFTGATE"]["valid_for"] = ["no_dock_dest", "hazmat_site"]
    inv = invoice()
    inv["lines"].append(acc("A1", "LIFTGATE", 95.00))
    why = unverifiable(rt, inv, ref="A1")["explanation"]
    assert "validity rule for LIFTGATE (hazmat_site) is not one this engine can check" in why
    # ...while a rule it does know, and that holds, still settles it
    inv["dest"]["dock"] = False
    assert pricing.audit_invoice(rt, inv)["findings"] == []


def test_accessorial_with_no_validity_rule_at_all_is_reviewed(rt, invoice):
    del rt["accessorials"]["LIFTGATE"]["valid_for"]
    inv = invoice()
    inv["dest"]["dock"] = False
    inv["lines"].append(acc("A1", "LIFTGATE", 95.00))
    assert "validity rule for LIFTGATE (none given)" in unverifiable(rt, inv, ref="A1")["explanation"]


def test_a_waiver_needs_no_shipment_context(rt, invoice):
    # waived is waived, whether or not we know the destination is residential
    inv = invoice(customer_id="ACME-1001")
    inv["dest"]["residential"] = None
    inv["lines"] = [acc("A1", "RESIDENTIAL", 48.00)]
    f = only(pricing.audit_invoice(rt, inv)["findings"], "A1")
    assert f["type"] == "waived_charge_violation" and f["confidence"] == "high"


# ---- accessorials --------------------------------------------------------- #

def test_valid_accessorial_is_clean(rt, invoice):
    inv = invoice()
    inv["lines"].append(acc("A1", "DETENTION", 85.00, units=2))   # 2 * 42.50
    assert pricing.audit_invoice(rt, inv)["findings"] == []


def test_accessorial_tolerance_is_fifty_cents_inclusive(rt, invoice):
    inv = invoice()
    inv["dest"]["dock"] = False
    inv["lines"].append(acc("A1", "LIFTGATE", 95.50))            # contract 95.00
    assert pricing.audit_invoice(rt, inv)["findings"] == []
    inv["lines"][1]["amount"] = 95.51
    out = pricing.audit_invoice(rt, inv)
    f = only(out["findings"], "A1")
    assert f["type"] == "accessorial_overcharge" and f["dollar_impact"] == 0.51
    assert out["total_overbilled"] == 0.51      # under a dollar is still money claimed


def test_accessorial_tolerance_does_not_depend_on_how_the_rate_is_stored(rt, invoice):
    # the same 50 cents against a rate binary floating point can't hold exactly:
    # 64.01 - 63.51 computes to 0.5000000000000071
    rt["accessorials"]["INSIDE"]["rate"] = 63.51
    inv = invoice()
    inv["shipment"]["inside_requested"] = True
    inv["lines"].append(acc("A1", "INSIDE", 64.01))
    assert pricing.audit_invoice(rt, inv)["findings"] == []
    inv["lines"][1]["amount"] = 64.02
    assert only(pricing.audit_invoice(rt, inv)["findings"], "A1")["dollar_impact"] == 0.51


def test_accessorial_line_without_a_unit_count_is_one_unit(rt, invoice):
    inv = invoice()
    inv["lines"].append({"ref": "A1", "type": "accessorial", "code": "DETENTION", "amount": 42.50})
    assert pricing.audit_invoice(rt, inv)["findings"] == []


def test_expected_accessorial_is_a_whole_cent_figure(rt, invoice):
    # a third of a detention unit, as a billing system prints it: 42.50 * 0.333 = 14.1525
    assert pricing.expected_accessorial(
        rt, "GLOBEX-1002", "DETENTION", 0.333, invoice()) == (14.15, "ok")
    # and a flat rate a contract happens to carry to a tenth of a cent
    rt["accessorials"]["INSIDE"]["rate"] = 78.004
    inv = invoice()
    inv["shipment"]["inside_requested"] = True
    assert pricing.expected_accessorial(rt, "GLOBEX-1002", "INSIDE", 1, inv) == (78.00, "ok")


def test_part_units_are_priced_pro_rata(rt, invoice):
    # 1.5 detention units (45 minutes) at 42.50 = 63.75
    inv = invoice()
    inv["lines"].append(acc("A1", "DETENTION", 63.75, units=1.5))
    assert pricing.audit_invoice(rt, inv)["findings"] == []


def test_charge_for_zero_units_is_owed_nothing(rt, invoice):
    inv = invoice()
    inv["lines"].append(acc("A1", "DETENTION", 42.50, units=0))
    f = only(pricing.audit_invoice(rt, inv)["findings"], "A1")
    assert f["type"] == "accessorial_overcharge" and f["confidence"] == "high"
    assert f["expected"] == 0.0 and f["dollar_impact"] == 42.50
    assert "0 billable unit(s) at $42.50 = $0.00" in f["explanation"]


def test_unauthorized_liftgate_when_both_ends_have_docks(rt, invoice):
    inv = invoice()
    inv["lines"].append(acc("A1", "LIFTGATE", 95.00))
    f = only(pricing.audit_invoice(rt, inv)["findings"], "A1")
    assert f["type"] == "unauthorized_accessorial"
    assert f["dollar_impact"] == 95.00
    assert f["explanation"] == "LIFTGATE billed without a valid shipment basis."


def test_waived_charge_violation(rt, invoice):
    inv = invoice(customer_id="ACME-1001")
    inv["dest"]["residential"] = True
    inv["lines"] = [acc("A1", "RESIDENTIAL", 48.00)]
    f = only(pricing.audit_invoice(rt, inv)["findings"], "A1")
    assert f["type"] == "waived_charge_violation"
    assert f["explanation"] == "RESIDENTIAL is waived for this customer per contract."


def test_phantom_accessorial(rt, invoice):
    inv = invoice()
    inv["lines"].append(acc("A1", "MISC", 35.00))
    f = only(pricing.audit_invoice(rt, inv)["findings"], "A1")
    assert f["type"] == "phantom_accessorial" and f["confidence"] == "high"
    assert f["expected"] == 0.0 and f["dollar_impact"] == 35.00
    assert f["explanation"] == "MISC does not map to any contracted accessorial."


def test_free_allowance_reduces_expected(rt, invoice):
    # ACME gets 1 free detention unit: 3 units -> 2 billable -> 85.00, billed 127.50
    inv = invoice(customer_id="ACME-1001")
    inv["lines"] = [acc("A1", "DETENTION", 127.50, units=3)]
    f = only(pricing.audit_invoice(rt, inv)["findings"], "A1")
    assert f["type"] == "accessorial_overcharge"
    assert f["expected"] == 85.00 and f["dollar_impact"] == 42.50
    assert "2 billable unit(s) (3 billed, 1 free) at $42.50 = $85.00" in f["explanation"]


def test_units_inside_the_free_allowance_owe_nothing(rt, invoice):
    # ACME's first detention unit is free, so one unit billed at 42.50 is 42.50 over
    inv = invoice(customer_id="ACME-1001")
    inv["lines"] = [acc("A1", "DETENTION", 42.50)]
    f = only(pricing.audit_invoice(rt, inv)["findings"], "A1")
    assert f["type"] == "accessorial_overcharge"
    assert f["expected"] == 0.0 and f["dollar_impact"] == 42.50
    assert "0 billable unit(s) (1 billed, 1 free)" in f["explanation"]


# ---- accessorials: the contract's billing basis ---------------------------- #

def test_flat_charge_billed_for_two_units_is_held_for_review(rt, invoice):
    # LIFTGATE is a flat 95.00. Two units at 190.00 may be a liftgate at each end
    # or one fee doubled; the contract supports one, a person decides the other.
    inv = invoice()
    inv["dest"]["dock"] = False
    inv["lines"].append(acc("A1", "LIFTGATE", 190.00, units=2))
    out = pricing.audit_invoice(rt, inv)
    f = only(out["findings"], "A1")
    assert f["type"] == "excess_units" and f["confidence"] == "low"
    assert f["expected"] == 95.00 and f["dollar_impact"] == 95.00
    assert out["total_overbilled"] == 0.0


def test_flat_charge_billed_once_is_clean_whatever_units_it_claims(rt, invoice):
    inv = invoice()
    inv["dest"]["dock"] = False
    inv["lines"].append(acc("A1", "LIFTGATE", 95.00, units=2))
    assert pricing.audit_invoice(rt, inv)["findings"] == []


def test_flat_charge_overbilled_for_one_unit_is_asserted(rt, invoice):
    inv = invoice()
    inv["dest"]["dock"] = False
    inv["lines"].append(acc("A1", "LIFTGATE", 120.00))
    f = only(pricing.audit_invoice(rt, inv)["findings"], "A1")
    assert f["type"] == "accessorial_overcharge" and f["confidence"] == "high"
    assert f["expected"] == 95.00 and f["dollar_impact"] == 25.00
    assert "flat charge of $95.00" in f["explanation"]


def test_flat_charge_inside_a_free_allowance_owes_nothing(rt, invoice):
    rt["customers"]["GLOBEX-1002"]["free_allowances"] = {"INSIDE": 1}
    inv = invoice()
    inv["shipment"]["inside_requested"] = True
    inv["lines"].append(acc("A1", "INSIDE", 78.00))
    f = only(pricing.audit_invoice(rt, inv)["findings"], "A1")
    assert f["expected"] == 0.0 and f["dollar_impact"] == 78.00
    assert "no billable units (1 billed, 1 free)" in f["explanation"]


def test_billing_basis_the_engine_does_not_know_is_reviewed(rt, invoice):
    rt["accessorials"]["DETENTION"]["basis"] = "per_mile"
    inv = invoice()
    inv["lines"].append(acc("A1", "DETENTION", 85.00, units=2))
    assert "flat or a per-unit" in unverifiable(rt, inv, ref="A1")["explanation"]


# ---- repeats --------------------------------------------------------------- #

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


def test_the_same_freight_billed_twice_is_held_for_review(rt, invoice):
    inv = invoice()
    inv["lines"].append(dict(inv["lines"][0], ref="L2"))
    out = pricing.audit_invoice(rt, inv)
    assert [f["line_ref"] for f in out["findings"]] == ["L2"]
    f = out["findings"][0]
    assert f["type"] == "duplicate_charge" and f["confidence"] == "low"
    assert f["dollar_impact"] == 223.07 and "billed on L1" in f["explanation"]
    assert out["total_overbilled"] == 0.0


def test_second_linehaul_for_another_class_is_rated_on_its_own(rt, invoice):
    # a multi-class shipment, not a repeat. class_50 at 880 lb:
    # 8.8 * 31.20 = 274.56 ; * 0.45 = 123.552 ; * 1.292 = 159.629 -> 159.63
    inv = invoice()
    inv["lines"].append({"ref": "L2", "type": "linehaul", "stated_class": "class_50",
                         "stated_weight_lb": 880, "amount": 159.63})
    assert pricing.audit_invoice(rt, inv)["findings"] == []
    inv["lines"][1]["amount"] = 179.63
    f = only(pricing.audit_invoice(rt, inv)["findings"], "L2")
    assert f["type"] == "linehaul_overcharge"
    assert f["expected"] == 159.63 and f["dollar_impact"] == 20.00


# ---- line refs ------------------------------------------------------------- #

def test_every_line_gets_a_distinct_ref():
    lines = [{"ref": "A1"}, {"ref": "A1"}, {}, {"ref": None}, {"ref": " "}, "junk",
             {"ref": 7}, {"ref": "A1"}, {"ref": True}]
    refs = pricing.unique_refs(lines)
    assert refs == ["A1", "A1#2", "#3", "#4", "#5", "#6", "7", "A1#3", "#9"]
    assert pricing.unique_refs([{"ref": r} for r in refs]) == refs     # idempotent


def test_repeat_line_carrying_the_same_ref_is_still_a_repeat(rt, invoice):
    # Two lines both called A1 used to shadow each other, hiding the duplicate.
    inv = invoice()
    inv["lines"] += [acc("A1", "DETENTION", 42.50), acc("A1", "DETENTION", 42.50)]
    f = only(pricing.audit_invoice(rt, inv)["findings"], "A1#2")
    assert f["type"] == "duplicate_charge" and "billed on A1;" in f["explanation"]


# ---- malformed input: findings, never an exception -------------------------- #

@pytest.mark.parametrize("inv", [None, "an invoice", 42, [], {}, {"lines": None},
                                 {"lines": "L1"}, {"lines": []}])
def test_invoice_with_nothing_to_audit_says_so(rt, inv):
    out = pricing.audit_invoice(rt, inv)
    assert [f["type"] for f in out["findings"]] == ["unverifiable_invoice"]
    refusal = out["findings"][0]
    assert refusal["line_ref"] == pricing.INVOICE_REF and refusal["confidence"] == "low"
    # nothing was priced, so no figure of any kind is attached to the refusal
    assert (refusal["charged"], refusal["expected"], refusal["dollar_impact"]) == (None, None, 0.0)
    assert out["total_overbilled"] == 0.0


def _set_line(index, **fields):
    return lambda inv: inv["lines"][index].update(fields)


MALFORMED = {
    "a line that is not an object": lambda inv: inv["lines"].append("A2  Liftgate  $95.00"),
    "lane is a list": lambda inv: inv.update(lane=["CHI", "DEN"]),
    "customer is an object": lambda inv: inv.update(customer_id={"id": 1002}),
    "ship date is a number": lambda inv: inv.update(ship_date=20260504),
    "class is a number": _set_line(0, stated_class=85),
    "weight is text": _set_line(0, stated_weight_lb="880"),
    "weight is zero": _set_line(0, stated_weight_lb=0),
    "weight is negative": _set_line(0, stated_weight_lb=-880),
    "weight is too large to be a number": _set_line(0, stated_weight_lb=10 ** 400),
    "amount is NaN": _set_line(0, amount=float("nan")),
    "amount is infinite": _set_line(0, amount=float("inf")),
    "amount is a boolean": _set_line(0, amount=True),
    "amount is text": _set_line(0, amount="223.07"),
    "amount is too large to be a number": _set_line(0, amount=10 ** 400),
    "line type is missing": _set_line(0, type=None),
    "code is a list": _set_line(1, code=["DETENTION"]),
    "units is text": _set_line(1, units="two"),
    "units is negative": _set_line(1, units=-2),
    "units is NaN": _set_line(1, units=float("nan")),
}


@pytest.mark.parametrize("damage", MALFORMED.values(), ids=MALFORMED.keys())
def test_malformed_field_becomes_a_review_item(rt, invoice, damage):
    inv = invoice()
    inv["lines"].append(acc("A1", "DETENTION", 85.00, units=2))
    damage(inv)
    out = pricing.audit_invoice(rt, inv)            # must not raise
    assert out["findings"], "a malformed line was passed as clean"
    assert {f["type"] for f in out["findings"]} == {"unverifiable_line"}
    assert all(f["confidence"] == "low" and f["dollar_impact"] == 0.0 for f in out["findings"])
    assert out["total_overbilled"] == 0.0


# ---- invoice total reconciliation ----------------------------------------- #

def test_matching_invoice_total_is_silent(rt, invoice):
    assert pricing.audit_invoice(rt, invoice(invoice_total=223.07))["findings"] == []


def test_total_above_line_sum_goes_to_review(rt, invoice):
    out = pricing.audit_invoice(rt, invoice(invoice_total=301.07))
    f = only(out["findings"], pricing.INVOICE_REF)
    assert f["type"] == "total_mismatch" and f["confidence"] == "low"
    assert f["dollar_impact"] == 78.00
    assert out["total_overbilled"] == 0.0


def test_total_below_line_sum_goes_to_review_too(rt, invoice):
    # a total SMALLER than its lines is just as unexplained as a larger one
    out = pricing.audit_invoice(rt, invoice(invoice_total=200.00))
    f = only(out["findings"], pricing.INVOICE_REF)
    assert f["type"] == "total_mismatch" and f["dollar_impact"] == -23.07
    assert f["charged"] == 200.00 and f["expected"] == 223.07
    assert out["total_overbilled"] == 0.0


def test_a_one_cent_gap_in_the_total_is_reported(rt, invoice):
    # line tolerance (50 cents) is for rating differences; a printed total either
    # is the sum of its lines or it is not
    out = pricing.audit_invoice(rt, invoice(invoice_total=223.08))
    f = only(out["findings"], pricing.INVOICE_REF)
    assert f["type"] == "total_mismatch" and f["dollar_impact"] == 0.01


def test_sub_cent_digits_in_billed_amounts_are_read_to_the_cent(rt, invoice):
    # 223.074 and 85.004 are 223.07 and 85.00. Their stray digits must not add up
    # to a phantom gap against the printed total (308.07)...
    inv = invoice(invoice_total=308.07)
    inv["lines"][0]["amount"] = 223.074
    inv["lines"].append(acc("A1", "DETENTION", 85.004, units=2))
    assert pricing.audit_invoice(rt, inv)["findings"] == []
    # ...and an overcharge on such a line is quoted in cents as well
    inv["lines"][0]["amount"] = 251.004
    inv["invoice_total"] = 336.00
    out = pricing.audit_invoice(rt, inv)
    assert [f["line_ref"] for f in out["findings"]] == ["L1"]
    assert out["findings"][0]["charged"] == 251.00
    assert out["findings"][0]["dollar_impact"] == 27.93
    # ...as is the amount on a line that is only held
    inv["lines"].append(dict(acc("A2", "MISC", 35.004), unread_reason="the model call failed"))
    del inv["invoice_total"]
    assert only(pricing.audit_invoice(rt, inv)["findings"], "A2")["charged"] == 35.00
    # ...and a printed total that does not match: 251.00 + 85.00 + 35.00 = 371.00
    inv["invoice_total"] = 400.004
    gap = only(pricing.audit_invoice(rt, inv)["findings"], pricing.INVOICE_REF)
    assert (gap["charged"], gap["expected"], gap["dollar_impact"]) == (400.00, 371.00, 29.00)


def test_total_not_reconciled_when_a_line_amount_is_unreadable(rt, invoice):
    # the sum is known to be incomplete, so a mismatch would be noise
    inv = invoice(invoice_total=500.00)
    del inv["lines"][0]["amount"]
    types = [f["type"] for f in pricing.audit_invoice(rt, inv)["findings"]]
    assert types == ["unverifiable_line"]


def test_total_that_cannot_be_read_is_reported_not_skipped(rt, invoice):
    # "223.07" as text is a check that could not be run, which is not a pass
    out = pricing.audit_invoice(rt, invoice(invoice_total="223.07"))
    f = only(out["findings"], pricing.INVOICE_REF)
    assert f["type"] == "unverifiable_total" and f["confidence"] == "low"
    assert f["dollar_impact"] == 0.0
