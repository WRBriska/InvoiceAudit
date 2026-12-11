"""
pricing.py — deterministic audit engine.

This module contains ALL arithmetic and ALL contract-rule logic. No LLM ever
touches a number. Given a structured invoice + the rate table, it returns the
correct expected charges and a list of rule violations with exact dollar impact.

The hybrid principle in one place: the language model's job ends once a line is
turned into {code, units, stated_class, stated_weight, ...}. From there, money
is pure Python.

Two rules about what the engine refuses to do:
  * It never guesses. A line it cannot price (unknown lane, a class the extractor
    failed to read, a ship date outside the fuel schedule) becomes a low-confidence
    `unverifiable_line` finding for human review — not a crash, and not a silent pass.
  * It never asserts a cause it cannot reproduce. A linehaul variance is labeled
    with a root cause only when re-rating under that single wrong parameter lands
    on the billed amount to the cent.
"""

import json
from datetime import date

TOLERANCE = 0.50        # dollars; below this, treat charged == expected (penny noise)
CAUSE_TOLERANCE = 0.02  # dollars; how exactly a hypothesis must reproduce the charge
INVOICE_REF = "INVOICE"  # line_ref used for invoice-level (not line-level) findings


class Unverifiable(Exception):
    """A line can't be priced from the data at hand. Carries the human-readable why."""


def load_rates(path="rate_table.json"):
    with open(path) as f:
        return json.load(f)


def _is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v == v


def weight_break_for(rt, weight_lb):
    # Half-open on the upper bound so a fractional weight (499.5 lb) can't fall
    # into the gap between one break's max_lb and the next break's min_lb.
    for code, b in rt["tariff"]["weight_breaks"].items():
        if code.startswith("_"):
            continue
        if b["min_lb"] <= weight_lb < b["max_lb"] + 1:
            return code
    return None


def iso_week_key(d: date) -> str:
    y, w, _ = d.isocalendar()
    return f"{y}-W{w:02d}"


def _price_linehaul(rt, weight_lb, cwt, disc, fuel_pct):
    """The linehaul formula, once: rate -> minimum -> discount -> fuel."""
    base = max((weight_lb / 100.0) * cwt, rt["tariff"]["minimum_charge"])
    discounted = base * (1 - disc)
    return round(discounted * (1 + fuel_pct), 2)


def expected_linehaul(rt, customer_id, lane, cls, weight_lb, ship_date: date):
    """Correct linehaul: rate -> minimum -> discount -> fuel. Returns total + trace."""
    wb = weight_break_for(rt, weight_lb)
    cwt = rt["tariff"]["lanes"][lane][cls][wb]
    disc = rt["customers"][customer_id]["linehaul_discount_pct"]
    week = iso_week_key(ship_date)
    fuel_pct = rt["fuel_surcharge_schedule"][week]
    total = _price_linehaul(rt, weight_lb, cwt, disc, fuel_pct)
    return total, {
        "weight_break": wb, "cwt_rate": cwt, "discount_pct": disc,
        "fuel_pct": fuel_pct, "fuel_week": week,
    }


def _linehaul_inputs(rt, inv, line):
    """Validate everything expected_linehaul needs. Raises Unverifiable with the
    specific missing/unknown input, so the reviewer knows what to go find."""
    lane = inv.get("lane")
    lanes = rt["tariff"]["lanes"]
    if lane not in lanes or str(lane).startswith("_"):
        raise Unverifiable(f"lane {lane!r} is not in the tariff")
    cls = line.get("stated_class")
    if cls not in lanes[lane]:
        raise Unverifiable(f"freight class {cls!r} is missing or not rated on lane {lane}")
    weight = line.get("stated_weight_lb")
    if not _is_number(weight) or weight <= 0:
        raise Unverifiable(f"stated weight {weight!r} is missing or not a positive number")
    if weight_break_for(rt, weight) is None:
        raise Unverifiable(f"stated weight {weight} lb falls outside every tariff weight break")
    try:
        ship_date = date.fromisoformat(inv.get("ship_date"))
    except (TypeError, ValueError):
        raise Unverifiable(f"ship date {inv.get('ship_date')!r} is missing or not an ISO date")
    week = iso_week_key(ship_date)
    if week not in rt["fuel_surcharge_schedule"]:
        raise Unverifiable(f"no fuel surcharge on file for {week} (ship date {ship_date})")
    return lane, cls, weight, ship_date


def diagnose_linehaul(rt, lane, cls, weight_lb, charged, trace, line=None):
    """Explain a linehaul variance: which single wrong parameter reproduces the bill?

    Returns (cause, detail). Each hypothesis re-rates the shipment with exactly one
    contract parameter swapped and is accepted only if it lands on the charged
    amount within CAUSE_TOLERANCE. Percentages the carrier printed on the line
    (applied_discount_pct / applied_fuel_pct) are tried first — they are the
    carrier's own statement of what it did. If nothing reproduces the charge, the
    variance is a plain rate overcharge: no contract parameter accounts for it.
    """
    line = line or {}
    wb, disc, fuel = trace["weight_break"], trace["discount_pct"], trace["fuel_pct"]
    cwt, week = trace["cwt_rate"], trace["fuel_week"]

    def hits(cwt_=cwt, disc_=disc, fuel_=fuel):
        return abs(_price_linehaul(rt, weight_lb, cwt_, disc_, fuel_) - charged) <= CAUSE_TOLERANCE

    def discount_detail(d):
        return f"Charge reproduces with a {d:.0%} discount; contract is {disc:.0%}."

    def fuel_detail(p, other_week=None):
        src = f" (the {other_week} rate)" if other_week else ""
        return f"Charge reproduces with fuel at {p:.1%}{src}; schedule for {week} is {fuel:.1%}."

    stated_disc = line.get("applied_discount_pct")
    stated_fuel = line.get("applied_fuel_pct")
    disc_differs = _is_number(stated_disc) and abs(stated_disc - disc) > 1e-9
    fuel_differs = _is_number(stated_fuel) and abs(stated_fuel - fuel) > 1e-9

    if disc_differs and hits(disc_=stated_disc):
        return "discount_error", discount_detail(stated_disc)
    if fuel_differs and hits(fuel_=stated_fuel):
        return "fuel_surcharge_error", fuel_detail(stated_fuel)

    for other_wb, other_cwt in rt["tariff"]["lanes"][lane][cls].items():
        if other_wb != wb and hits(cwt_=other_cwt):
            return "weight_break_error", (
                f"Charge reproduces when rated at break {other_wb} (${other_cwt:.2f}/cwt); "
                f"stated weight {weight_lb} lb belongs in {wb} (${cwt:.2f}/cwt).")

    if disc > 0 and hits(disc_=0.0):
        return "discount_error", discount_detail(0.0)
    for other_week, pct in rt["fuel_surcharge_schedule"].items():
        if other_week.startswith("_") or other_week == week:
            continue
        if abs(pct - fuel) > 1e-9 and hits(fuel_=pct):
            return "fuel_surcharge_error", fuel_detail(pct, other_week)

    # The carrier printed a non-contract percentage but the arithmetic doesn't
    # reconcile to it exactly: still the best available explanation, said plainly.
    if disc_differs:
        return "discount_error", (f"Invoice states a {stated_disc:.0%} discount; "
                                  f"contract is {disc:.0%}.")
    if fuel_differs:
        return "fuel_surcharge_error", (f"Invoice states fuel at {stated_fuel:.1%}; "
                                        f"schedule for {week} is {fuel:.1%}.")
    if charged > _price_linehaul(rt, weight_lb, cwt, disc, fuel):
        return "rate_overcharge", ("Discount, fuel week and weight break all reconcile; "
                                   "the base rate itself is above tariff.")
    return "unexplained", "No single contract parameter reproduces the billed amount."


def _valid_accessorial(rt, code, inv):
    vf = rt["accessorials"].get(code, {}).get("valid_for", [])
    if "any" in vf:
        return True
    checks = {
        "no_dock_origin": lambda: not inv["origin"]["dock"],
        "no_dock_dest": lambda: not inv["dest"]["dock"],
        "residential_dest": lambda: inv["dest"]["residential"],
        "failed_first_attempt": lambda: inv["shipment"]["failed_first_attempt"],
        "inside_requested": lambda: inv["shipment"]["inside_requested"],
        "limited_access_site": lambda: (inv["origin"]["limited_access"]
                                        or inv["dest"]["limited_access"]),
    }
    # Only the conditions this accessorial depends on are read, so an invoice with
    # partial shipment context is unverifiable only for the lines that need the gap.
    try:
        return any(checks[v]() for v in vf if v in checks)
    except (KeyError, TypeError) as e:
        raise Unverifiable(f"shipment context needed to validate {code} is missing ({e})")


def expected_accessorial(rt, customer_id, code, units, inv):
    """Correct accessorial charge honoring waivers, allowances, validity."""
    cust = rt["customers"][customer_id]
    if code not in rt["accessorials"] or code.startswith("_"):
        return 0.0, "no_basis"                      # phantom
    if code in cust.get("waived_accessorials", []):
        return 0.0, "waived"
    if not _valid_accessorial(rt, code, inv):
        return 0.0, "unauthorized"
    free = cust.get("free_allowances", {}).get(code, 0)
    return round(rt["accessorials"][code]["rate"] * max(0, units - free), 2), "ok"


def _audit_linehaul(rt, inv, cust, line, ref, charged):
    lane, cls, weight, ship_date = _linehaul_inputs(rt, inv, line)
    exp, trace = expected_linehaul(rt, cust, lane, cls, weight, ship_date)
    if abs(charged - exp) <= TOLERANCE:
        return None
    cause, detail = diagnose_linehaul(rt, lane, cls, weight, charged, trace, line)
    if charged > exp:
        return _finding(ref, "linehaul_overcharge", charged, exp,
                        "Linehaul exceeds contracted rate/discount/fuel for stated "
                        "class & weight. " + detail, cause=cause)
    return _finding(ref, "linehaul_undercharge", charged, exp,
                    "Linehaul below expected (informational). " + detail, cause=cause)


def _audit_accessorial(rt, inv, cust, line, ref, charged, seen_acc):
    code = line.get("code") or "MISC"
    units = line.get("units", 1)
    if not _is_number(units) or units < 0:
        raise Unverifiable(f"unit count {units!r} for {code} is not a non-negative number")

    exp, reason = expected_accessorial(rt, cust, code, units, inv)
    first_ref = seen_acc.setdefault(code, ref)

    # A repeat of a charge that would be VALID on its own is ambiguous — it may be
    # a genuine second event — so it goes to review. A repeat of a charge with no
    # contractual basis at all (waived / unauthorized / phantom) is not ambiguous:
    # it is wrong however many times it appears, and is asserted like the first.
    if first_ref != ref and reason == "ok":
        return _finding(ref, "duplicate_charge", charged, 0.0,
                        f"{code} already billed on {first_ref}; repeat charge — "
                        f"verify it reflects a distinct event.", confidence="low")

    if charged - exp > TOLERANCE:
        etype = {
            "waived": "waived_charge_violation",
            "unauthorized": "unauthorized_accessorial",
            "no_basis": "phantom_accessorial",
            "ok": "accessorial_overcharge",
        }[reason]
        return _finding(ref, etype, charged, exp, _explain(code, reason))
    return None


def audit_invoice(rt, inv):
    """
    The deterministic verdict. Consumes a fully-extracted invoice (the LLM has
    already produced normalized codes/classes) and returns structured findings.
    """
    findings = []
    cust = inv.get("customer_id")
    known_customer = cust in rt["customers"] and not str(cust).startswith("_")
    seen_acc = {}  # code -> first line ref, for duplicate detection
    line_sum, sum_is_complete = 0.0, True

    for i, line in enumerate(inv.get("lines", [])):
        ref = line.get("ref") or f"#{i + 1}"
        amount = line.get("amount")
        try:
            if not _is_number(amount):
                sum_is_complete = False
                raise Unverifiable(f"billed amount {amount!r} is missing or unreadable")
            charged = round(amount, 2)
            line_sum += charged
            if not known_customer:
                raise Unverifiable(f"customer {cust!r} has no contract on file")
            if line.get("type") == "linehaul":
                f = _audit_linehaul(rt, inv, cust, line, ref, charged)
            elif line.get("type") == "accessorial":
                f = _audit_accessorial(rt, inv, cust, line, ref, charged, seen_acc)
            else:
                raise Unverifiable(f"line type {line.get('type')!r} is not recognized")
        except Unverifiable as why:
            f = _unverifiable(ref, amount, str(why))
        if f:
            findings.append(f)

    # Reconcile the printed invoice total against the lines we actually audited.
    # A gap means a charge exists that no line accounts for — most often a line
    # the extraction front-end dropped or misread. Always a review item: the
    # engine knows the total is off, not which line is responsible.
    total = inv.get("invoice_total")
    if _is_number(total) and sum_is_complete:
        gap = round(total - line_sum, 2)
        if abs(gap) >= 0.01:
            findings.append({
                "line_ref": INVOICE_REF, "type": "total_mismatch",
                "charged": round(total, 2), "expected": round(line_sum, 2),
                "dollar_impact": gap,
                "explanation": (f"Invoice total ${total:.2f} differs from the sum of its "
                                f"audited lines ${line_sum:.2f} by ${abs(gap):.2f}; a line "
                                f"may be missing or misread."),
                "confidence": "low"})

    total_over = round(sum(f["dollar_impact"] for f in findings
                           if f["confidence"] == "high" and f["dollar_impact"] > 0), 2)
    return {"invoice_id": inv.get("invoice_id"), "findings": findings,
            "total_overbilled": total_over}


def _finding(ref, etype, charged, expected, explanation, confidence="high", cause=None):
    f = {"line_ref": ref, "type": etype, "charged": charged,
         "expected": round(expected, 2),
         "dollar_impact": round(charged - expected, 2),
         "explanation": explanation, "confidence": confidence}
    if cause:
        f["cause"] = cause
    return f


def _unverifiable(ref, amount, why):
    """A line the engine declines to judge. No expected value and no claimed
    dollars — asserting either would be a guess."""
    return {"line_ref": ref, "type": "unverifiable_line",
            "charged": round(amount, 2) if _is_number(amount) else None,
            "expected": None, "dollar_impact": 0.0,
            "explanation": f"Cannot audit this line: {why}.",
            "confidence": "low"}


def _explain(code, reason):
    return {
        "waived": f"{code} is waived for this customer per contract.",
        "unauthorized": f"{code} billed without a valid shipment basis.",
        "no_basis": f"{code} does not map to any contracted accessorial.",
        "ok": f"{code} billed above its contracted rate.",
    }[reason]
