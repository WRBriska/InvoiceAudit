"""
pricing.py — deterministic audit engine.

This module contains ALL arithmetic and ALL contract-rule logic. No LLM ever
touches a number. Given a structured invoice + the rate table, it returns the
correct expected charges and a list of rule violations with exact dollar impact.

The hybrid principle in one place: the language model's job ends once a line is
turned into {code, units, stated_class, stated_weight, ...}. From there, money
is pure Python.

Three rules about what the engine refuses to do:
  * It never guesses. A line it cannot price (unknown lane, a class the extractor
    failed to read, a ship date outside the fuel schedule, a shipment flag that is
    missing rather than false) becomes a low-confidence `unverifiable_line` finding
    for human review — not a crash, and not a silent pass.
  * It never names a cause without evidence. A linehaul variance is attributed to
    a contract term only when re-rating under that wrong term lands on the billed
    amount to the cent, or when the carrier printed the non-contract figure itself.
  * It never lets one bad record cost the rest. Whatever shape an invoice arrives
    in, audit_invoice returns findings; it does not raise.
"""

import json
import math
import re
from collections import namedtuple
from datetime import date
from itertools import product
from typing import Any

from .paths import RATE_TABLE

TOLERANCE = 0.50        # dollars; up to this, treat charged == expected (penny noise)
CAUSE_TOLERANCE = 0.02  # dollars; how exactly a hypothesis must reproduce the charge
MAX_SWAPS = 2           # most contract terms one diagnosis may say were misapplied
INVOICE_REF = "INVOICE"  # line_ref used for invoice-level (not line-level) findings

# Linehaul causes in the order the pricing formula applies the terms. A compound
# diagnosis joins them with "+", always in this order.
CAUSE_ORDER = ("weight_break_error", "rate_overcharge", "discount_error", "fuel_surcharge_error")
BASES = ("flat", "per_unit")


class Unverifiable(Exception):
    """A line can't be priced from the data at hand. Carries the human-readable why."""


class RateTableError(ValueError):
    """The contract table can't be audited against. Raised at load, listing every problem."""


def _is_number(v):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    try:
        return math.isfinite(v)          # NaN and Infinity are not amounts
    except OverflowError:                # nor is an integer too large to be one
        return False


def _pct(fraction):
    """0.55 -> '55%', 0.292 -> '29.2%'."""
    return f"{round(fraction * 100, 2):g}%"


def _diff(a, b):
    """a - b for two dollar figures, as a figure to the cent.

    Each is an amount in whole cents, but binary floating point holds almost none
    of them exactly: 64.01 - 63.51 comes out as 0.5000000000000071. Compared raw,
    a variance of exactly the tolerance would be flagged on one shipment and passed
    on the next by representation noise alone. Every comparison of two amounts goes
    through here, so "within 50 cents" means the same thing on every line."""
    return round(a - b, 2)


# --------------------------------------------------------------------------- #
# Shipment context: three-valued, because "unknown" is not "false"
# --------------------------------------------------------------------------- #

def _flag(inv, side, name):
    """A shipment-context flag as True / False, or None when it is absent or is
    not a real boolean. None means UNKNOWN and is never quietly read as False:
    `"residential": null` must not become a confident "not residential"."""
    section = inv.get(side)
    value = section.get(name) if isinstance(section, dict) else None
    return value if isinstance(value, bool) else None


def _not(v):
    return None if v is None else not v


def _either(a, b):
    if a is True or b is True:
        return True
    return None if a is None or b is None else False


# validity rule -> (three-valued test, the context flag(s) it reads)
CONDITIONS = {
    "no_dock_origin": (lambda inv: _not(_flag(inv, "origin", "dock")), "origin.dock"),
    "no_dock_dest": (lambda inv: _not(_flag(inv, "dest", "dock")), "dest.dock"),
    "residential_dest": (lambda inv: _flag(inv, "dest", "residential"), "dest.residential"),
    "failed_first_attempt": (lambda inv: _flag(inv, "shipment", "failed_first_attempt"),
                             "shipment.failed_first_attempt"),
    "inside_requested": (lambda inv: _flag(inv, "shipment", "inside_requested"),
                         "shipment.inside_requested"),
    "limited_access_site": (lambda inv: _either(_flag(inv, "origin", "limited_access"),
                                                _flag(inv, "dest", "limited_access")),
                            "origin.limited_access / dest.limited_access"),
}


# --------------------------------------------------------------------------- #
# The rate table
# --------------------------------------------------------------------------- #

def _entries(section):
    """The real entries of a rate-table section; keys starting with '_' are notes."""
    if not isinstance(section, dict):
        return {}
    return {k: v for k, v in section.items() if not str(k).startswith("_")}


def validate_rates(rt):
    """Every reason this table can't be audited against, as a list of sentences.

    The engine reads the table on trust thousands of times a batch, so a hole in
    it — a lane missing one weight break, a waiver for a misspelled code, a
    validity rule the engine doesn't know — is found here, once, instead of
    surfacing as a crash or as a wrong verdict halfway through a run.
    """
    if not isinstance(rt, dict):
        return ["the rate table is not a JSON object"]
    problems = []
    tariff: dict[str, Any] = {}
    if isinstance(rt.get("tariff"), dict):
        tariff = rt["tariff"]

    breaks = _entries(tariff.get("weight_breaks"))
    if not breaks:
        problems.append("tariff.weight_breaks is missing or empty")
    spans = []
    lo: Any
    hi: Any
    for code, b in breaks.items():
        lo, hi = (b.get("min_lb"), b.get("max_lb")) if isinstance(b, dict) else (None, None)
        if _is_number(lo) and _is_number(hi) and 0 <= lo <= hi:
            spans.append((lo, hi, code))
        else:
            problems.append(f"weight break {code}: min_lb and max_lb must be numbers "
                            f"with 0 <= min_lb <= max_lb")
    spans.sort()
    for (_, hi, a), (lo, _, b) in zip(spans, spans[1:]):
        if lo != hi + 1:
            problems.append(f"weight breaks {a} and {b} are not contiguous "
                            f"({a} ends at {hi} lb, {b} starts at {lo} lb)")

    minimum: Any = tariff.get("minimum_charge")
    if not (_is_number(minimum) and minimum >= 0):
        problems.append("tariff.minimum_charge must be a non-negative number")

    lanes = _entries(tariff.get("lanes"))
    if not lanes:
        problems.append("tariff.lanes is missing or empty")
    for lane, classes in lanes.items():
        if not _entries(classes):
            problems.append(f"lane {lane} has no freight classes")
        for cls, rates in _entries(classes).items():
            rates = rates if isinstance(rates, dict) else {}
            for code in breaks:
                if not (_is_number(rates.get(code)) and rates[code] > 0):
                    problems.append(f"lane {lane} {cls}: no positive rate for weight break {code}")
            for code in _entries(rates):
                if code not in breaks:
                    problems.append(f"lane {lane} {cls}: rate for unknown weight break {code}")

    schedule = _entries(rt.get("fuel_surcharge_schedule"))
    if not schedule:
        problems.append("fuel_surcharge_schedule is missing or empty")
    for week, pct in schedule.items():
        if not re.fullmatch(r"\d{4}-W\d{2}", str(week)):
            problems.append(f"fuel week {week!r} is not in the form 2026-W18")
        if not (_is_number(pct) and 0 <= pct <= 1):
            problems.append(f"fuel surcharge for {week} must be a fraction between 0 and 1")

    if not isinstance(rt.get("accessorials"), dict):
        problems.append("accessorials is missing")
    catalog = _entries(rt.get("accessorials"))
    for code, acc in catalog.items():
        acc = acc if isinstance(acc, dict) else {}
        if not (_is_number(acc.get("rate")) and acc["rate"] >= 0):
            problems.append(f"accessorial {code}: rate must be a non-negative number")
        if acc.get("basis") not in BASES:
            problems.append(f"accessorial {code}: basis must be one of {', '.join(BASES)}")
        rules = acc.get("valid_for")
        if not (isinstance(rules, list) and rules):
            problems.append(f"accessorial {code}: valid_for must list at least one rule")
            continue
        for rule in rules:
            if not isinstance(rule, str) or (rule != "any" and rule not in CONDITIONS):
                problems.append(f"accessorial {code}: unknown validity rule {rule!r}")

    customers = _entries(rt.get("customers"))
    if not customers:
        problems.append("customers is missing or empty")
    for cid, cust in customers.items():
        cust = cust if isinstance(cust, dict) else {}
        discount: Any = cust.get("linehaul_discount_pct")
        if not (_is_number(discount) and 0 <= discount < 1):
            problems.append(f"customer {cid}: linehaul_discount_pct must be a fraction "
                            f"from 0 up to (not including) 1")
        waived = cust.get("waived_accessorials", [])
        if not isinstance(waived, list):
            problems.append(f"customer {cid}: waived_accessorials must be a list")
        else:
            for code in waived:
                # A waiver for a code that isn't in the catalog is almost always a
                # typo, and a typo here silently switches the waiver OFF.
                if not isinstance(code, str) or code not in catalog:
                    problems.append(f"customer {cid}: waived accessorial {code!r} is not in the catalog")
        free = cust.get("free_allowances", {})
        if not isinstance(free, dict):
            problems.append(f"customer {cid}: free_allowances must be an object")
        else:
            for code, units in free.items():
                if code not in catalog:
                    problems.append(f"customer {cid}: free allowance for {code!r}, "
                                    f"which is not in the catalog")
                if not (_is_number(units) and units >= 0):
                    problems.append(f"customer {cid}: free allowance for {code} "
                                    f"must be a non-negative number")
    return problems


def load_rates(path=RATE_TABLE):
    with open(path, encoding="utf-8") as f:
        try:
            rt = json.load(f)
        except json.JSONDecodeError as e:
            raise RateTableError(f"{path} is not valid JSON ({e.msg}, line {e.lineno})") from None
    problems = validate_rates(rt)
    if problems:
        raise RateTableError(f"{path} is not a usable rate table:\n"
                             + "\n".join(f"  - {p}" for p in problems))
    return rt


# --------------------------------------------------------------------------- #
# Linehaul
# --------------------------------------------------------------------------- #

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
    if not isinstance(lane, str) or lane.startswith("_") or lane not in lanes:
        raise Unverifiable(f"lane {lane!r} is not in the tariff")
    cls = line.get("stated_class")
    if not isinstance(cls, str) or cls.startswith("_") or cls not in lanes[lane]:
        raise Unverifiable(f"freight class {cls!r} is missing or not rated on lane {lane}")
    weight = line.get("stated_weight_lb")
    if not _is_number(weight) or weight <= 0:
        raise Unverifiable(f"stated weight {weight!r} is missing or not a positive number")
    wb = weight_break_for(rt, weight)
    if wb is None:
        raise Unverifiable(f"stated weight {weight} lb falls outside every tariff weight break")
    if not _is_number(lanes[lane][cls].get(wb)):
        raise Unverifiable(f"the tariff has no rate for {cls} at weight break {wb} on lane {lane}")
    try:
        ship_date = date.fromisoformat(inv.get("ship_date"))
    except (TypeError, ValueError):
        raise Unverifiable(
            f"ship date {inv.get('ship_date')!r} is missing or not an ISO date") from None
    week = iso_week_key(ship_date)
    if week not in rt["fuel_surcharge_schedule"]:
        raise Unverifiable(f"no fuel surcharge on file for {week} (ship date {ship_date})")
    return lane, cls, weight, ship_date


# One way a contract term could have been applied: its value, the cause it stands
# for (None for the contract's own value), whether the carrier PRINTED it on the
# line, and how to say it.
_Option = namedtuple("_Option", "value cause printed clause")


def diagnose_linehaul(rt, lane, cls, weight_lb, charged, trace, line=None):
    """Explain a linehaul variance: which wrong contract term(s) reproduce the bill?

    Returns (cause, detail). The shipment is re-rated under every combination of
    up to MAX_SWAPS misapplied terms — another weight break, no discount or the
    discount the carrier printed, another week's fuel rate or the rate the carrier
    printed — and a combination counts only if it lands on the charged amount
    within CAUSE_TOLERANCE. Among those that do, the one resting on the fewest
    *inferred* terms wins (a percentage printed on the invoice is the carrier's own
    statement, not a guess), then the one changing the fewest terms. If two
    different stories tie, neither is named.

    Why two and not more: every extra hypothesis is another chance for an ordinary
    overcharge to land on a re-rated figure by coincidence. Measured on this tariff
    over 200,000 arbitrary overcharges with nothing printed on the line, a one-term
    search names a cause that is not there for 0.02-0.08% of them (depending on how
    the markups and weights are spread), a two-term search for 0.08-0.38%, and a
    three-term search for 0.10-0.40%. The cap is a judgment inside that trade, not
    something the measurement dictates: two terms names the compound errors while
    keeping wrong labels under 0.4%; a third would name the rarer all-three-wrong
    line at up to twice the rate (0.13% to 0.27% on a wide spread).

    When nothing reproduces the charge, what the carrier printed is still taken at
    face value, and whatever the printed terms leave over is the base rate's: the
    explanation says what base rate the bill implies. That is the only sense in
    which `rate_overcharge` is ever asserted — as the stated remainder, with its
    number, never as "everything else checked out".
    """
    line = line if isinstance(line, dict) else {}
    wb, cwt = trace["weight_break"], trace["cwt_rate"]
    disc, fuel, week = trace["discount_pct"], trace["fuel_pct"], trace["fuel_week"]

    def price(cwt_=cwt, disc_=disc, fuel_=fuel):
        return _price_linehaul(rt, weight_lb, cwt_, disc_, fuel_)

    def printed(field, contract):
        """A percentage the carrier printed on the line, if it is a usable
        fraction and differs from the contract's."""
        v = line.get(field)
        return v if _is_number(v) and 0 <= v < 1 and abs(v - contract) > 1e-9 else None

    said_disc = printed("applied_discount_pct", disc)
    said_fuel = printed("applied_fuel_pct", fuel)

    breaks = [_Option(cwt, None, False, "")]
    for other, other_cwt in rt["tariff"]["lanes"][lane][cls].items():
        if other != wb and not other.startswith("_") and _is_number(other_cwt):
            breaks.append(_Option(
                other_cwt, "weight_break_error", False,
                f"break {other} at ${other_cwt:.2f}/cwt (stated weight {weight_lb} lb "
                f"belongs in {wb} at ${cwt:.2f}/cwt)"))

    disc_note = f"(contract: {_pct(disc)})"
    discounts = [_Option(disc, None, False, "")]
    if said_disc is not None:
        discounts.append(_Option(said_disc, "discount_error", True,
                                 f"a {_pct(said_disc)} discount {disc_note}"))
    if disc > 0 and said_disc != 0:
        discounts.append(_Option(0.0, "discount_error", False, f"a 0% discount {disc_note}"))

    fuel_note = f"(schedule for {week}: {_pct(fuel)})"
    other_weeks: dict[Any, str] = {}                    # rate -> first other week carrying it
    for other_week, pct in rt["fuel_surcharge_schedule"].items():
        if not other_week.startswith("_") and _is_number(pct) and pct != fuel:
            other_weeks.setdefault(pct, other_week)
    fuels = [_Option(fuel, None, False, "")]
    if said_fuel is not None:
        whose = f", the {other_weeks[said_fuel]} rate" if said_fuel in other_weeks else ""
        fuels.append(_Option(said_fuel, "fuel_surcharge_error", True,
                             f"fuel at {_pct(said_fuel)}{whose} {fuel_note}"))
    for pct, other_week in other_weeks.items():
        if pct != said_fuel:
            fuels.append(_Option(pct, "fuel_surcharge_error", False,
                                 f"fuel at {_pct(pct)}, the {other_week} rate {fuel_note}"))

    hits = []
    for combo in product(breaks, discounts, fuels):
        swaps = [o for o in combo if o.cause]
        if not swaps or len(swaps) > MAX_SWAPS:
            continue
        if abs(_diff(price(*(o.value for o in combo)), charged)) <= CAUSE_TOLERANCE:
            hits.append((sum(not o.printed for o in swaps), len(swaps), swaps))

    if hits:
        best = min(hit[:2] for hit in hits)
        finalists = [swaps for inferred, changed, swaps in hits if (inferred, changed) == best]
        stories = sorted({"+".join(o.cause for o in swaps) for swaps in finalists})
        if len(stories) > 1:
            return "ambiguous", ("The billed amount reproduces under more than one explanation ("
                                 + "; ".join(stories) + "), so no single cause is named.")
        said = [o.clause + (", as printed on the invoice" if o.printed else "")
                for o in finalists[0]]
        return stories[0], "Charge reproduces when rated with " + " and ".join(said) + "."

    # Nothing reproduces the bill. Take what the carrier printed at face value and
    # see what those terms leave over.
    stated = [options[1] for options, said in ((discounts, said_disc), (fuels, said_fuel))
              if said is not None]
    terms_disc = disc if said_disc is None else said_disc
    terms_fuel = fuel if said_fuel is None else said_fuel
    on_terms = price(disc_=terms_disc, fuel_=terms_fuel)
    left = _diff(charged, on_terms)

    implied_base = charged / ((1 - terms_disc) * (1 + terms_fuel))
    hundredweights = weight_lb / 100.0
    minimum = rt["tariff"]["minimum_charge"]
    if hundredweights * cwt >= minimum:
        implies = (f"implies a base rate of ${implied_base / hundredweights:.2f}/cwt "
                   f"against the tariff's ${cwt:.2f}/cwt")
    else:
        implies = (f"implies a base charge of ${implied_base:.2f} "
                   f"against the ${minimum:.2f} minimum charge")

    causes = [o.cause for o in stated]
    if stated:
        lead = ("The invoice prints " + " and ".join(o.clause for o in stated)
                + f"; on those terms the line rates to ${on_terms:.2f}")
        if abs(left) <= TOLERANCE:
            return _join(causes), lead + f", within ${abs(left):.2f} of the bill."
        if left < 0:
            return _join(causes), lead + f", ${-left:.2f} more than was billed."
        return (_join(causes + ["rate_overcharge"]),
                lead + f", and the remaining ${left:.2f} {implies}.")
    # Say exactly what was searched: a three-term story was never tried.
    lead = (f"Re-rating with up to {MAX_SWAPS} of weight break, discount and fuel week "
            f"changed does not reproduce the billed amount")
    return ("rate_overcharge" if left > 0 else "unexplained"), f"{lead}; it {implies}."


def _join(causes):
    return "+".join(sorted(causes, key=CAUSE_ORDER.index))


# --------------------------------------------------------------------------- #
# Accessorials
# --------------------------------------------------------------------------- #

def _valid_accessorial(rt, code, inv):
    """Does the shipment context authorize this accessorial? True / False, or
    Unverifiable when the answer depends on something the invoice doesn't say.

    One rule that definitely holds is enough to authorize the charge; it is
    unauthorized only when EVERY rule definitely fails. Anything in between —
    a flag that is missing or isn't a real true/false — is not a "no".
    """
    rules = rt["accessorials"][code].get("valid_for") or []
    if "any" in rules:
        return True
    unknown, unsupported = [], []
    for rule in rules:
        if rule not in CONDITIONS:
            unsupported.append(rule)
            continue
        test, reads = CONDITIONS[rule]
        verdict = test(inv)
        if verdict is True:
            return True
        if verdict is None:
            unknown.append(reads)
    if unsupported or not rules:
        raise Unverifiable(f"the contract's validity rule for {code} "
                           f"({', '.join(map(str, unsupported)) or 'none given'}) "
                           f"is not one this engine can check")
    if unknown:
        raise Unverifiable(f"shipment context needed to validate {code} is missing "
                           f"or not true/false ({', '.join(unknown)})")
    return False


def expected_accessorial(rt, customer_id, code, units, inv):
    """Correct accessorial charge honoring waivers, allowances, validity and the
    contract's billing basis. Returns (expected dollars, reason)."""
    cust = rt["customers"][customer_id]
    acc = rt["accessorials"].get(code)
    if acc is None or code.startswith("_"):
        return 0.0, "no_basis"                      # phantom
    if code in cust.get("waived_accessorials", []):
        return 0.0, "waived"
    if not _valid_accessorial(rt, code, inv):
        return 0.0, "unauthorized"
    billable = max(0, units - cust.get("free_allowances", {}).get(code, 0))
    if acc.get("basis") == "per_unit":
        return round(acc["rate"] * billable, 2), "ok"
    if acc.get("basis") == "flat":
        # A flat charge is one fee however many units the line claims.
        return (round(acc["rate"], 2) if billable > 0 else 0.0), "ok"
    raise Unverifiable(f"the contract does not say whether {code} is a flat or a per-unit charge")


def _audit_linehaul(rt, inv, cust, line, ref, charged, seen_linehaul):
    lane, cls, weight, ship_date = _linehaul_inputs(rt, inv, line)

    # One shipment, one linehaul. A second line for a DIFFERENT class or weight is
    # an ordinary multi-class shipment and is rated on its own; a second line for
    # the SAME class and weight is most likely the same freight billed twice — but
    # only a person can rule out a re-bill or a split, so it goes to review.
    first_ref = seen_linehaul.setdefault((cls, weight), ref)
    if first_ref != ref:
        return _finding(ref, "duplicate_charge", charged, 0.0,
                        f"Linehaul for {cls} at {weight} lb already billed on {first_ref}; "
                        f"repeat charge — verify the freight was not billed twice.",
                        confidence="low")

    exp, trace = expected_linehaul(rt, cust, lane, cls, weight, ship_date)
    if abs(_diff(charged, exp)) <= TOLERANCE:
        return None
    cause, detail = diagnose_linehaul(rt, lane, cls, weight, charged, trace, line)
    if charged > exp:
        return _finding(ref, "linehaul_overcharge", charged, exp,
                        "Linehaul exceeds contracted rate/discount/fuel for stated "
                        "class & weight. " + detail, cause=cause)
    return _finding(ref, "linehaul_undercharge", charged, exp,
                    "Linehaul below expected (informational). " + detail, cause=cause)


def _audit_accessorial(rt, inv, cust, line, ref, charged, seen_acc):
    code = line.get("code")
    if code is None or code == "":
        raise Unverifiable("it carries no accessorial code or description to identify the charge")
    if not isinstance(code, str):
        raise Unverifiable(f"accessorial code {code!r} is not text")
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

    if _diff(charged, exp) <= TOLERANCE:
        return None
    if reason != "ok":
        etype = {"waived": "waived_charge_violation",
                 "unauthorized": "unauthorized_accessorial",
                 "no_basis": "phantom_accessorial"}[reason]
        return _finding(ref, etype, charged, exp, _explain(code, reason))

    acc = rt["accessorials"][code]
    free = rt["customers"][cust].get("free_allowances", {}).get(code, 0)
    billable = max(0, units - free)
    if acc["basis"] == "flat" and billable > 1:
        # The same ambiguity as a repeat line, written as a quantity: two units of a
        # flat fee may be two real events (a liftgate at each end) or one fee billed
        # twice. The contract only supports one without evidence of the second.
        return _finding(ref, "excess_units", charged, exp,
                        f"{code} is a flat charge (${acc['rate']:.2f}), billed here for "
                        f"{units:g} units; verify each unit reflects a distinct event.",
                        confidence="low")
    allowance = f" ({units:g} billed, {free:g} free)" if free else ""
    if acc["basis"] == "per_unit":
        why = (f"{code} billed above contract: {billable:g} billable unit(s){allowance} "
               f"at ${acc['rate']:.2f} = ${exp:.2f}.")
    elif billable:
        why = f"{code} billed above its contracted flat charge of ${acc['rate']:.2f}."
    else:
        why = f"{code} billed with no billable units{allowance}; nothing is due for it."
    return _finding(ref, "accessorial_overcharge", charged, exp, why)


# --------------------------------------------------------------------------- #
# The invoice
# --------------------------------------------------------------------------- #

def unique_refs(lines):
    """One distinct ref per line, in order.

    Findings, classification confidence and duplicate detection are all keyed by
    line ref, so two lines sharing one would shadow each other — and a repeat
    charge carrying the same ref as the original would never be seen as a repeat.
    A missing ref becomes the line's position (#3); a repeated one gains a suffix
    (A1, A1#2). Applying this to its own output changes nothing.
    """
    seen, out = set(), []
    for i, line in enumerate(lines):
        raw = line.get("ref") if isinstance(line, dict) else None
        usable = isinstance(raw, (str, int)) and not isinstance(raw, bool) and str(raw).strip()
        base = str(raw).strip() if usable else f"#{i + 1}"
        ref, n = base, 1
        while ref in seen:
            n += 1
            ref = f"{base}#{n}"
        seen.add(ref)
        out.append(ref)
    return out


COMPONENT_TYPES = ("discount", "fuel")   # linehaul terms a carrier may bill on their own line
_PRINTED_PCT = {"discount": "applied_discount_pct", "fuel": "applied_fuel_pct"}


def _signed(line, amount):
    """A line's amount as it counts toward the bill. A discount line always
    reduces it, however the carrier (or the extractor) wrote the sign."""
    return -abs(amount) if line.get("type") == "discount" else amount


def linehaul_components(lines, refs):
    """Carriers usually print the linehaul as several rows: the gross charge, the
    discount as a negative line, and the fuel surcharge as a line of its own. The
    contract prices them as ONE thing (rate -> minimum -> discount -> fuel), so
    they are audited as one: the component amounts are summed into the linehaul
    line, and a percentage printed on a component is carried over as the carrier's
    own statement of the term it applied. Summing printed amounts is the only
    arithmetic done here.

    Returns (composites, absorbed, held), each keyed by line index:
      composites  linehaul index -> (the line to audit instead, the component refs)
      absorbed    component lines covered by a composite; they get no verdict of their own
      held        lines that cannot be judged, with the reason

    A component can only be folded into exactly one readable linehaul line. With
    none, or with several (a multi-class shipment), nothing says which freight a
    fuel or discount line belongs to, and a gross linehaul audited on its own
    would read as an overcharge. Those lines all go to review instead.
    """
    def typed(*kinds):
        return [i for i, line in enumerate(lines)
                if isinstance(line, dict) and line.get("type") in kinds]

    parts = typed(*COMPONENT_TYPES)
    if not parts:
        return {}, set(), {}
    hauls = typed("linehaul")
    group = sorted(hauls + parts)
    names = ", ".join(str(refs[i]) for i in group)
    if len(hauls) != 1:
        found = "no linehaul line" if not hauls else f"{len(hauls)} linehaul lines"
        why = (f"discount/fuel is billed on its own line ({names}) and the invoice has "
               f"{found} to apply it to")
        return {}, set(), {i: why for i in group}
    unread = [str(refs[i]) for i in group
              if lines[i].get("unread_reason") or not _is_number(lines[i].get("amount"))]
    if unread:
        why = (f"the linehaul is billed across lines {names}, and {', '.join(unread)} "
               f"could not be read")
        return {}, set(), {i: why for i in group}

    haul = dict(lines[hauls[0]])
    haul["amount"] = round(sum(round(_signed(lines[i], lines[i]["amount"]), 2) for i in group), 2)
    for kind, field in _PRINTED_PCT.items():
        own = [lines[i] for i in parts if lines[i]["type"] == kind]
        if len(own) == 1 and field in own[0] and field not in haul:
            haul[field] = own[0][field]
    return {hauls[0]: (haul, [refs[i] for i in parts])}, set(parts), {}


def audit_invoice(rt, inv):
    """
    The deterministic verdict. Consumes a fully-extracted invoice (the LLM has
    already produced normalized codes/classes) and returns structured findings.
    Total over its input: a malformed invoice yields review findings, never an
    exception.
    """
    if not isinstance(inv, dict):
        return {"invoice_id": None, "total_overbilled": 0.0,
                "findings": [_unverifiable_invoice("the record is not a structured invoice")]}

    findings = []
    lines = inv.get("lines")
    if not isinstance(lines, list) or not lines:
        # An invoice with nothing on it "reconciles" only vacuously.
        findings.append(_unverifiable_invoice("it carries no line items"))
        lines = []
    cust = inv.get("customer_id")
    known_customer = (isinstance(cust, str) and not cust.startswith("_")
                      and cust in rt["customers"])
    seen_acc: dict[str, str] = {}       # accessorial code -> first line ref, for duplicate detection
    seen_linehaul: dict[tuple, str] = {}  # (class, weight) -> first line ref, likewise
    line_sum, sum_is_complete = 0.0, bool(lines)
    refs = unique_refs(lines)
    composites, absorbed, held = linehaul_components(lines, refs)

    for i, (line, ref) in enumerate(zip(lines, refs)):
        amount: Any = line.get("amount") if isinstance(line, dict) else None
        priced = _is_number(amount)
        if priced:
            amount = _signed(line, amount)
            line_sum += round(amount, 2)
        else:
            sum_is_complete = False
        parts = []
        if i in composites:
            # the linehaul as the contract prices it: gross, discount and fuel together
            line, parts = composites[i]
            amount = line["amount"]
        try:
            if not isinstance(line, dict):
                raise Unverifiable("it is not a structured line item")
            if line.get("unread_reason"):
                # An upstream stage (extraction, classification) is telling us it
                # could not read this line. Say that, rather than judge a guess.
                raise Unverifiable(str(line["unread_reason"]))
            if not priced:
                raise Unverifiable(f"billed amount {amount!r} is missing or unreadable")
            if i in held:
                raise Unverifiable(held[i])
            if i in absorbed:
                continue                # judged as part of its linehaul line
            charged = round(amount, 2)
            if not known_customer:
                raise Unverifiable(f"customer {cust!r} has no contract on file")
            if line.get("type") == "linehaul":
                f = _audit_linehaul(rt, inv, cust, line, ref, charged, seen_linehaul)
            elif line.get("type") == "accessorial":
                f = _audit_accessorial(rt, inv, cust, line, ref, charged, seen_acc)
            else:
                raise Unverifiable(f"line type {line.get('type')!r} is not recognized")
        except Unverifiable as why:
            f = _unverifiable(ref, amount if priced else None, str(why))
        if f:
            if parts:
                f["components"] = [ref, *parts]
                f["explanation"] += (f" (Billed across lines {', '.join(f['components'])}; "
                                     f"audited as their sum, ${amount:.2f}.)")
            findings.append(f)

    # Reconcile the printed invoice total against the lines we actually audited.
    # A gap means a charge exists that no line accounts for — most often a line
    # the extraction front-end dropped or misread. Always a review item: the
    # engine knows the total is off, not which line is responsible.
    total = inv.get("invoice_total")
    if total is not None and not _is_number(total):
        # A total we can't read is a check we couldn't run — say so, don't skip it.
        findings.append({
            "line_ref": INVOICE_REF, "type": "unverifiable_total",
            "charged": None, "expected": None, "dollar_impact": 0.0,
            "explanation": f"Cannot reconcile the invoice total: {total!r} is not a number.",
            "confidence": "low"})
    elif total is not None and sum_is_complete:
        gap = _diff(total, line_sum)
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
         "dollar_impact": _diff(charged, expected),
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


def _unverifiable_invoice(why):
    """The same refusal, for an invoice with no line to hang it on."""
    return {"line_ref": INVOICE_REF, "type": "unverifiable_invoice",
            "charged": None, "expected": None, "dollar_impact": 0.0,
            "explanation": f"Cannot audit this invoice: {why}.",
            "confidence": "low"}


def _explain(code, reason):
    return {
        "waived": f"{code} is waived for this customer per contract.",
        "unauthorized": f"{code} billed without a valid shipment basis.",
        "no_basis": f"{code} does not map to any contracted accessorial.",
    }[reason]
