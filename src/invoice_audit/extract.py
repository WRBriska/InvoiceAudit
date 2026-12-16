"""
extract.py — the messy-text / text-PDF extraction front-end.

This is the seam the README roadmap called the "real test of LLM recall." The
deterministic engine already catches every planted error given clean structured
input; the open question in any real deployment is whether the LLM can turn a
messy printed invoice line into those clean fields. This module is where that
happens, and `evaluate_extraction.py` measures exactly how well.

The boundary, kept honest:
  - LINE CHARGES arrive as messy text (what a carrier PDF actually looks like) and
    are recovered by the LLM via client.extract_line().
  - SHIPMENT CONTEXT (dock flags, residential, lane, ship_date, customer) is
    assumed to arrive structured, the way it does from an EDI 210 / manifest. We
    don't pretend to OCR it out of prose. Conflating the two would overstate the
    front-end's reach.

As everywhere in this repo: the model reads, Python computes. extract_line()
copies the stated dollar amount verbatim — it never recomputes a charge.
"""

import math
import random
import re

from .llm_client import LINE_TYPES, get_client

_REF = re.compile(r"\s*([A-Za-z]\d+)\b")

# OCR swaps digits for the letters they resemble. A money figure is recognized,
# and read, through those swaps, so a damaged amount is still seen as a charge.
_LOOKALIKES = str.maketrans("OoIl|SB", "0011158")
_D = r"[0-9OoIl|SB]"
# A row that ends in an unmistakable money figure — "$12", "$1,234.56", "12.00",
# and the ways a credit is printed: "-$12.00", "($12.00)", "12.00-", "12.00 CR".
# Deliberately strict (a "$" or two decimals) so a header ending in a date isn't one.
_MONEY_END = re.compile(
    rf"(?:\$\s*-?\s*({_D}(?:{_D}|,)*(?:\.{_D}{{1,2}})?)|((?:{_D}|,)*{_D}\.{_D}{{2}}))"
    rf"\s*(?:\)|-|CR)?\s*$")
_MONEY_ANYWHERE = re.compile(rf"\$\s*-?\s*{_D}(?:{_D}|,)*(?:\.{_D}{{1,2}})?|(?:{_D}|,)*{_D}\.{_D}{{2}}")
# Rows that restate money without being a charge.
_TOTAL_ROW = re.compile(r"\W*(?:sub\s*-?\s*total|grand\s+total|invoice\s+total|total|"
                        r"amount\s+due|balance\s+due|net\s+due)\b|\W*total\s*due", re.I)
_AS_LETTERS = str.maketrans("015", "OlS")     # "T0TAL DUE" is still a total row


def render_invoice_to_text(inv, seed=None):
    """Render a structured invoice's line items as the kind of messy text a
    carrier PDF would carry. Used to (a) demo the front-end and (b) generate
    inputs whose correct extraction is known, so recall is measurable.

    Mild, seeded variation in formatting keeps this from being a fixed-format
    parse — the point is that a *language* model handles the variation.
    """
    rng = random.Random(seed if seed is not None else inv["invoice_id"])
    lines = []
    for ln in inv["lines"]:
        ref = ln["ref"]
        amt = f"${ln['amount']:.2f}"
        leader = "." * rng.randint(3, 18)
        if ln["type"] == "linehaul":
            cls = ln["stated_class"].replace("class_", "")
            wt = ln["stated_weight_lb"]
            cls_tok = rng.choice([f"class {cls}", f"cls {cls}", f"cl{cls}"])
            wt_tok = rng.choice([f"{wt} lb", f"{wt}lbs", f"{wt}#", f"{wt:,} lb"])
            label = rng.choice(["LINEHAUL", "Line Haul", "Linehaul Chg"])
            lines.append(f"{ref}  {label}  {cls_tok}  {wt_tok} {leader} {amt}")
        else:
            desc = ln.get("description") or ln.get("code", "MISC")
            units = ln.get("units", 1)
            qty_tok = rng.choice([f"x{units}", f"qty {units}", f"units {units}"]) if units != 1 \
                else rng.choice(["", "x1"])
            lines.append(f"{ref}  {desc}  {qty_tok} {leader} {amt}".replace("  .", " ."))
    header = (f"{inv['invoice_id']} | {inv['customer_id']} | {inv['lane']} | "
              f"ship {inv['ship_date']}")
    return header + "\n" + "\n".join(lines)


def _figure(token):
    """A printed money token as a number, read through OCR look-alikes. A bare
    figure with no real digit in it ("SO.OO") is a word, not money."""
    bare = token.replace("$", "").replace("-", "").replace(",", "").strip()
    if "$" not in token and not re.search(r"[0-9]", bare):
        return None
    try:
        return round(float(bare.translate(_LOOKALIKES)), 2)
    except ValueError:
        return None


def _money_end(raw):
    """The money figure a row ends in, or None."""
    m = _MONEY_END.search(raw)
    return _figure(m.group(1) or m.group(2)) if m else None


def _printed_amounts(raw):
    """Every money figure printed on a row."""
    found = {_figure(token) for token in _MONEY_ANYWHERE.findall(raw)}
    return found - {None}


def _is_total_row(raw):
    return bool(_TOTAL_ROW.match(raw) or _TOTAL_ROW.match(raw.translate(_AS_LETTERS)))


def extract_lines_from_text(text, client=None, catalog=None):
    """LLM-extract the line items from an invoice's text body, in ONE call.

    Returns a list of structured line dicts in the shape the audit engine
    consumes, each carrying the printed `row` it came from. `catalog` (the valid
    accessorial codes) lets a client classify each charge in the same call.

    The model reads; this function decides what counts as read:

      - Nothing that looks like a charge is dropped. Every row that carries a line
        reference or ends in a dollar amount (and is not a total) comes back,
        whether the model returned it or not. One it did not return, or returned
        without a usable type and amount, is kept as an unread stub: it reaches
        human review with its printed amount, and is never judged.
      - An amount is only ever a COPY. The figure the model returns must be printed
        on the row it cites; one that is not is discarded and the row is held.
      - The line reference is the one printed on the row, not the model's.
    """
    client = client or get_client()
    rows = [(n, raw) for n, raw in enumerate(text.splitlines(), 1) if raw.strip()]
    charges = {}
    for n, raw in rows:
        has_ref, money = _REF.match(raw), _money_end(raw)
        if _is_total_row(raw):
            continue                        # restates money; not a charge
        if money is not None or (has_ref and "|" not in raw):
            charges[n] = raw
        # anything else is a header or a note
    if not rows:
        return []

    by_row = dict(rows)
    read: dict[int, dict] = {}
    for fields in client.read_invoice(rows, catalog) or []:
        cited = fields.get("row") if isinstance(fields, dict) else None
        if isinstance(cited, bool) or cited not in by_row or cited in read \
                or _is_total_row(by_row[cited]):
            continue
        # A row we did not take for a charge counts only if the model's amount is
        # really printed on it (a figure in the middle of the row, say).
        if cited in charges or _copied(_to_number(fields.get("amount")), by_row[cited]):
            read[cited] = fields
    return [_clean_line(read.get(n), n, by_row[n]) for n in sorted(set(charges) | set(read))]


def _copied(amount, raw):
    """Is this amount printed on the row? The sign is the row's business (a
    credit prints as -$12.00, ($12.00) or 12.00 CR), so only the figure counts."""
    return amount is not None and round(abs(amount), 2) in _printed_amounts(raw)


def _stub(line, raw, why):
    """A printed row that was not read. Its amount is copied from the row itself
    where it ends in one, so the invoice total still reconciles."""
    line.pop("type", None)
    money = _money_end(raw)
    if money is not None:
        line["amount"] = money
    else:
        line.pop("amount", None)
    line["extraction_failed"] = True
    line["raw"] = raw
    # the engine quotes this verbatim, so the reviewer sees the row itself
    line["unread_reason"] = f"{why}: {raw.strip()!r}"
    return line


def _clean_line(fields, n, raw):
    """Type-check what the model returned before it reaches the audit engine.

    A model can hand back "1,450" for a weight, "two" for units, or nothing at
    all. Anything that doesn't parse is DROPPED rather than guessed at: the engine
    then reports the line as unverifiable and it lands in human review. A row the
    model returned nothing usable for is kept as a stub for the same reason — the
    printed charge exists whether or not it was read, so it must not vanish.
    """
    fields = fields if isinstance(fields, dict) else {}
    printed_ref = _REF.match(raw)
    # the ref printed on the row, not the model's; a row without one is named by position
    line = {"ref": printed_ref.group(1).upper() if printed_ref else f"ROW{n}", "row": n}
    if fields.get("type") in LINE_TYPES:
        line["type"] = fields["type"]
    amount = _to_number(fields.get("amount"))
    if "type" not in line or amount is None:
        what = ("this printed row has no line reference and was not extracted"
                if not printed_ref and not fields else
                "the extractor returned no usable charge type or amount for this row")
        return _stub(line, raw, what)
    if not _copied(amount, raw):
        return _stub(line, raw, f"the extractor returned an amount ({amount:.2f}) that is "
                                f"not printed on this row")
    # a discount line reduces the bill however its sign was printed or returned
    line["amount"] = -abs(round(amount, 2)) if line["type"] == "discount" else round(amount, 2)

    for kind, field in (("discount", "applied_discount_pct"), ("fuel", "applied_fuel_pct")):
        # a percentage printed on the row is the carrier's own statement of the term
        pct = _to_number(fields.get(f"{kind}_pct"))
        if line["type"] in (kind, "linehaul") and pct is not None and 0 <= pct < 100:
            line[field] = round(pct / 100, 6)

    if line["type"] == "linehaul":
        cls = fields.get("stated_class")
        if _to_number(cls) is not None and not isinstance(cls, str):
            cls = f"{cls:g}"                      # a bare 85 or 77.5 is still a class
        if isinstance(cls, str) and cls.strip():
            cls = cls.strip().lower().replace(" ", "_")
            line["stated_class"] = cls if cls.startswith("class_") else f"class_{cls}"
        weight = _to_number(fields.get("stated_weight_lb"))
        if weight is not None:
            line["stated_weight_lb"] = int(weight) if weight == int(weight) else weight
    elif line["type"] == "accessorial":
        if isinstance(fields.get("description"), str):
            line["description"] = fields["description"]
        units = fields.get("units")
        units = _to_number(1 if units is None else units)
        if units is not None and units == int(units):
            line["units"] = int(units)
        else:
            line["units"] = fields.get("units")   # unparseable -> engine flags it
        if isinstance(fields.get("code"), str) and fields["code"]:
            # The client classified the charge while reading it. Its confidence
            # travels with the code; the pipeline decides whether to trust it.
            line["code"] = fields["code"]
            line["code_confidence"] = fields.get("confidence")
    return line


def _to_number(v):
    """Lenient numeric read of a model-returned value ('$1,450.00' -> 1450.0).

    Only a real, finite quantity counts. "nan" and "inf" parse as floats in
    Python, and a JSON reply may carry NaN or Infinity outright; neither is a
    weight or a unit count, and both would otherwise blow up downstream."""
    if isinstance(v, bool) or not isinstance(v, (int, float, str)):
        return None
    try:
        n = float(v.replace(",", "").replace("$", "").strip()) if isinstance(v, str) else float(v)
    except (ValueError, OverflowError):
        return None
    return n if math.isfinite(n) else None


def build_invoice_from_text(text, context, catalog=None):
    """Combine LLM-extracted line items with structured shipment context into a
    full invoice ready for the audit graph.

    `context` carries everything that isn't on the printed charge lines:
    invoice_id, customer_id, lane, ship_date, origin, dest, shipment.
    """
    lines = extract_lines_from_text(text, catalog=catalog)
    inv = dict(context)
    inv["lines"] = lines
    return inv


def _demo():
    """Show one invoice make the full trip: structured -> messy text -> LLM
    extraction -> deterministic audit. Proves the text path yields the same
    verdict as the structured path."""
    import json

    from . import pricing
    from .audit_graph import run_one

    with open("synthetic_invoices.jsonl", encoding="utf-8") as f:
        inv = json.loads(f.readline())
    rt = pricing.load_rates()
    text = render_invoice_to_text(inv)
    # invoice_total rides along with the structured context: the engine reconciles
    # it against the extracted lines, so a line the extractor drops is caught.
    context = {k: inv[k] for k in
               ("invoice_id", "customer_id", "ship_date", "lane", "origin", "dest",
                "shipment", "invoice_total")}

    print("--- rendered messy invoice text (the LLM's input) ---")
    print(text)
    print("\n--- LLM-extracted structured lines ---")
    for ln in extract_lines_from_text(text):
        print(" ", ln)

    text_invoice = dict(context, raw_text=text)
    out = run_one(rt, text_invoice)
    print("\n--- deterministic audit verdict (text path) ---")
    print(" summary:", out["summary"])
    for f in out["findings"]:
        print("  -", f["line_ref"], f.get("cause", f["type"]), "|", f["explanation"])
    print(f" total overbilled: ${out['total_overbilled']:.2f}")
    print(f" held for review : {len(out['review_queue'])} item(s), ${out['review_total']:.2f}")


if __name__ == "__main__":
    _demo()

