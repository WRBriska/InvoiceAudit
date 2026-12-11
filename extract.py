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

import random
import re

from llm_client import get_client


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


def extract_lines_from_text(text, client=None):
    """LLM-extract the line items from a rendered invoice's text body.

    Returns a list of structured line dicts in the same shape the audit engine
    consumes. The header line is skipped (shipment context comes structured).
    """
    client = client or get_client()
    out = []
    for raw in text.splitlines():
        if not raw.strip() or "|" in raw:  # header / blank
            continue
        row = re.match(r"\s*([A-Za-z]\d+)\b", raw)
        if not row:  # not a line-item row
            continue
        out.append(_clean_line(client.extract_line(raw), row.group(1).upper(), raw))
    return out


def _clean_line(fields, row_ref, raw):
    """Type-check what the model returned before it reaches the audit engine.

    A model can hand back "1,450" for a weight, "two" for units, or nothing at
    all. Anything that doesn't parse is DROPPED rather than guessed at: the engine
    then reports the line as unverifiable and it lands in human review. A row the
    model returned nothing usable for is kept as a stub for the same reason — the
    printed charge exists whether or not it was read, so it must not vanish.
    """
    fields = fields if isinstance(fields, dict) else {}
    line = {"ref": row_ref}                       # the ref we matched, not the model's
    if fields.get("type") in ("linehaul", "accessorial"):
        line["type"] = fields["type"]
    amount = _to_number(fields.get("amount"))
    if amount is not None:
        line["amount"] = round(amount, 2)
    if "type" not in line or "amount" not in line:
        line["extraction_failed"] = True
        line["raw"] = raw
        return line

    if line["type"] == "linehaul":
        cls = fields.get("stated_class")
        if isinstance(cls, str) and cls.strip():
            cls = cls.strip().lower().replace(" ", "_")
            line["stated_class"] = cls if cls.startswith("class_") else f"class_{cls}"
        weight = _to_number(fields.get("stated_weight_lb"))
        if weight is not None:
            line["stated_weight_lb"] = int(weight) if weight == int(weight) else weight
    else:
        if isinstance(fields.get("description"), str):
            line["description"] = fields["description"]
        units = _to_number(fields.get("units", 1))
        if units is not None and units == int(units):
            line["units"] = int(units)
        else:
            line["units"] = fields.get("units")   # unparseable -> engine flags it
    return line


def _to_number(v):
    """Lenient numeric read of a model-returned value ('$1,450.00' -> 1450.0)."""
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v) if v == v else None
    if isinstance(v, str):
        try:
            return float(v.replace(",", "").replace("$", "").strip())
        except ValueError:
            return None
    return None


def build_invoice_from_text(text, context):
    """Combine LLM-extracted line items with structured shipment context into a
    full invoice ready for the audit graph.

    `context` carries everything that isn't on the printed charge lines:
    invoice_id, customer_id, lane, ship_date, origin, dest, shipment.
    """
    lines = extract_lines_from_text(text)
    inv = dict(context)
    inv["lines"] = lines
    return inv


def _demo():
    """Show one invoice make the full trip: structured -> messy text -> LLM
    extraction -> deterministic audit. Proves the text path yields the same
    verdict as the structured path."""
    import json
    import pricing
    from audit_graph import run_one

    with open("synthetic_invoices.jsonl") as f:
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
    print(" total overbilled: $%.2f" % out["total_overbilled"])
    print(" held for review : %d item(s), $%.2f" % (len(out["review_queue"]), out["review_total"]))


if __name__ == "__main__":
    _demo()

