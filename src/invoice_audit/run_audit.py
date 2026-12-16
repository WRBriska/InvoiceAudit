"""
run_audit.py — audit every invoice through the LangGraph pipeline.

    python -m invoice_audit.run_audit                                   # the synthetic eval set
    python -m invoice_audit.run_audit --invoices mine.jsonl --out mine_audits.jsonl
    python -m invoice_audit.run_audit --csv findings.csv                # + a flat claims worksheet
    python -m invoice_audit.run_audit --strict                          # exit 1 if any record failed

Writes one audit record per invoice (JSONL), prints a batch summary, and can also
export every finding as one CSV row, which is the shape a dispute desk actually
works from. The `status` column tells the rows apart: `claim` (confident
overbilling), `review` (held for a human), `info` (a confident undercharge).

One bad record never costs the batch. A line that isn't valid JSON, isn't an
object, or trips an error nobody anticipated becomes an `audit_error` item in the
review queue — visible in the summary and the CSV — and the run carries on.
"""

import argparse
import csv
import json
import sys
from collections import defaultdict

from . import pricing
from .audit_graph import run_one
from .paths import RATE_TABLE

CSV_FIELDS = ["invoice_id", "customer_id", "line_ref", "status", "type", "cause",
              "charged", "expected", "dollar_impact", "explanation"]


def _label(value):
    """An id exactly as it arrived if it is a plain string or integer, else its
    text. Ids are only echoed and grouped on, so they must be printable, hashable
    and safe to write back out as JSON whatever the input held."""
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return str(value)


def _error_record(lineno, inv, why):
    """A record that could not be audited at all. It joins the review queue like
    anything else the system couldn't judge, so it is counted and exported rather
    than living only in a traceback."""
    inv = inv if isinstance(inv, dict) else {}
    invoice_id = _label(inv.get("invoice_id"))
    item = {"line_ref": pricing.INVOICE_REF, "type": "audit_error", "charged": None,
            "expected": None, "dollar_impact": 0.0, "confidence": "low",
            "explanation": f"Input record {lineno} was not audited: {why}."}
    return {"invoice_id": invoice_id if invoice_id is not None else f"(input line {lineno})",
            "customer_id": _label(inv.get("customer_id")),
            "findings": [], "total_overbilled": 0.0,
            "review_queue": [item], "review_total": 0.0,
            "summary": f"Not audited: {why}.", "error": why}


def audit_record(rt, text, lineno=0):
    """Audit one JSONL line. Always returns a record; never raises."""
    inv = None
    try:
        inv = json.loads(text)
        if not isinstance(inv, dict):
            return _error_record(lineno, None, "it is not a JSON object")
        rec = run_one(rt, inv)
        rec["invoice_id"] = _label(rec.get("invoice_id"))
        rec["customer_id"] = _label(inv.get("customer_id"))
        return rec
    except json.JSONDecodeError as e:
        return _error_record(lineno, None, f"it is not valid JSON ({e.msg}, column {e.colno})")
    except Exception as e:   # noqa: BLE001 - the backstop: no single record may end the run
        return _error_record(lineno, inv, f"an unexpected {type(e).__name__} was raised ({e})")


def audit_file(invoices_path, out_path, rates_path=RATE_TABLE):
    """Audit every invoice in a JSONL file. Returns the list of audit records."""
    rt = pricing.load_rates(rates_path)
    records = []
    with open(invoices_path, encoding="utf-8") as fin, \
            open(out_path, "w", encoding="utf-8") as fout:
        for lineno, line in enumerate(fin, 1):
            if not line.strip():
                continue
            rec = audit_record(rt, line, lineno)
            fout.write(json.dumps(rec) + "\n")
            records.append(rec)
    return records


def summarize(records):
    """Roll the batch up: what was claimed, what was held back, and why."""
    by_type: dict[str, dict[str, float]] = defaultdict(lambda: {"count": 0, "dollars": 0.0})
    by_customer: dict[object, float] = defaultdict(float)
    review_by_type: dict[str, int] = defaultdict(int)
    for rec in records:
        for f in rec["findings"]:
            if f["dollar_impact"] <= 0:
                continue                      # undercharges are informational
            label = f.get("cause") or f["type"]
            by_type[label]["count"] += 1
            by_type[label]["dollars"] += f["dollar_impact"]
            by_customer[rec.get("customer_id")] += f["dollar_impact"]
        for f in rec["review_queue"]:
            review_by_type[f["type"]] += 1
    errors = sum(1 for r in records if r.get("error"))
    return {
        "invoices": len(records) - errors,
        "errors": errors,
        "invoices_flagged": sum(1 for r in records if r["total_overbilled"] > 0),
        "total_overbilled": round(sum(r["total_overbilled"] for r in records), 2),
        "review_items": sum(len(r["review_queue"]) for r in records),
        "review_total": round(sum(r["review_total"] for r in records), 2),
        "by_type": {t: {"count": v["count"], "dollars": round(v["dollars"], 2)}
                    for t, v in sorted(by_type.items(), key=lambda kv: -kv[1]["dollars"])},
        "by_customer": {c: round(d, 2)
                        for c, d in sorted(by_customer.items(), key=lambda kv: -kv[1])},
        "review_by_type": dict(sorted(review_by_type.items())),
    }


def print_summary(s):
    labels = [*s["by_type"], *s["review_by_type"], *(str(c) for c in s["by_customer"])]
    L = max([30] + [len(x) for x in labels])      # a compound cause can be a long label
    W = L + 34
    print("=" * W)
    print("AUDIT SUMMARY")
    print("=" * W)
    print(f"  invoices audited         {s['invoices']}")
    if s["errors"]:
        print(f"  could NOT be audited     {s['errors']} record(s) - see audit_error in the review queue")
    print(f"  invoices with a claim    {s['invoices_flagged']}")
    print(f"  confident overbilling    ${s['total_overbilled']:,.2f}")
    print(f"  held for human review    {s['review_items']} item(s), "
          f"up to ${s['review_total']:,.2f}")
    if s["by_type"]:
        print("-" * W)
        print(f"  {'confident claims by cause':{L}s} {'count':>5} {'dollars':>12}")
        for t, v in s["by_type"].items():
            print(f"  {t:{L}s} {v['count']:>5} {v['dollars']:>12,.2f}")
    if s["by_customer"]:
        print("-" * W)
        print(f"  {'confident claims by customer':{L}s} {'dollars':>18}")
        for c, d in s["by_customer"].items():
            print(f"  {str(c):{L}s} {d:>18,.2f}")
    if s["review_by_type"]:
        print("-" * W)
        print(f"  {'review queue by type':{L}s} {'count':>5}")
        for t, n in s["review_by_type"].items():
            print(f"  {t:{L}s} {n:>5}")
    print("=" * W)


def _cell(value):
    """A CSV cell that a spreadsheet will show, not run. Invoice ids and line refs
    are the carrier's text, and this file is made to be opened in a spreadsheet,
    where text starting with = + - or @ is a formula. Numbers are left alone."""
    if isinstance(value, str) and value[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + value
    return value


def write_csv(records, path):
    """One row per finding, confident and review-queue alike."""
    n = 0
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        for rec in records:
            for queue, items in (("claim", rec["findings"]), ("review", rec["review_queue"])):
                for item in items:
                    # a confident undercharge is information, not money to claim back
                    status = "info" if queue == "claim" and item["dollar_impact"] <= 0 else queue
                    row = {**item, "invoice_id": rec["invoice_id"],
                           "customer_id": rec.get("customer_id"), "status": status,
                           "cause": item.get("cause", "")}
                    w.writerow({k: _cell(v) for k, v in row.items()})
                    n += 1
    return n


def main(argv=None):
    ap = argparse.ArgumentParser(description="Audit freight invoices against contract terms.")
    ap.add_argument("--invoices", default="synthetic_invoices.jsonl",
                    help="input invoices, one JSON object per line")
    ap.add_argument("--out", default="audits.jsonl", help="audit records (JSONL)")
    ap.add_argument("--rates", default=RATE_TABLE,
                    help="contract & tariff table (default: the one shipped with the package)")
    ap.add_argument("--csv", metavar="PATH",
                    help="also export every finding as a flat CSV worksheet")
    ap.add_argument("--quiet", action="store_true", help="skip the printed summary")
    ap.add_argument("--strict", action="store_true",
                    help="exit 1 if any input record could not be audited")
    args = ap.parse_args(argv)

    try:
        records = audit_file(args.invoices, args.out, args.rates)
    except pricing.RateTableError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except OSError as e:
        print(f"error: cannot open {e.filename}: {e.strerror}", file=sys.stderr)
        return 2

    summary = summarize(records)
    print(f"audited {summary['invoices']} invoices -> {args.out}")
    if args.csv:
        print(f"wrote {write_csv(records, args.csv)} findings -> {args.csv}")
    if not args.quiet:
        print_summary(summary)
    if summary["errors"]:
        print(f"warning: {summary['errors']} input record(s) could not be audited",
              file=sys.stderr)
        if args.strict:
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
