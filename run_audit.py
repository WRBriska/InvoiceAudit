"""
run_audit.py — audit every invoice through the LangGraph pipeline.

    python run_audit.py                                   # the synthetic eval set
    python run_audit.py --invoices mine.jsonl --out mine_audits.jsonl
    python run_audit.py --csv findings.csv                # + a flat claims worksheet

Writes one audit record per invoice (JSONL), prints a batch summary, and can also
export every finding as one CSV row, which is the shape a dispute desk actually
works from. The `status` column tells the rows apart: `claim` (confident
overbilling), `review` (held for a human), `info` (a confident undercharge).
"""

import argparse
import csv
import json
from collections import defaultdict

import pricing
from audit_graph import run_one

CSV_FIELDS = ["invoice_id", "customer_id", "line_ref", "status", "type", "cause",
              "charged", "expected", "dollar_impact", "explanation"]


def audit_file(invoices_path, out_path, rates_path="rate_table.json"):
    """Audit every invoice in a JSONL file. Returns the list of audit records."""
    rt = pricing.load_rates(rates_path)
    records = []
    with open(invoices_path) as fin, open(out_path, "w") as fout:
        for line in fin:
            if not line.strip():
                continue
            inv = json.loads(line)
            rec = run_one(rt, inv)
            rec["customer_id"] = inv.get("customer_id")
            fout.write(json.dumps(rec) + "\n")
            records.append(rec)
    return records


def summarize(records):
    """Roll the batch up: what was claimed, what was held back, and why."""
    by_type = defaultdict(lambda: {"count": 0, "dollars": 0.0})
    by_customer = defaultdict(float)
    review_by_type = defaultdict(int)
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
    return {
        "invoices": len(records),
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
    W = 64
    print("=" * W)
    print("AUDIT SUMMARY")
    print("=" * W)
    print(f"  invoices audited         {s['invoices']}")
    print(f"  invoices with a claim    {s['invoices_flagged']}")
    print(f"  confident overbilling    ${s['total_overbilled']:,.2f}")
    print(f"  held for human review    {s['review_items']} item(s), "
          f"up to ${s['review_total']:,.2f}")
    if s["by_type"]:
        print("-" * W)
        print(f"  {'confident claims by cause':30s} {'count':>5} {'dollars':>12}")
        for t, v in s["by_type"].items():
            print(f"  {t:30s} {v['count']:>5} {v['dollars']:>12,.2f}")
    if s["by_customer"]:
        print("-" * W)
        print(f"  {'confident claims by customer':30s} {'dollars':>18}")
        for c, d in s["by_customer"].items():
            print(f"  {str(c):30s} {d:>18,.2f}")
    if s["review_by_type"]:
        print("-" * W)
        print(f"  {'review queue by type':30s} {'count':>5}")
        for t, n in s["review_by_type"].items():
            print(f"  {t:30s} {n:>5}")
    print("=" * W)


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
                    w.writerow({**item, "invoice_id": rec["invoice_id"],
                                "customer_id": rec.get("customer_id"), "status": status,
                                "cause": item.get("cause", "")})
                    n += 1
    return n


def main(argv=None):
    ap = argparse.ArgumentParser(description="Audit freight invoices against contract terms.")
    ap.add_argument("--invoices", default="synthetic_invoices.jsonl",
                    help="input invoices, one JSON object per line")
    ap.add_argument("--out", default="audits.jsonl", help="audit records (JSONL)")
    ap.add_argument("--rates", default="rate_table.json", help="contract & tariff table")
    ap.add_argument("--csv", metavar="PATH",
                    help="also export every finding as a flat CSV worksheet")
    ap.add_argument("--quiet", action="store_true", help="skip the printed summary")
    args = ap.parse_args(argv)

    records = audit_file(args.invoices, args.out, args.rates)
    print(f"audited {len(records)} invoices -> {args.out}")
    if args.csv:
        print(f"wrote {write_csv(records, args.csv)} findings -> {args.csv}")
    if not args.quiet:
        print_summary(summarize(records))


if __name__ == "__main__":
    main()
