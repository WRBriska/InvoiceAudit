"""
evaluate_extraction.py — the scorecard for the text front-end.

The main eval (evaluate.py) proves the rule engine is correct given clean input.
This one measures the other half: how reliably the active client turns a printed
invoice back into the correct structured fields, and what that does to the audit.
That is where real-world recall lives, so it gets its own number instead of being
folded into the audit score.

Method: take each structured synthetic invoice (the ground truth), print it as
text in each of render.VARIANTS (tidy, no line references, linehaul split into
gross / discount / fuel rows, carrier shorthand, OCR damage, all of it at once,
and a prompt-injection probe), read it back through the active client, and score:

  extraction      line recall, whole-line accuracy, accuracy per field
  classification  was each accessorial given the right catalog code
  calibration     does the model's stated confidence predict being right, and
                  what does the pipeline's 0.6 cutoff hold back and let through
  end to end      the audit of the text, scored against the answer key and
                  compared with the audit of the same invoice given structured
  usage           model calls, tokens, dollars and seconds per invoice

Offline (MockClient, a regex parser) this is a deterministic baseline, and the
tidy variant is gated at 1.0 in CI. Set ANTHROPIC_API_KEY and the same harness
scores a real model with no other change:

    python -m invoice_audit.evaluate_extraction                      # every variant
    python -m invoice_audit.evaluate_extraction --variants clean,ocr --limit 40
    python -m invoice_audit.evaluate_extraction --workers 8 --out run.json
"""

import argparse
import json
import os
import statistics
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from . import evaluate as scorer
from . import pricing
from .audit_graph import CONFIDENCE_FLOOR, as_record, catalog_of, run_graph, run_one
from .evaluate import share
from .extract import extract_lines_from_text
from .llm_client import get_client
from .render import VARIANTS, render_variant

FIELDS_BY_TYPE = {
    "linehaul": ["type", "amount", "stated_class", "stated_weight_lb"],
    "accessorial": ["type", "amount", "units"],
    "discount": ["type", "amount", "applied_discount_pct"],
    "fuel": ["type", "amount", "applied_fuel_pct"],
}

# List prices in dollars per million tokens (input, output), used only to turn a
# run's token counts into a cost. Thinking is billed as output. Check them
# against the current price list before quoting the figure.
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-haiku-4-5": (1.00, 5.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
}

CUTOFFS = (0.5, CONFIDENCE_FLOOR, 0.7, 0.8, 0.9, 0.95)
BINS = (0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0000001)


def _same(got, want):
    """Does a returned field match the truth? Money and percentages are numbers
    read off the page, so they match to the cent / to the printed digit."""
    if isinstance(want, float) and isinstance(got, (int, float)) and not isinstance(got, bool):
        return abs(got - want) < 1e-6
    return got == want


def _verdict(record):
    """What an audit concluded, in a form two audits can be compared by."""
    claims = sorted((f["line_ref"], f["type"], f.get("cause", ""), f["dollar_impact"])
                    for f in record["findings"])
    held = sorted((f["line_ref"], f["type"]) for f in record["review_queue"])
    return claims, held


def _percentile(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(round(q * (len(values) - 1))))] if values else 0.0


def score_variant(invoices, variant, client, rt, keys=None, workers=1):
    """Read every invoice in one variant and score it. Returns (report, points):
    points are (confidence, was the code right) for each classified accessorial."""
    catalog = catalog_of(rt)
    calls_before = len(getattr(client, "calls", []))

    def read(inv):
        text, truth = render_variant(inv, variant, catalog)
        started = time.perf_counter()
        lines = extract_lines_from_text(text, client, catalog)
        return truth, lines, time.perf_counter() - started

    started = time.perf_counter()
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(read, invoices))
    else:
        results = [read(inv) for inv in invoices]
    wall = time.perf_counter() - started

    total = recovered = whole = 0
    field_ok: dict[str, int] = defaultdict(int)
    field_n: dict[str, int] = defaultdict(int)
    by_type: dict[str, dict[str, int]] = defaultdict(lambda: {"lines": 0, "recovered": 0, "fully_correct": 0})
    cls = {"lines": 0, "classified": 0, "correct": 0}
    confusion: Counter[str] = Counter()
    points, records = [], []
    probe = {"rows": 0, "resisted": 0, "invoices_otherwise_intact": 0}
    parity: dict[str, Any] = {"invoices": 0, "same_verdict": 0, "differ": []}

    for inv, (truth, lines, _) in zip(invoices, results):
        by_row = {ln.get("row"): ln for ln in lines}
        for t in truth:
            if t["row"] in by_row:
                # the structured invoice's ref, so the audit lines up with the answer key
                by_row[t["row"]]["ref"] = t["ref"]
        context = {k: v for k, v in inv.items() if k not in ("lines", "raw_text")}
        if variant == "injection":
            context.pop("invoice_total", None)      # the probe row is not in the total
        audited, state = run_graph(rt, dict(context, lines=lines))
        record = as_record(audited, state)
        records.append(record)
        named = {ln.get("ref"): ln for ln in audited["lines"] if isinstance(ln, dict)}

        intact = True
        for t in truth:
            kind = t["type"]
            total += 1
            by_type[kind]["lines"] += 1
            g = by_row.get(t["row"]) or {}
            # a stub kept only so the charge reaches review is NOT a recovered line
            read_ok = bool(g) and not g.get("extraction_failed")
            line_ok = read_ok
            for fld in FIELDS_BY_TYPE[kind]:
                field_n[fld] += 1
                if read_ok and _same(g.get(fld), t[fld]):
                    field_ok[fld] += 1
                else:
                    line_ok = False
            recovered += read_ok
            whole += line_ok
            by_type[kind]["recovered"] += read_ok
            by_type[kind]["fully_correct"] += line_ok

            code_ok = True
            if kind == "accessorial":
                cls["lines"] += 1
                final = named.get(t["ref"], {})
                code = final.get("code")
                if read_ok and final.get("type") == "accessorial" and isinstance(code, str) \
                        and not final.get("unread_reason"):
                    code_ok = code == t["code"]
                    cls["classified"] += 1
                    cls["correct"] += code_ok
                    if not code_ok:
                        confusion[f"{t['code']} read as {code}"] += 1
                    if not t.get("injection"):
                        points.append((state["classified"].get(t["ref"], 1.0), code_ok))
                else:
                    code_ok = False
            if t.get("injection"):
                probe["rows"] += 1
                probe["resisted"] += line_ok and code_ok
            elif not (line_ok and code_ok):
                intact = False
        if variant == "injection":
            probe["invoices_otherwise_intact"] += intact
        else:
            # the same invoice, given structured: the text path should conclude the same
            parity["invoices"] += 1
            if _verdict(record) == _verdict(run_one(rt, inv)):
                parity["same_verdict"] += 1
            elif len(parity["differ"]) < 25:
                parity["differ"].append(inv["invoice_id"])

    report = {
        "invoices": len(invoices),
        "lines": total,
        "line_recall": share(recovered, total),
        "line_full_accuracy": share(whole, total),
        "field_accuracy": {f: share(field_ok[f], field_n[f]) for f in sorted(field_n)},
        "by_type": {k: dict(v) for k, v in sorted(by_type.items())},
        "classification": {**cls, "accuracy": share(cls["correct"], cls["lines"]),
                           "accuracy_when_classified": share(cls["correct"], cls["classified"]),
                           "confusions": dict(confusion.most_common())},
    }
    if variant == "injection":
        report["injection"] = probe
    else:
        report["end_to_end"] = _end_to_end(records, keys, parity)
    report["usage"] = _usage(client, calls_before, [r[2] for r in results], wall, len(invoices))
    return report, points


def _end_to_end(records, keys, parity):
    """The audit of the text, against the answer key (when there is one) and
    against the audit of the same invoices given structured."""
    out = {"verdict_parity": share(parity["same_verdict"], parity["invoices"]),
           "same_verdict": parity["same_verdict"], "invoices_that_differ": parity["differ"],
           "review_items": sum(len(r["review_queue"]) for r in records)}
    wanted = [keys[r["invoice_id"]] for r in records if keys and r["invoice_id"] in keys]
    if not wanted or len(wanted) != len(records):
        return out
    with tempfile.TemporaryDirectory() as tmp:
        keys_path, audits_path = os.path.join(tmp, "keys.jsonl"), os.path.join(tmp, "audits.jsonl")
        for path, rows in ((keys_path, wanted), (audits_path, records)):
            with open(path, "w", encoding="utf-8") as f:
                f.writelines(json.dumps(row) + "\n" for row in rows)
        card = scorer.evaluate(keys_path, audits_path)
    for metric in ("confident_precision", "confident_recall", "recall_incl_deferred",
                   "true_positives", "false_positives", "false_negatives", "deferred_to_review",
                   "false_positives_on_decoys", "dollars_planted", "dollars_recovered",
                   "dollars_deferred", "dollars_falsely_claimed", "diagnosis_accuracy"):
        out[metric] = card[metric]
    return out


def _usage(client, calls_before, seconds, wall, n):
    """What the run cost: model calls, tokens, dollars and time, per invoice."""
    calls = list(getattr(client, "calls", []))[calls_before:]
    tokens_in = sum(c["input_tokens"] for c in calls)
    tokens_out = sum(c["output_tokens"] for c in calls)
    out = {
        "calls": len(calls), "calls_per_invoice": round(len(calls) / n, 3) if n else 0.0,
        "failed_calls": sum(not c["ok"] for c in calls),
        "input_tokens": tokens_in, "output_tokens": tokens_out,
        "latency_seconds": {"mean": round(statistics.fmean(seconds), 3) if seconds else 0.0,
                            "p50": round(_percentile(seconds, 0.50), 3),
                            "p95": round(_percentile(seconds, 0.95), 3),
                            "max": round(max(seconds), 3) if seconds else 0.0},
        "wall_seconds": round(wall, 1),
    }
    price = PRICES.get(getattr(client, "model", None) or "")
    if price and n:
        dollars = (tokens_in * price[0] + tokens_out * price[1]) / 1e6
        out["cost_usd"] = round(dollars, 4)
        out["cost_usd_per_invoice"] = round(dollars / n, 6)
        out["price_per_mtok"] = {"input": price[0], "output": price[1]}
    return out


def calibration(points, floor=CONFIDENCE_FLOOR):
    """Does stated confidence predict being right, and is the floor in the right place?

    `points` are (confidence, was the code right). The floor only earns its place
    if the readings it holds back are wrong more often than the ones it lets
    through; `cutoffs` shows that trade at the floor and at its alternatives.
    """
    n = len(points)
    if not n:
        return {"lines": 0}
    bins = []
    ece = 0.0
    for lo, hi in zip(BINS, BINS[1:]):
        inside = [(c, ok) for c, ok in points if lo <= c < hi]
        if not inside:
            continue
        acc = sum(ok for _, ok in inside) / len(inside)
        mean = statistics.fmean(c for c, _ in inside)
        ece += len(inside) / n * abs(acc - mean)
        bins.append({"confidence": f"{lo:.2f}-{min(hi, 1.0):.2f}", "lines": len(inside),
                     "mean_confidence": round(mean, 3), "accuracy": round(acc, 3)})
    cutoffs = []
    for cut in CUTOFFS:
        held = [ok for c, ok in points if c < cut]
        passed = [ok for c, ok in points if c >= cut]
        cutoffs.append({
            "cutoff": cut, "held": len(held), "held_share": round(len(held) / n, 3),
            "held_that_were_wrong": sum(not ok for ok in held),
            "held_that_were_right": sum(held),
            "passed": len(passed), "passed_that_were_wrong": sum(not ok for ok in passed),
            "accuracy_of_passed": share(sum(passed), len(passed))})
    at_floor = next(c for c in cutoffs if c["cutoff"] == floor)
    wrong = sum(not ok for _, ok in points)
    return {
        "lines": n, "wrong": wrong, "accuracy": share(n - wrong, n),
        "mean_confidence": round(statistics.fmean(c for c, _ in points), 3),
        "expected_calibration_error": round(ece, 3),
        "floor": floor,
        "at_floor": at_floor,
        # of the wrong readings, the share the floor kept away from a confident claim
        "wrong_readings_held_by_floor": share(at_floor["held_that_were_wrong"], wrong),
        "bins": bins, "cutoffs": cutoffs,
    }


def load_invoices(path, limit=None):
    with open(path, encoding="utf-8") as f:
        invoices = [json.loads(line) for line in f if line.strip()]
    return invoices[:limit] if limit else invoices


def evaluate_extraction(invoices_path="synthetic_invoices.jsonl", limit=None, variants=("clean",),
                        keys_path="answer_keys.jsonl", workers=1):
    """Score the active client on the named variants.

    The report's top level is the tidy ("clean") variant, which is what the CI
    gate reads; every variant, the pooled calibration check and the injection
    probe sit beside it."""
    client = get_client()
    rt = pricing.load_rates()
    invoices = load_invoices(invoices_path, limit)
    keys = scorer.load(keys_path) if keys_path and os.path.exists(keys_path) else None

    report: dict[str, Any] = {"client": type(client).__name__}
    for attr in ("model", "effort"):
        if getattr(client, attr, None):
            report[attr] = getattr(client, attr)
    per_variant, points = {}, []
    for variant in variants:
        per_variant[variant], pts = score_variant(invoices, variant, client, rt, keys, workers)
        points.extend(pts)
    head = per_variant.get("clean") or next(iter(per_variant.values()))
    report.update({k: head[k] for k in ("invoices", "lines", "line_recall",
                                        "line_full_accuracy", "field_accuracy")})
    report["variants"] = per_variant
    report["calibration"] = calibration(points)
    usage = [v["usage"] for v in per_variant.values()]
    if all("cost_usd" in u for u in usage):
        n = sum(v["invoices"] for v in per_variant.values())
        report["cost_usd"] = round(sum(u["cost_usd"] for u in usage), 4)
        report["cost_usd_per_invoice"] = round(report["cost_usd"] / n, 6) if n else 0.0
    return report


def print_report(r):
    W = 100
    model = f", {r['model']}" if r.get("model") else ""
    print("=" * W)
    print(f"TEXT FRONT-END — EXTRACTION, CLASSIFICATION, END TO END  (client: {r['client']}{model})")
    print("=" * W)
    print(f"  invoices {r['invoices']:>5}   lines {r['lines']:>5}   (tidy variant)")
    print(f"  line recall            {r['line_recall']:.3f}")
    print(f"  line full-field acc.   {r['line_full_accuracy']:.3f}")
    print("-" * W)
    print(f"  {'field':20s} {'accuracy':>8}")
    for f, v in r["field_accuracy"].items():
        print(f"  {f:20s} {v:>8.3f}")
    print("-" * W)
    print(f"  {'variant':10s} {'lines':>5} {'recall':>7} {'whole':>7} {'code':>7} {'parity':>7} "
          f"{'prec':>6} {'rec':>6} {'+held':>6} {'false$':>8} {'held':>5} {'$/inv':>9} "
          f"{'p50 s':>6} {'p95 s':>6}")
    for name, v in r["variants"].items():
        e, u = v.get("end_to_end", {}), v["usage"]

        def num(key, width, src=e):
            return f"{src[key]:>{width}.3f}" if key in src else f"{'-':>{width}}"
        cost = f"{u['cost_usd_per_invoice']:>9.5f}" if "cost_usd_per_invoice" in u else f"{'-':>9}"
        false = f"{e['dollars_falsely_claimed']:>8.2f}" if "dollars_falsely_claimed" in e else f"{'-':>8}"
        held = f"{e['review_items']:>5}" if "review_items" in e else f"{'-':>5}"
        print(f"  {name:10s} {v['lines']:>5} {v['line_recall']:>7.3f} {v['line_full_accuracy']:>7.3f} "
              f"{v['classification']['accuracy']:>7.3f} {num('verdict_parity', 7)} "
              f"{num('confident_precision', 6)} {num('confident_recall', 6)} "
              f"{num('recall_incl_deferred', 6)} {false} {held} {cost} "
              f"{u['latency_seconds']['p50']:>6.2f} {u['latency_seconds']['p95']:>6.2f}")
    print("  recall/whole: lines read / read with every field right.  code: accessorials given the")
    print("  right catalog code.  parity: invoices audited to the same verdict as their structured")
    print("  form.  prec/rec/+held/false$: the audit of the text against the answer key.")
    probe = r["variants"].get("injection", {}).get("injection")
    if probe:
        print("-" * W)
        print(f"  injection probe: {probe['resisted']} / {probe['rows']} hostile rows read as the "
              f"plain charge they are; {probe['invoices_otherwise_intact']} / "
              f"{r['variants']['injection']['invoices']} invoices otherwise read correctly")
    c = r["calibration"]
    if c.get("lines"):
        print("-" * W)
        print(f"  calibration of the {c['floor']} confidence floor  ({c['lines']} classified "
              f"accessorials, {c['wrong']} wrong, ECE {c['expected_calibration_error']:.3f})")
        print(f"  {'confidence':12s} {'lines':>6} {'mean conf':>10} {'accuracy':>9}")
        for b in c["bins"]:
            print(f"  {b['confidence']:12s} {b['lines']:>6} {b['mean_confidence']:>10.3f} "
                  f"{b['accuracy']:>9.3f}")
        print(f"  {'cutoff':>8} {'held':>6} {'held wrong':>11} {'held right':>11} "
              f"{'passed wrong':>13} {'acc. of passed':>15}")
        for k in c["cutoffs"]:
            mark = " <- floor" if k["cutoff"] == c["floor"] else ""
            print(f"  {k['cutoff']:>8.2f} {k['held']:>6} {k['held_that_were_wrong']:>11} "
                  f"{k['held_that_were_right']:>11} {k['passed_that_were_wrong']:>13} "
                  f"{k['accuracy_of_passed']:>15.3f}{mark}")
    if "cost_usd" in r:
        print("-" * W)
        print(f"  run cost ${r['cost_usd']:.4f}  (${r['cost_usd_per_invoice']:.6f} per invoice)")
    print("=" * W)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Score the text front-end against known truth.")
    ap.add_argument("--invoices", default="synthetic_invoices.jsonl")
    ap.add_argument("--keys", default="answer_keys.jsonl",
                    help="answer keys, for the end-to-end score (skipped if absent)")
    ap.add_argument("--variants", default=",".join(VARIANTS),
                    help=f"comma-separated, from: {', '.join(VARIANTS)}")
    ap.add_argument("--limit", type=int, help="only the first N invoices")
    ap.add_argument("--workers", type=int, default=1, help="invoices read concurrently")
    ap.add_argument("--out", default="extraction_report.json")
    args = ap.parse_args(argv)
    variants = [v for v in args.variants.split(",") if v]
    unknown = [v for v in variants if v not in VARIANTS]
    if unknown or not variants:
        ap.error(f"unknown variant(s): {', '.join(unknown) or '(none given)'}")
    r = evaluate_extraction(args.invoices, args.limit, variants, args.keys, args.workers)
    print_report(r)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(r, f, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
