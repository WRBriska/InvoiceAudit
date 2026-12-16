"""
evaluate.py — the scorecard.

Scores audits.jsonl against answer_keys.jsonl and prints the table that anchors
the README. Five things it does that a naive scorer doesn't:

  1. Counts the REVIEW QUEUE as its own outcome. A finding the system routed to a
     human (low classification confidence) is neither a confident catch nor a
     silent miss — conflating it with a miss understates the system and hides the
     triage behavior, which is the point of the design. It also counts what the
     queue COSTS: how many held items were real errors and how many were valid
     charges a reviewer now has to clear. Zero false positives is cheap if every
     doubtful line is simply handed to a person.

  2. Breaks recall down BY ERROR TYPE, so a concentrated failure mode (e.g. "all
     misses are phantom_accessorial") is visible instead of averaged away.

  3. Reports DOLLAR-RECOVERY accuracy — in freight audit, dollars are the metric
     that matters, not line counts — over OVERBILLING ONLY. A carrier undercharge
     is a discrepancy, and catching one is scored as a catch, but it is not money
     to recover: netting it against overbilling would shrink both the dollars
     planted and the dollars recovered and call the result a recovery rate.

  4. Scores the DIAGNOSIS, not just the detection. Catching that a line is $40
     over is half the job; the dispute needs to say WHY (wrong weight break vs.
     missed discount vs. stale fuel week). "Diagnosis accuracy" is the share of
     confidently-caught errors whose reported cause matches the planted type —
     for a line with two things wrong, both of them.

  5. Scores invoices carrying TWO discrepancies as a unit: resolved only if every
     planted error on the invoice was caught with the right cause and nothing
     else was claimed.

Matching is line-level. A planted discrepancy on line L is a true positive iff
the audit reports a confident finding on L; a review-queue entry on L is scored
separately as "deferred".
"""

import json
from collections import defaultdict


def load(path):
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    return {r["invoice_id"]: r for r in rows}


def share(part, whole):
    """part / whole to three places, with one exception: never rounded UP to 1.0.

    The quality gate holds these scores to exactly 1.0, and 1,999 right out of
    2,000 is 0.9995 - which ordinary rounding prints, and gates, as a perfect
    1.000. So 1.0 is reserved for "every one", and anything short reads 0.999 at
    most. All three scorers take their ratios from here."""
    if not whole:
        return 0.0
    r = round(part / whole, 3)
    return 0.999 if r >= 1.0 and part < whole else r


def reported_cause(finding):
    """The label the engine put on a finding: the diagnosed root cause for a
    linehaul variance, the finding type itself for everything else."""
    return finding.get("cause") or finding["type"]


def same_cause(reported, planted):
    """A compound cause is its parts joined with '+'. The order they are written
    in is presentation; the diagnosis is right iff it names the same parts."""
    return set(reported.split("+")) == set(planted.split("+"))


def evaluate(keys_path="answer_keys.jsonl", audits_path="audits.jsonl"):
    keys = load(keys_path)
    auds = load(audits_path)

    tp = fp = fn = deferred = 0
    decoy_fp = diagnosed = 0
    misdiagnoses = []
    per_type: dict[str, dict[str, int]] = defaultdict(lambda: {"planted": 0, "caught": 0, "diagnosed": 0,
                                    "deferred": 0, "missed": 0})
    over_planted = over_recovered = over_deferred = false_claims = 0.0
    under = {"planted": 0, "reported": 0, "dollars": 0.0}
    queue = {"items": 0, "planted": 0, "decoys": 0, "other": 0}
    multi = {"invoices": 0, "resolved": 0}

    for iid, k in keys.items():
        truth = {d["line_ref"]: d for d in k["discrepancies"]}
        decoys = {d["line_ref"] for d in k["decoys"]}
        # an invoice the auditor never produced a record for is all misses
        a = auds.get(iid, {"findings": [], "review_queue": []})
        confident = {f["line_ref"]: f for f in a["findings"]}
        held = a.get("review_queue", [])
        review = {f["line_ref"]: f for f in held}
        resolved = True

        for ref, d in truth.items():
            impact = d["dollar_impact"]
            per_type[d["type"]]["planted"] += 1
            if impact > 0:
                over_planted += impact
            else:
                under["planted"] += 1
                under["dollars"] += impact
            if ref in confident:
                got = confident[ref]
                tp += 1
                per_type[d["type"]]["caught"] += 1
                if impact > 0:
                    # capped at what was planted: over-claiming earns nothing
                    over_recovered += min(max(got["dollar_impact"], 0.0), impact)
                elif got["dollar_impact"] < 0:
                    under["reported"] += 1
                if same_cause(reported_cause(got), d["type"]):
                    diagnosed += 1
                    per_type[d["type"]]["diagnosed"] += 1
                else:
                    resolved = False
                    misdiagnoses.append({"invoice_id": iid, "line_ref": ref,
                                         "planted": d["type"],
                                         "reported": reported_cause(got)})
            elif ref in review:
                deferred += 1
                per_type[d["type"]]["deferred"] += 1
                over_deferred += max(impact, 0.0)
                resolved = False
            else:
                fn += 1
                per_type[d["type"]]["missed"] += 1
                resolved = False

        for ref, f in confident.items():
            if ref not in truth:
                fp += 1
                false_claims += max(f["dollar_impact"], 0.0)
                resolved = False
                if ref in decoys:
                    decoy_fp += 1

        for f in held:
            queue["items"] += 1
            queue["planted" if f["line_ref"] in truth
                  else "decoys" if f["line_ref"] in decoys else "other"] += 1

        if len(truth) > 1 or any("+" in d["type"] for d in truth.values()):
            multi["invoices"] += 1
            multi["resolved"] += resolved

    report = {
        "confident_precision": share(tp, tp + fp),
        "confident_recall": share(tp, tp + fn),
        "recall_incl_deferred": share(tp + deferred, tp + fn + deferred),
        # 2PR / (P + R), written on the counts it is made of
        "f1": share(2 * tp, 2 * tp + fp + fn),
        "true_positives": tp, "false_positives": fp,
        "false_negatives": fn, "deferred_to_review": deferred,
        "false_positives_on_decoys": decoy_fp,
        # dollars are OVERBILLING only; undercharges are reported beside them
        "dollars_planted": round(over_planted, 2),
        "dollars_recovered": round(over_recovered, 2),
        "dollars_deferred": round(over_deferred, 2),
        "dollars_falsely_claimed": round(false_claims, 2),
        # in whole cents, so "all of it" is an exact comparison and not a float one
        "dollar_recovery_accuracy": share(round(over_recovered * 100), round(over_planted * 100)),
        "undercharges": {**under, "dollars": round(under["dollars"], 2)},
        "diagnosis_accuracy": share(diagnosed, tp),
        "correctly_diagnosed": diagnosed,
        "misdiagnoses": misdiagnoses,
        "review_queue": {**queue, "precision": share(queue["planted"], queue["items"])},
        "multi_discrepancy": multi,
        "per_type": {t: dict(v) for t, v in sorted(per_type.items())},
    }
    return report


def print_report(r):
    L = max([28] + [len(t) for t in r["per_type"]])   # a compound type is a long label
    W = max(64, L + 34)
    u, q, m = r["undercharges"], r["review_queue"], r["multi_discrepancy"]
    print("=" * W)
    print("FREIGHT INVOICE AUDIT — EVALUATION")
    print("=" * W)
    print(f"  Precision (confident)      {r['confident_precision']:.3f}")
    print(f"  Recall (confident)         {r['confident_recall']:.3f}")
    print(f"  Recall (incl. deferred)    {r['recall_incl_deferred']:.3f}")
    print(f"  F1                         {r['f1']:.3f}")
    print(f"  Dollar-recovery accuracy   {r['dollar_recovery_accuracy']:.3f}  "
          f"(${r['dollars_recovered']:,.0f} / ${r['dollars_planted']:,.0f} overbilled)")
    print(f"      held for review        ${r['dollars_deferred']:,.0f}"
          f"      falsely claimed  ${r['dollars_falsely_claimed']:,.0f}")
    print(f"  Undercharges (info only)   {u['reported']} / {u['planted']} reported  "
          f"(-${abs(u['dollars']):,.0f}, not netted against overbilling)")
    print(f"  Diagnosis accuracy         {r['diagnosis_accuracy']:.3f}  "
          f"({r['correctly_diagnosed']} / {r['true_positives']} caught errors, right cause)")
    print(f"  Two-discrepancy invoices   {m['resolved']} / {m['invoices']} fully resolved")
    print("-" * W)
    print(f"  TP={r['true_positives']}  FP={r['false_positives']}  "
          f"FN={r['false_negatives']}  deferred={r['deferred_to_review']}")
    print(f"  False positives on decoy (valid-but-unusual) lines: "
          f"{r['false_positives_on_decoys']}")
    print(f"  Review queue: {q['items']} items = {q['planted']} planted errors + "
          f"{q['decoys']} decoys + {q['other']} other")
    print("-" * W)
    print(f"  {'error type':{L}s} {'plant':>5} {'caught':>6} {'cause':>5} {'defer':>5} {'miss':>5}")
    for t, v in r["per_type"].items():
        print(f"  {t:{L}s} {v['planted']:>5} {v['caught']:>6} {v['diagnosed']:>5} "
              f"{v['deferred']:>5} {v['missed']:>5}")
    for mis in r["misdiagnoses"]:
        print(f"  misdiagnosed  {mis['invoice_id']} {mis['line_ref']}: planted "
              f"{mis['planted']}, reported {mis['reported']}")
    print("=" * W)


if __name__ == "__main__":
    r = evaluate()
    print_report(r)
    with open("eval_report.json", "w", encoding="utf-8") as f:
        json.dump(r, f, indent=2)
