"""The scorer is what every number in the README rests on, so its own arithmetic
is pinned here — on answer keys small enough to score by hand."""

import json

import pytest

from invoice_audit import evaluate


def planted(ref, etype, impact):
    return {"line_ref": ref, "type": etype, "dollar_impact": impact}


def key(invoice_id, *discrepancies, decoys=()):
    return {"invoice_id": invoice_id, "discrepancies": list(discrepancies),
            "decoys": [{"line_ref": ref} for ref in decoys]}


def found(ref, etype, impact, cause=None):
    finding = {"line_ref": ref, "type": etype, "dollar_impact": impact}
    if cause:
        finding["cause"] = cause
    return finding


def audit(invoice_id, findings=(), review=()):
    return {"invoice_id": invoice_id, "findings": list(findings), "review_queue": list(review)}


def score(tmp_path, keys, audits):
    paths = []
    for name, rows in (("keys.jsonl", keys), ("audits.jsonl", audits)):
        path = tmp_path / name
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        paths.append(str(path))
    return evaluate.evaluate(*paths)


def test_dollars_count_overbilling_and_never_net_an_undercharge(tmp_path):
    # $100.00 overbilled on one invoice, $20.00 UNDERbilled on another, both
    # caught. There is $100 to recover, not $80.
    r = score(tmp_path,
              [key("INV-1", planted("L1", "rate_overcharge", 100.00)),
               key("INV-2", planted("L1", "fuel_surcharge_error", -20.00))],
              [audit("INV-1", [found("L1", "linehaul_overcharge", 100.00, "rate_overcharge")]),
               audit("INV-2", [found("L1", "linehaul_undercharge", -20.00, "fuel_surcharge_error")])])
    assert (r["true_positives"], r["false_positives"], r["false_negatives"]) == (2, 0, 0)
    assert (r["dollars_planted"], r["dollars_recovered"]) == (100.00, 100.00)
    assert r["dollar_recovery_accuracy"] == 1.0
    assert r["undercharges"] == {"planted": 1, "reported": 1, "dollars": -20.00}
    assert r["diagnosis_accuracy"] == 1.0


def test_review_queue_is_its_own_outcome_and_its_cost_is_counted(tmp_path):
    # One planted repeat charge and one valid decoy both end up held for review.
    r = score(tmp_path,
              [key("INV-1", planted("A2", "duplicate_charge", 42.50)),
               key("INV-2", decoys=["A1"])],
              [audit("INV-1", review=[found("A2", "duplicate_charge", 42.50)]),
               audit("INV-2", review=[found("A1", "duplicate_charge", 255.00),
                                      found("L1", "unverifiable_line", 0.0)])])
    assert (r["true_positives"], r["false_negatives"], r["deferred_to_review"]) == (0, 0, 1)
    assert r["recall_incl_deferred"] == 1.0
    assert (r["dollars_planted"], r["dollars_recovered"], r["dollars_deferred"]) == (42.50, 0.0, 42.50)
    assert r["false_positives_on_decoys"] == 0          # held is not asserted
    assert r["review_queue"] == {"items": 3, "planted": 1, "decoys": 1, "other": 1,
                                 "precision": 0.333}


def test_false_claim_on_a_decoy_costs_precision_and_is_priced(tmp_path):
    r = score(tmp_path, [key("INV-1", decoys=["A1"])],
              [audit("INV-1", [found("A1", "duplicate_charge", 255.00)])])
    assert (r["false_positives"], r["false_positives_on_decoys"]) == (1, 1)
    assert r["confident_precision"] == 0.0
    assert r["dollars_falsely_claimed"] == 255.00


def test_invoice_the_auditor_never_returned_is_all_misses(tmp_path):
    r = score(tmp_path, [key("INV-1", planted("L1", "rate_overcharge", 10.00))], [])
    assert (r["true_positives"], r["false_negatives"]) == (0, 1)
    assert r["confident_recall"] == 0.0 and r["dollars_recovered"] == 0.0


def test_claiming_more_than_was_planted_recovers_no_extra(tmp_path):
    r = score(tmp_path, [key("INV-1", planted("L1", "rate_overcharge", 100.00))],
              [audit("INV-1", [found("L1", "linehaul_overcharge", 150.00, "rate_overcharge")])])
    assert r["dollars_recovered"] == 100.00 and r["dollar_recovery_accuracy"] == 1.0


def test_non_linehaul_finding_is_diagnosed_by_its_type(tmp_path):
    r = score(tmp_path, [key("INV-1", planted("A1", "phantom_accessorial", 35.00))],
              [audit("INV-1", [found("A1", "phantom_accessorial", 35.00)])])
    assert (r["correctly_diagnosed"], r["diagnosis_accuracy"]) == (1, 1.0)


def test_compound_cause_is_matched_as_a_set_of_parts(tmp_path):
    k = [key("INV-1", planted("L1", "discount_error+fuel_surcharge_error", 50.00))]
    right = score(tmp_path, k, [audit("INV-1", [found(
        "L1", "linehaul_overcharge", 50.00, "fuel_surcharge_error+discount_error")])])
    assert right["diagnosis_accuracy"] == 1.0 and right["misdiagnoses"] == []
    assert right["multi_discrepancy"] == {"invoices": 1, "resolved": 1}

    half = score(tmp_path, k, [audit("INV-1", [found(
        "L1", "linehaul_overcharge", 50.00, "discount_error")])])
    assert half["true_positives"] == 1               # caught, with the right dollars...
    assert half["diagnosis_accuracy"] == 0.0         # ...and half the story
    assert half["misdiagnoses"] == [{"invoice_id": "INV-1", "line_ref": "L1",
                                     "planted": "discount_error+fuel_surcharge_error",
                                     "reported": "discount_error"}]
    assert half["multi_discrepancy"] == {"invoices": 1, "resolved": 0}


def test_two_discrepancy_invoice_is_resolved_only_if_everything_is_right(tmp_path):
    k = [key("INV-1", planted("L1", "rate_overcharge", 10.00),
             planted("A1", "phantom_accessorial", 35.00))]
    both = [found("L1", "linehaul_overcharge", 10.00, "rate_overcharge"),
            found("A1", "phantom_accessorial", 35.00)]
    assert score(tmp_path, k, [audit("INV-1", both)])["multi_discrepancy"] == \
        {"invoices": 1, "resolved": 1}
    # one of the two missed
    assert score(tmp_path, k, [audit("INV-1", both[:1])])["multi_discrepancy"]["resolved"] == 0
    # both caught, plus a claim on a line nothing was planted on
    extra = both + [found("A2", "duplicate_charge", 42.50)]
    assert score(tmp_path, k, [audit("INV-1", extra)])["multi_discrepancy"]["resolved"] == 0
    # one of the two held for review instead of claimed
    held = audit("INV-1", both[:1], review=both[1:])
    assert score(tmp_path, k, [held])["multi_discrepancy"]["resolved"] == 0


def test_single_error_invoices_are_not_counted_as_two_discrepancy(tmp_path):
    r = score(tmp_path, [key("INV-1", planted("L1", "rate_overcharge", 10.00)), key("INV-2")],
              [audit("INV-1", [found("L1", "linehaul_overcharge", 10.00, "rate_overcharge")]),
               audit("INV-2")])
    assert r["multi_discrepancy"] == {"invoices": 0, "resolved": 0}


# ---- one batch scored by hand: every number in the report ------------------ #
#
#   INV-1   L1 +100.00 and A1 +0.75 planted; both caught, right causes
#   INV-2   L1 -20.00 planted (an undercharge), caught; decoy A1 held for review
#   INV-3   A2 +85.00 planted, held for review; A1 claimed (+20.00), nothing planted there
#   INV-4   L1 +60.00 planted, two terms wrong; caught for $75.00 and naming only one
#   INV-5   L1 +30.00 planted, caught for $25.00; A1 +48.00 planted, missed;
#           A3 claimed (+0.75), nothing planted there
#   INV-6   L1 +10.00 planted; the auditor returned no record for the invoice
#   INV-7   nothing planted; decoy A1 claimed (+255.00); an undercharge reported on L2
#           (-5.00), nothing planted there; L1 held as unverifiable
#   INV-8   L1 -15.00 planted (an undercharge), held for review; decoy A1 held too
#   INV-9   L1 -12.00 planted (an undercharge), reported as a $0.75 OVERcharge
#   INV-10  L1 +40.00 planted, reported as an $8.00 UNDERcharge
#
#   caught 7 (1:L1 1:A1 2:L1 4:L1 5:L1 9:L1 10:L1)   false findings 4 (3:A1 5:A3 7:A1 7:L2)
#   missed 2 (5:A1 6:L1)                             deferred 2 (3:A2 8:L1)
#   precision 7/11   recall 7/9   recall with deferred 9/11   F1 14/20
#   overbilling planted 100+0.75+85+60+30+48+10+40 = 373.75
#   recovered 100+0.75+60 (capped at what was planted)+25+0 (wrong direction) = 185.75
#   held 85.00 (an undercharge adds nothing)
#   falsely claimed 20+0.75+255 = 275.75 (a false UNDERcharge is a false finding, not dollars)
#   undercharges planted 3 for -47.00, reported as undercharges 1
#   right cause on 6 of the 7 caught; two-discrepancy invoices 1, 4, 5 -> only 1 resolved
#   review queue 5 = planted 2 (3:A2 8:L1) + decoys 2 (2:A1 8:A1) + other 1 (7:L1)

HAND_KEYS = [
    key("INV-1", planted("L1", "rate_overcharge", 100.00),
        planted("A1", "phantom_accessorial", 0.75)),
    key("INV-2", planted("L1", "fuel_surcharge_error", -20.00), decoys=["A1"]),
    key("INV-3", planted("A2", "duplicate_charge", 85.00)),
    key("INV-4", planted("L1", "weight_break_error+discount_error", 60.00)),
    key("INV-5", planted("L1", "discount_error", 30.00),
        planted("A1", "waived_charge_violation", 48.00)),
    key("INV-6", planted("L1", "rate_overcharge", 10.00)),
    key("INV-7", decoys=["A1"]),
    key("INV-8", planted("L1", "discount_error", -15.00), decoys=["A1"]),
    key("INV-9", planted("L1", "fuel_surcharge_error", -12.00)),
    key("INV-10", planted("L1", "rate_overcharge", 40.00)),
]
HAND_AUDITS = [
    audit("INV-1", [found("L1", "linehaul_overcharge", 100.00, "rate_overcharge"),
                    found("A1", "phantom_accessorial", 0.75)]),
    audit("INV-2", [found("L1", "linehaul_undercharge", -20.00, "fuel_surcharge_error")],
          review=[found("A1", "duplicate_charge", 255.00)]),
    audit("INV-3", [found("A1", "phantom_accessorial", 20.00)],
          review=[found("A2", "duplicate_charge", 85.00)]),
    audit("INV-4", [found("L1", "linehaul_overcharge", 75.00, "discount_error")]),
    audit("INV-5", [found("L1", "linehaul_overcharge", 25.00, "discount_error"),
                    found("A3", "phantom_accessorial", 0.75)]),
    audit("INV-7", [found("A1", "duplicate_charge", 255.00),
                    found("L2", "linehaul_undercharge", -5.00, "rate_overcharge")],
          review=[found("L1", "unverifiable_line", 0.0)]),
    audit("INV-8", review=[found("L1", "unverifiable_line", 0.0),
                           found("A1", "duplicate_charge", 42.50)]),
    audit("INV-9", [found("L1", "linehaul_overcharge", 0.75, "fuel_surcharge_error")]),
    audit("INV-10", [found("L1", "linehaul_undercharge", -8.00, "rate_overcharge")]),
]


def per_type_row(planted, caught, diagnosed, deferred, missed):
    return {"planted": planted, "caught": caught, "diagnosed": diagnosed,
            "deferred": deferred, "missed": missed}


def test_every_number_in_the_report_on_a_batch_scored_by_hand(tmp_path):
    r = score(tmp_path, HAND_KEYS, HAND_AUDITS)
    assert r == {
        "confident_precision": 0.636, "confident_recall": 0.778,
        "recall_incl_deferred": 0.818, "f1": 0.7,
        "true_positives": 7, "false_positives": 4, "false_negatives": 2,
        "deferred_to_review": 2, "false_positives_on_decoys": 1,
        "dollars_planted": 373.75, "dollars_recovered": 185.75,
        "dollars_deferred": 85.00, "dollars_falsely_claimed": 275.75,
        "dollar_recovery_accuracy": 0.497,
        "undercharges": {"planted": 3, "reported": 1, "dollars": -47.00},
        "diagnosis_accuracy": 0.857, "correctly_diagnosed": 6,
        "misdiagnoses": [{"invoice_id": "INV-4", "line_ref": "L1",
                          "planted": "weight_break_error+discount_error",
                          "reported": "discount_error"}],
        "review_queue": {"items": 5, "planted": 2, "decoys": 2, "other": 1, "precision": 0.4},
        "multi_discrepancy": {"invoices": 3, "resolved": 1},
        "per_type": {
            "discount_error": per_type_row(2, 1, 1, 1, 0),
            "duplicate_charge": per_type_row(1, 0, 0, 1, 0),
            "fuel_surcharge_error": per_type_row(2, 2, 2, 0, 0),
            "phantom_accessorial": per_type_row(1, 1, 1, 0, 0),
            "rate_overcharge": per_type_row(3, 2, 2, 0, 1),
            "waived_charge_violation": per_type_row(1, 0, 0, 0, 1),
            "weight_break_error+discount_error": per_type_row(1, 1, 0, 0, 0),
        },
    }
    assert list(r["per_type"]) == sorted(r["per_type"])       # the table reads in a fixed order
    json.dumps(r)                                             # and the report is plain data


def test_the_printed_scorecard_says_what_the_report_says(tmp_path, capsys):
    evaluate.print_report(score(tmp_path, HAND_KEYS, HAND_AUDITS))
    lines = capsys.readouterr().out.splitlines()
    rules = [l for l in lines if l and set(l) <= {"=", "-"}]
    assert len(rules) == 5 and len({len(l) for l in rules}) == 1
    body = [l for l in lines if l.startswith("  ")]
    assert body[:12] == [
        "  Precision (confident)      0.636",
        "  Recall (confident)         0.778",
        "  Recall (incl. deferred)    0.818",
        "  F1                         0.700",
        "  Dollar-recovery accuracy   0.497  ($186 / $374 overbilled)",
        "      held for review        $85      falsely claimed  $276",
        "  Undercharges (info only)   1 / 3 reported  (-$47, not netted against overbilling)",
        "  Diagnosis accuracy         0.857  (6 / 7 caught errors, right cause)",
        "  Two-discrepancy invoices   1 / 3 fully resolved",
        "  TP=7  FP=4  FN=2  deferred=2",
        "  False positives on decoy (valid-but-unusual) lines: 1",
        "  Review queue: 5 items = 2 planted errors + 2 decoys + 1 other",
    ]
    assert [l.split() for l in body[12:]] == [
        ["error", "type", "plant", "caught", "cause", "defer", "miss"],
        ["discount_error", "2", "1", "1", "1", "0"],
        ["duplicate_charge", "1", "0", "0", "1", "0"],
        ["fuel_surcharge_error", "2", "2", "2", "0", "0"],
        ["phantom_accessorial", "1", "1", "1", "0", "0"],
        ["rate_overcharge", "3", "2", "2", "0", "1"],
        ["waived_charge_violation", "1", "0", "0", "0", "1"],
        ["weight_break_error+discount_error", "1", "1", "0", "0", "0"],
        ["misdiagnosed", "INV-4", "L1:", "planted", "weight_break_error+discount_error,",
         "reported", "discount_error"],
    ]
    assert max(len(l) for l in body[12:20]) <= len(rules[0])  # the table sits inside its rules


@pytest.mark.parametrize("part, whole, want", [
    (7, 7, 1.0), (0, 7, 0.0), (1, 3, 0.333), (2, 3, 0.667), (7, 9, 0.778), (998, 1000, 0.998),
    (0, 0, 0.0),                    # nothing to score is not a perfect score
    (1999, 2000, 0.999),            # 0.9995: ordinary rounding prints, and gates, 1.000
    (2000, 2001, 0.999), (999_999, 1_000_000, 0.999),
])
def test_a_share_reads_one_only_when_it_is_every_one(part, whole, want):
    assert evaluate.share(part, whole) == want


def test_one_slip_in_two_thousand_is_not_a_perfect_score(tmp_path):
    # 2,001 planted errors: one never returned, one caught under the wrong cause,
    # and one claim on a line nothing was planted on. Rounded to three places each
    # ratio below is 1.000, which is exactly what the gate holds them to.
    keys = [key(f"INV-{n}", planted("L1", "rate_overcharge", 10.00)) for n in range(2001)]
    right = found("L1", "linehaul_overcharge", 10.00, "rate_overcharge")
    audits = [audit(f"INV-{n}", [right]) for n in range(2, 2001)]
    audits.append(audit("INV-1", [found("L1", "linehaul_overcharge", 10.00, "discount_error"),
                                  found("A9", "phantom_accessorial", 35.00)]))
    r = score(tmp_path, keys, audits)
    assert (r["true_positives"], r["false_positives"], r["false_negatives"]) == (2000, 1, 1)
    assert r["correctly_diagnosed"] == 1999
    assert (r["confident_precision"], r["confident_recall"], r["diagnosis_accuracy"],
            r["f1"], r["recall_incl_deferred"]) == (0.999,) * 5
    assert (r["dollars_recovered"], r["dollars_planted"]) == (20000.00, 20010.00)
    assert r["dollar_recovery_accuracy"] == 0.999


def test_nothing_to_score_is_all_zeros_not_a_division_error(tmp_path):
    r = score(tmp_path, [key("INV-1")], [audit("INV-1")])
    assert (r["confident_precision"], r["confident_recall"], r["recall_incl_deferred"], r["f1"],
            r["dollar_recovery_accuracy"], r["diagnosis_accuracy"]) == (0.0,) * 6
    assert r["review_queue"] == {"items": 0, "planted": 0, "decoys": 0, "other": 0, "precision": 0.0}
    assert r["per_type"] == {} and r["misdiagnoses"] == []


def test_blank_lines_in_the_files_are_not_records(tmp_path):
    keys, audits = tmp_path / "keys.jsonl", tmp_path / "audits.jsonl"
    keys.write_text("\n" + json.dumps(key("INV-1", planted("L1", "rate_overcharge", 10.00)))
                    + "\n\n   \n", encoding="utf-8")
    audits.write_text("\n" + json.dumps(audit("INV-1", [found(
        "L1", "linehaul_overcharge", 10.00, "rate_overcharge")])) + "\n\n", encoding="utf-8")
    r = evaluate.evaluate(str(keys), str(audits))
    assert (r["true_positives"], r["false_negatives"], r["dollars_recovered"]) == (1, 0, 10.00)


def test_printed_table_keeps_its_columns_with_a_long_type(tmp_path, capsys):
    long_type = "weight_break_error+fuel_surcharge_error"       # wider than the old fixed column
    r = score(tmp_path, [key("INV-1", planted("L1", long_type, 50.00)),
                         key("INV-2", planted("A1", "phantom_accessorial", 35.00))],
              [audit("INV-1", [found("L1", "linehaul_overcharge", 50.00, long_type)]),
               audit("INV-2", [found("A1", "phantom_accessorial", 35.00)])])
    evaluate.print_report(r)
    lines = capsys.readouterr().out.splitlines()
    table = [l for l in lines if l.startswith("  error type") or l.startswith("  " + long_type)
             or l.startswith("  phantom_accessorial")]
    assert len(table) == 3 and len({len(l) for l in table}) == 1
