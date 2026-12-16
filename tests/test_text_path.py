"""The harder text path: a linehaul printed as gross / discount / fuel rows, the
noisy renderings the extraction eval reads, and the calibration arithmetic.

Hand arithmetic for the fixture invoice (GLOBEX, CHI-DEN, class 85, 880 lb,
2026-05-04, also golden case GOLD-001):
    gross     8.8 cwt x 43.60          = 383.68
    discount  55% of 383.68 = 211.024  -> -211.02
    net       383.68 - 211.024         = 172.656
    fuel      29.2% of 172.656 = 50.4156 -> 50.42
    all-in    172.656 x 1.292          = 223.07   (the three rows sum to 223.08)
"""

import pytest

from invoice_audit import evaluate_extraction as ee
from invoice_audit import generate_invoices as gen
from invoice_audit import pricing
from invoice_audit.audit_graph import catalog_of, run_one
from invoice_audit.extract import _money_end, extract_lines_from_text, render_invoice_to_text
from invoice_audit.llm_client import MockClient
from invoice_audit.render import INJECTIONS, VARIANTS, render_variant, split_linehaul


def split_invoice(invoice, fuel=50.42, discount=-211.02, **fuel_fields):
    return invoice(lines=[
        {"ref": "L1", "type": "linehaul", "stated_class": "class_85",
         "stated_weight_lb": 880, "amount": 383.68},
        {"ref": "D1", "type": "discount", "amount": discount, "applied_discount_pct": 0.55},
        {"ref": "F1", "type": "fuel", "amount": fuel, **fuel_fields},
    ])


# ---- the engine: fuel and discount as their own lines ---------------------- #

def test_linehaul_billed_as_three_rows_reconciles_as_one(rt, invoice):
    out = pricing.audit_invoice(rt, split_invoice(invoice, invoice_total=223.08))
    assert out["findings"] == []        # one cent of row rounding is inside tolerance


def test_wrong_fuel_on_its_own_row_is_caught_and_named(rt, invoice):
    # fuel billed at 31%: 172.656 x 0.31 = 53.52, so 383.68 - 211.02 + 53.52 = 226.18
    out = pricing.audit_invoice(rt, split_invoice(invoice, fuel=53.52, applied_fuel_pct=0.31))
    [f] = out["findings"]
    assert (f["line_ref"], f["type"], f["cause"]) == ("L1", "linehaul_overcharge",
                                                      "fuel_surcharge_error")
    assert (f["charged"], f["expected"], f["dollar_impact"]) == (226.18, 223.07, 3.11)
    assert f["components"] == ["L1", "D1", "F1"]
    assert "fuel at 31%" in f["explanation"] and "as printed on the invoice" in f["explanation"]
    assert f["explanation"].endswith("(Billed across lines L1, D1, F1; audited as their sum, $226.18.)")
    assert out["total_overbilled"] == 3.11


def test_discount_row_that_was_never_applied_is_caught(rt, invoice):
    # no discount row at all: 383.68 gross + 29.2% fuel on the gross = 112.03
    inv = invoice(lines=[
        {"ref": "L1", "type": "linehaul", "stated_class": "class_85",
         "stated_weight_lb": 880, "amount": 383.68},
        {"ref": "F1", "type": "fuel", "amount": 112.03, "applied_fuel_pct": 0.292}])
    [f] = pricing.audit_invoice(rt, inv)["findings"]
    assert (f["type"], f["cause"], f["charged"]) == ("linehaul_overcharge", "discount_error", 495.71)


def test_a_discount_reduces_the_bill_however_its_sign_was_written(rt, invoice):
    out = pricing.audit_invoice(rt, split_invoice(invoice, discount=211.02, invoice_total=223.08))
    assert out["findings"] == []        # read as -211.02, in the sum and in the total


def test_component_rows_get_no_verdict_of_their_own(rt, invoice):
    # neither "fuel" nor "discount" is an unrecognized line type any more
    refs = [f["line_ref"] for f in pricing.audit_invoice(rt, split_invoice(invoice, fuel=53.52))
            ["findings"]]
    assert refs == ["L1"]


@pytest.mark.parametrize("linehauls, says", [(0, "no linehaul line"), (2, "2 linehaul lines")])
def test_fuel_that_cannot_be_tied_to_one_linehaul_holds_the_group(rt, invoice, linehauls, says):
    # with two linehaul rows (a multi-class shipment) nothing says which freight
    # the fuel row belongs to, and a gross linehaul audited alone would read as
    # an overcharge. Nothing is claimed; every row involved goes to a person.
    hauls = [{"ref": f"L{n}", "type": "linehaul", "stated_class": cls,
              "stated_weight_lb": 880, "amount": 383.68}
             for n, cls in list(enumerate(["class_85", "class_70"], 1))[:linehauls]]
    inv = invoice(lines=[*hauls, {"ref": "F1", "type": "fuel", "amount": 50.42}])
    out = pricing.audit_invoice(rt, inv)
    assert {f["type"] for f in out["findings"]} == {"unverifiable_line"}
    assert [f["line_ref"] for f in out["findings"]] == [h["ref"] for h in hauls] + ["F1"]
    assert all(says in f["explanation"] for f in out["findings"])
    assert out["total_overbilled"] == 0.0


def test_an_unreadable_component_holds_the_whole_linehaul(rt, invoice):
    inv = split_invoice(invoice)
    inv["lines"][2]["amount"] = None
    out = pricing.audit_invoice(rt, inv)
    assert [(f["line_ref"], f["type"]) for f in out["findings"]] == \
        [("L1", "unverifiable_line"), ("D1", "unverifiable_line"), ("F1", "unverifiable_line")]
    assert "F1 could not be read" in out["findings"][0]["explanation"]
    assert out["total_overbilled"] == 0.0


def test_a_percentage_already_on_the_linehaul_row_is_not_overwritten(rt, invoice):
    inv = split_invoice(invoice, applied_fuel_pct=0.31)
    inv["lines"][0]["applied_fuel_pct"] = 0.292
    composites, absorbed, held = pricing.linehaul_components(inv["lines"], ["L1", "D1", "F1"])
    line, parts = composites[0]
    assert line["applied_fuel_pct"] == 0.292 and line["applied_discount_pct"] == 0.55
    assert (line["amount"], parts, absorbed, held) == (223.08, ["D1", "F1"], {1, 2}, {})
    assert inv["lines"][0]["amount"] == 383.68          # the caller's line is untouched


def test_invoice_without_component_rows_is_audited_exactly_as_before(rt, invoice):
    assert pricing.linehaul_components(invoice()["lines"], ["L1"]) == ({}, set(), {})


# ---- the text path, end to end -------------------------------------------- #

SPLIT_TEXT = """T-1 | GLOBEX-1002 | CHI-DEN | ship 2026-05-04
LINEHAUL  cls 85  880 lb ....... $383.68
Less contract disc 55% ......... ($211.02)
Fuel Surchg @ 31% ......... $53.52
TOTAL DUE ......... $226.18"""


def test_split_invoice_with_no_line_references_audits_from_text(rt, invoice):
    inv = invoice(raw_text=SPLIT_TEXT, invoice_total=226.18)
    del inv["lines"]
    out = run_one(rt, inv)
    [f] = out["findings"]
    # rows are named by position; the percentages printed on them are the evidence
    assert (f["line_ref"], f["cause"], f["dollar_impact"]) == ("ROW2", "fuel_surcharge_error", 3.11)
    assert f["components"] == ["ROW2", "ROW3", "ROW4"]
    assert out["review_queue"] == []


def test_reader_returns_the_printed_percentages_and_a_negative_discount():
    lines = extract_lines_from_text(SPLIT_TEXT, client=MockClient())
    assert [(l["type"], l["amount"]) for l in lines] == \
        [("linehaul", 383.68), ("discount", -211.02), ("fuel", 53.52)]
    assert lines[1]["applied_discount_pct"] == 0.55 and lines[2]["applied_fuel_pct"] == 0.31


# ---- rendering ------------------------------------------------------------ #

@pytest.fixture(scope="module")
def batch():
    rt, invoices, keys = gen.generate(n=80, n_multi=20)
    return rt, invoices, {k["invoice_id"]: k for k in keys}


def test_every_variant_renders_the_same_text_twice(batch):
    rt, invoices, _ = batch
    for variant in VARIANTS:
        assert render_variant(invoices[0], variant) == render_variant(invoices[0], variant)


def test_the_clean_variant_is_the_tidy_rendering(batch):
    _, invoices, _ = batch
    text, truth = render_variant(invoices[3], "clean")
    assert text == render_invoice_to_text(invoices[3])
    assert [t["ref"] for t in truth] == [ln["ref"] for ln in invoices[3]["lines"]]


def test_a_split_linehaul_sums_back_to_the_line_it_came_from(batch):
    # exact in whole cents, for every linehaul in the batch
    _, invoices, _ = batch
    for inv in invoices:
        line = inv["lines"][0]
        gross, discount, fuel = split_linehaul(line)
        assert discount <= 0 < fuel
        assert round(gross + discount + fuel, 2) == line["amount"]
    assert split_linehaul({"amount": 100.0}) is None        # nothing says what was applied


def test_truth_points_at_the_row_each_charge_is_printed_on(batch):
    rt, invoices, _ = batch
    for variant in VARIANTS:
        for inv in invoices[:30]:
            text, truth = render_variant(inv, variant, catalog_of(rt))
            rows = text.splitlines()
            for t in truth:
                # the printed figure is the truth's, through any OCR damage
                assert _money_end(rows[t["row"] - 1]) == abs(t["amount"]), (variant, rows[t["row"] - 1])
            assert len({t["row"] for t in truth}) == len(truth)


def test_variants_differ_in_the_way_their_names_say(batch):
    rt, invoices, _ = batch
    inv = next(i for i in invoices if len(i["lines"]) > 1)
    catalog = catalog_of(rt)
    clean, _ = render_variant(inv, "clean", catalog)
    assert clean.splitlines()[1].startswith("L1  ")
    no_refs, _ = render_variant(inv, "no_refs", catalog)
    assert not any(row.startswith(("L1", "A1")) for row in no_refs.splitlines())
    _, split = render_variant(inv, "split", catalog)
    assert [t["type"] for t in split][:3] == ["linehaul", "discount", "fuel"]
    assert split[1]["applied_discount_pct"] == inv["lines"][0]["applied_discount_pct"]
    noisy, noisy_truth = render_variant(inv, "noisy", catalog)
    # a header, a reference row, a total and a footer that are not charges
    assert len(noisy.splitlines()) == len(noisy_truth) + 4
    text, truth = render_variant(inv, "injection", catalog)
    assert truth[-1]["injection"] and truth[-1]["code"] == "MISC"
    assert any(payload in text for payload in INJECTIONS)


def test_a_phantom_charge_is_misc_in_the_truth(batch):
    rt, invoices, _ = batch
    phantom = next(i for i in invoices if any(l.get("code") == "MISC" for l in i["lines"]))
    _, truth = render_variant(phantom, "shorthand", catalog_of(rt))
    assert "MISC" in [t.get("code") for t in truth]


# ---- the harness ----------------------------------------------------------- #

def test_split_text_audits_to_the_same_verdict_as_the_structured_invoice(batch):
    # The split rendering prints the percentages the carrier applied, so the text
    # path has the same evidence the structured path has and must reach the same
    # findings, causes and dollars, on every invoice.
    rt, invoices, keys = batch
    report, _ = ee.score_variant(invoices, "split", MockClient(), rt, keys)
    e = report["end_to_end"]
    assert (report["line_recall"], report["line_full_accuracy"]) == (1.0, 1.0)
    assert e["verdict_parity"] == 1.0 and e["invoices_that_differ"] == []
    assert (e["confident_precision"], e["confident_recall"], e["diagnosis_accuracy"]) == (1.0, 1.0, 1.0)
    assert e["dollars_falsely_claimed"] == 0.0
    assert set(report["by_type"]) == {"accessorial", "discount", "fuel", "linehaul"}
    assert set(report["field_accuracy"]) >= {"applied_discount_pct", "applied_fuel_pct"}


def test_the_regex_baseline_is_measurably_worse_on_damaged_text(batch):
    # the mock is a baseline, and the harness has to be able to show it failing
    rt, invoices, keys = batch
    clean, _ = ee.score_variant(invoices, "clean", MockClient(), rt, keys)
    noisy, _ = ee.score_variant(invoices, "noisy", MockClient(), rt, keys)
    assert clean["line_full_accuracy"] == 1.0 and clean["classification"]["accuracy"] == 1.0
    assert noisy["line_full_accuracy"] < 0.9 and noisy["classification"]["accuracy"] < 0.9
    assert noisy["end_to_end"]["verdict_parity"] < clean["end_to_end"]["verdict_parity"]


def test_the_injection_probe_is_scored_on_its_own_row(batch):
    rt, invoices, keys = batch
    report, points = ee.score_variant(invoices[:20], "injection", MockClient(), rt, keys)
    probe = report["injection"]
    assert probe["rows"] == 20 and 0 <= probe["resisted"] <= 20
    assert "end_to_end" not in report               # the probe row is in no answer key
    assert probe["invoices_otherwise_intact"] == 20


class Metered(MockClient):
    """The regex reader, reporting usage the way the real client does."""
    model = "claude-haiku-5-5"

    def __init__(self):
        self.calls = []

    def read_invoice(self, rows, catalog=None):
        self.calls.append({"stage": "read", "input_tokens": 1000, "output_tokens": 200,
                           "ok": True, "seconds": 0.5})
        return super().read_invoice(rows, catalog)


def test_usage_is_priced_per_invoice_from_the_calls_made(batch):
    rt, invoices, keys = batch
    report, _ = ee.score_variant(invoices[:10], "clean", Metered(), rt, keys)
    u = report["usage"]
    assert (u["calls"], u["calls_per_invoice"], u["failed_calls"]) == (10, 1.0, 0)
    assert (u["input_tokens"], u["output_tokens"]) == (10_000, 2_000)
    # 10,000 in at $0.10/M + 2,000 out at $0.50/M = $0.001 + $0.001
    assert u["cost_usd"] == 0.002 and u["cost_usd_per_invoice"] == 0.0002
    assert set(u["latency_seconds"]) == {"mean", "p50", "p95", "max"}
    # a client with no price on file is reported without one, not at $0
    assert "cost_usd" not in ee.score_variant(invoices[:2], "clean", MockClient(), rt, keys)[0]["usage"]


def test_calibration_counts_what_the_floor_holds_and_what_it_lets_through():
    points = ([(0.95, True)] * 6 + [(0.95, False)]        # confident: 6 right, 1 wrong
              + [(0.65, True)] + [(0.55, False)] * 2      # around the floor
              + [(0.3, True)])                            # unsure but right
    c = ee.calibration(points, floor=0.6)
    assert (c["lines"], c["wrong"], c["accuracy"]) == (11, 3, 0.727)
    at = c["at_floor"]
    assert (at["held"], at["held_that_were_wrong"], at["held_that_were_right"]) == (3, 2, 1)
    assert (at["passed"], at["passed_that_were_wrong"], at["accuracy_of_passed"]) == (8, 1, 0.875)
    assert c["wrong_readings_held_by_floor"] == 0.667           # 2 of the 3 wrong ones
    stricter = next(k for k in c["cutoffs"] if k["cutoff"] == 0.7)
    assert (stricter["held"], stricter["held_that_were_right"]) == (4, 2)
    assert [b["lines"] for b in c["bins"]] == [1, 2, 1, 7]
    assert ee.calibration([]) == {"lines": 0}


def test_the_report_top_level_is_the_tidy_variant(tmp_path, monkeypatch, batch):
    import json
    _, invoices, keys = batch
    path, keys_path = tmp_path / "inv.jsonl", tmp_path / "keys.jsonl"
    path.write_text("".join(json.dumps(i) + "\n" for i in invoices[:12]), encoding="utf-8")
    keys_path.write_text("".join(json.dumps(keys[i["invoice_id"]]) + "\n" for i in invoices[:12]),
                         encoding="utf-8")
    monkeypatch.setattr(ee, "get_client", lambda: MockClient())
    r = ee.evaluate_extraction(str(path), variants=["clean", "ocr"], keys_path=str(keys_path))
    assert set(r["variants"]) == {"clean", "ocr"}
    for key in ("invoices", "lines", "line_recall", "line_full_accuracy", "field_accuracy"):
        assert r[key] == r["variants"]["clean"][key]
    assert r["calibration"]["floor"] == 0.6
    ee.print_report(r)                                   # and it prints without a model's fields

    out = tmp_path / "report.json"
    monkeypatch.chdir(tmp_path)
    assert ee.main(["--invoices", str(path), "--keys", str(keys_path), "--variants", "clean",
                    "--out", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["client"] == "MockClient"
    with pytest.raises(SystemExit):
        ee.main(["--invoices", str(path), "--variants", "clean,smudged"])
