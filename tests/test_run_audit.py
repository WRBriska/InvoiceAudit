"""The batch runner. One bad record must never cost the batch, and a record that
failed must never look like an invoice with nothing wrong on it."""

import csv
import json
import os

import pytest

import run_audit

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RATES = os.path.join(ROOT, "rate_table.json")


def with_phantom(invoice, invoice_id="T-2"):
    """The fixture invoice plus a $35.00 charge with no contractual basis."""
    inv = invoice(invoice_id=invoice_id)
    inv["lines"].append({"ref": "A1", "type": "accessorial", "code": "MISC",
                         "description": "Administrative fee", "units": 1, "amount": 35.00})
    return inv


def write_batch(tmp_path, *records):
    """A JSONL file; a str record is written verbatim (that is how to break one)."""
    path = tmp_path / "invoices.jsonl"
    path.write_text("".join((r if isinstance(r, str) else json.dumps(r)) + "\n"
                            for r in records), encoding="utf-8")
    return str(path)


def cli(tmp_path, invoices, *extra):
    return run_audit.main(["--invoices", invoices, "--out", str(tmp_path / "audits.jsonl"),
                           "--rates", RATES, *extra])


# ---- one record ----------------------------------------------------------- #

def test_invalid_json_becomes_a_review_item(rt):
    rec = run_audit.audit_record(rt, '{"invoice_id": "T-9", "lines": [', lineno=4)
    assert rec["findings"] == [] and rec["total_overbilled"] == 0.0
    assert rec["invoice_id"] == "(input line 4)"
    [held] = rec["review_queue"]
    assert held["type"] == "audit_error" and held["line_ref"] == "INVOICE"
    assert "Input record 4" in held["explanation"] and "not valid JSON" in held["explanation"]
    assert "reconciles" not in rec["summary"]


@pytest.mark.parametrize("text", ["[1, 2, 3]", '"INV-2026-00001"', "42", "null"])
def test_json_that_is_not_an_invoice_object(rt, text):
    rec = run_audit.audit_record(rt, text, lineno=1)
    assert [f["type"] for f in rec["review_queue"]] == ["audit_error"]
    assert "not a JSON object" in rec["error"]


def test_an_unforeseen_error_is_contained_and_keeps_its_invoice_id(rt, invoice, monkeypatch):
    def fell_over(rt, inv):
        raise RuntimeError("graph fell over")
    monkeypatch.setattr(run_audit, "run_one", fell_over)
    rec = run_audit.audit_record(rt, json.dumps(invoice()), lineno=2)
    assert rec["invoice_id"] == "T-1" and rec["customer_id"] == "GLOBEX-1002"
    assert "RuntimeError" in rec["error"] and "graph fell over" in rec["error"]
    assert [f["type"] for f in rec["review_queue"]] == ["audit_error"]


def test_ids_of_any_shape_come_back_printable(rt, invoice):
    rec = run_audit.audit_record(
        rt, json.dumps(invoice(invoice_id=["a", 1], customer_id={"id": 7})), lineno=1)
    assert rec["invoice_id"] == "['a', 1]" and rec["customer_id"] == "{'id': 7}"
    assert "error" not in rec                  # an odd id is not a failed audit...
    assert [f["type"] for f in rec["review_queue"]] == ["unverifiable_line"]   # ...no contract is
    json.dumps(rec)
    run_audit.summarize([rec])


@pytest.mark.parametrize("arrived, echoed", [
    (None, None), ("INV-1", "INV-1"), (1002, 1002), (True, "True"), (1.5, "1.5"),
    (["a", 1], "['a', 1]"), ({"id": 7}, "{'id': 7}"),
])
def test_an_id_is_echoed_as_it_arrived_or_as_its_text(arrived, echoed):
    got = run_audit._label(arrived)
    assert got == echoed and type(got) is type(echoed)     # 1002 stays a number; True does not pass for 1


def test_a_record_that_failed_claims_and_holds_no_dollars(rt):
    rec = run_audit.audit_record(rt, "{broken", lineno=3)
    [held] = rec["review_queue"]
    assert (held["charged"], held["expected"], held["dollar_impact"]) == (None, None, 0.0)
    assert held["confidence"] == "low"
    assert (rec["total_overbilled"], rec["review_total"]) == (0.0, 0.0)


# ---- a batch -------------------------------------------------------------- #

def test_batch_carries_on_past_a_bad_record(invoice, tmp_path):
    src = write_batch(tmp_path, invoice(), "{broken", "", with_phantom(invoice))
    out = tmp_path / "audits.jsonl"
    records = run_audit.audit_file(src, str(out), RATES)
    assert [r["invoice_id"] for r in records] == ["T-1", "(input line 2)", "T-2"]
    assert [json.loads(l)["invoice_id"] for l in out.read_text(encoding="utf-8").splitlines()] \
        == ["T-1", "(input line 2)", "T-2"]

    s = run_audit.summarize(records)
    assert (s["invoices"], s["errors"], s["invoices_flagged"]) == (2, 1, 1)
    assert s["total_overbilled"] == 35.00
    assert s["by_type"] == {"phantom_accessorial": {"count": 1, "dollars": 35.0}}
    assert s["by_customer"] == {"GLOBEX-1002": 35.0}
    assert (s["review_items"], s["review_by_type"]) == (1, {"audit_error": 1})


def test_summary_groups_linehaul_claims_by_cause_and_leaves_undercharges_out(rt, invoice):
    over = invoice()
    over["lines"][0]["amount"] = 599.75        # wrong break + no discount, +376.68
    under = invoice(invoice_id="T-3")
    under["lines"][0]["amount"] = 200.00       # informational, -23.07
    records = [run_audit.audit_record(rt, json.dumps(i), n) for n, i in enumerate((over, under), 1)]
    s = run_audit.summarize(records)
    assert s["by_type"] == {"weight_break_error+discount_error": {"count": 1, "dollars": 376.68}}
    assert s["total_overbilled"] == 376.68 and s["invoices_flagged"] == 1


def summary_record(customer, claims=(), held=()):
    """A hand-built audit record from (type, dollars) claims and held items."""
    return {"invoice_id": "T", "customer_id": customer,
            "findings": [{"type": t, "line_ref": "A1", "dollar_impact": d} for t, d in claims],
            "total_overbilled": round(sum(d for _, d in claims if d > 0), 2),
            "review_queue": [{"type": t, "line_ref": "A2", "dollar_impact": d} for t, d in held],
            "review_total": round(sum(d for _, d in held if d > 0), 2)}


def test_summary_counts_claims_under_a_dollar_and_lists_the_largest_first():
    s = run_audit.summarize([
        summary_record("ACME-1001", claims=[("accessorial_overcharge", 0.75)],
                       held=[("unverifiable_line", 0.0)]),
        summary_record("GLOBEX-1002", claims=[("phantom_accessorial", 35.00),
                                              ("unauthorized_accessorial", 95.00)],
                       held=[("duplicate_charge", 42.50)]),
        summary_record("ACME-1001", claims=[("linehaul_undercharge", -23.07)]),
    ])
    assert (s["invoices"], s["errors"], s["invoices_flagged"]) == (3, 0, 2)
    assert s["total_overbilled"] == 130.75
    assert list(s["by_type"].items()) == [
        ("unauthorized_accessorial", {"count": 1, "dollars": 95.0}),
        ("phantom_accessorial", {"count": 1, "dollars": 35.0}),
        ("accessorial_overcharge", {"count": 1, "dollars": 0.75})]
    assert list(s["by_customer"].items()) == [("GLOBEX-1002", 130.0), ("ACME-1001", 0.75)]
    assert (s["review_items"], s["review_total"]) == (2, 42.50)
    assert list(s["review_by_type"].items()) == [("duplicate_charge", 1), ("unverifiable_line", 1)]


def test_printed_summary_keeps_its_columns_with_a_long_cause(rt, invoice, capsys):
    inv = invoice()
    inv["lines"][0]["amount"] = 599.75
    bad = run_audit.audit_record(rt, "{broken", 2)
    run_audit.print_summary(run_audit.summarize([run_audit.audit_record(rt, json.dumps(inv), 1), bad]))
    out = capsys.readouterr().out
    lines = out.splitlines()
    assert "could NOT be audited     1 record(s)" in out
    row = next(l for l in lines if l.strip().startswith("weight_break_error+discount_error"))
    head = next(l for l in lines if "confident claims by cause" in l)
    assert len(row) == len(head)               # the long label did not push the numbers out
    # every table that has rows is printed, between rules no narrower than its rows
    assert any("confident claims by customer" in l for l in lines)
    assert any(l.split() == ["GLOBEX-1002", "376.68"] for l in lines)
    assert any("review queue by type" in l for l in lines)
    assert any(l.split() == ["audit_error", "1"] for l in lines)
    rules = [l for l in lines if l and set(l) <= {"=", "-"}]
    assert len(rules) == 6 and len({len(l) for l in rules}) == 1 and len(rules[0]) >= len(row)


def test_printed_summary_of_a_clean_batch_has_no_empty_tables(rt, invoice, capsys):
    run_audit.print_summary(run_audit.summarize([run_audit.audit_record(rt, json.dumps(invoice()), 1)]))
    out = capsys.readouterr().out
    assert "invoices audited         1" in out and "invoices with a claim    0" in out
    assert "confident overbilling    $0.00" in out
    assert "held for human review    0 item(s), up to $0.00" in out
    assert "could NOT be audited" not in out
    for table in ("claims by cause", "claims by customer", "review queue by type"):
        assert table not in out


# ---- the command line ------------------------------------------------------ #

def test_strict_mode_fails_the_run_when_a_record_could_not_be_audited(invoice, tmp_path, capsys):
    src = write_batch(tmp_path, invoice(), "{broken")
    assert cli(tmp_path, src, "--quiet") == 0
    assert cli(tmp_path, src, "--quiet", "--strict") == 1
    assert "could not be audited" in capsys.readouterr().err


def test_strict_mode_passes_a_batch_that_audited_cleanly(invoice, tmp_path):
    # a review item is not a failure: everything here WAS audited
    src = write_batch(tmp_path, invoice(), invoice(invoice_id="T-5", lane="NYC-MIA"))
    assert cli(tmp_path, src, "--quiet", "--strict") == 0


def test_quiet_drops_the_printed_summary_and_nothing_else(invoice, tmp_path, capsys):
    src = write_batch(tmp_path, with_phantom(invoice))
    assert cli(tmp_path, src) == 0
    loud = capsys.readouterr().out
    assert "audited 1 invoices" in loud and "AUDIT SUMMARY" in loud
    assert "confident overbilling    $35.00" in loud
    assert cli(tmp_path, src, "--quiet") == 0
    quiet = capsys.readouterr().out
    assert "audited 1 invoices" in quiet and "AUDIT SUMMARY" not in quiet


def test_csv_flag_writes_the_worksheet_and_says_how_many_rows(invoice, tmp_path, capsys):
    src = write_batch(tmp_path, with_phantom(invoice), "{broken")
    path = tmp_path / "findings.csv"
    assert cli(tmp_path, src, "--quiet", "--csv", str(path)) == 0
    assert "wrote 2 findings" in capsys.readouterr().out
    assert [(r["invoice_id"], r["status"], r["type"]) for r in read_csv(str(path))] == [
        ("T-2", "claim", "phantom_accessorial"), ("(input line 2)", "review", "audit_error")]


def test_missing_input_file_is_an_error_message_not_a_traceback(tmp_path, capsys):
    assert cli(tmp_path, str(tmp_path / "nope.jsonl")) == 2
    assert "cannot open" in capsys.readouterr().err


def test_unusable_rate_table_is_an_error_message_not_a_traceback(invoice, tmp_path, capsys):
    rates = tmp_path / "rates.json"
    rates.write_text('{"tariff": {}}', encoding="utf-8")
    code = run_audit.main(["--invoices", write_batch(tmp_path, invoice()),
                           "--out", str(tmp_path / "audits.jsonl"), "--rates", str(rates)])
    assert code == 2
    assert "not a usable rate table" in capsys.readouterr().err


# ---- the CSV worksheet ----------------------------------------------------- #

def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_worksheet_tells_claims_review_and_information_apart(rt, invoice, tmp_path):
    under = invoice(invoice_id="T-3")
    under["lines"][0]["amount"] = 200.00                              # 23.07 under contract
    held = invoice(invoice_id="T-4")
    held["lines"] += [{"ref": ref, "type": "accessorial", "code": "DETENTION", "units": 1,
                       "amount": 42.50} for ref in ("A1", "A2")]      # a repeat detention
    records = [run_audit.audit_record(rt, json.dumps(i), n)
               for n, i in enumerate((with_phantom(invoice), under, held), 1)]
    path = str(tmp_path / "findings.csv")
    assert run_audit.write_csv(records, path) == 3
    rows = read_csv(path)
    assert [(r["invoice_id"], r["line_ref"], r["status"], r["type"]) for r in rows] == [
        ("T-2", "A1", "claim", "phantom_accessorial"),
        ("T-3", "L1", "info", "linehaul_undercharge"),
        ("T-4", "A2", "review", "duplicate_charge")]
    assert rows[1]["cause"] == "unexplained" and rows[1]["dollar_impact"] == "-23.07"
    assert rows[0]["cause"] == "" and rows[0]["customer_id"] == "GLOBEX-1002"


def test_worksheet_marks_a_claim_of_under_a_dollar_as_a_claim(tmp_path):
    rec = summary_record("ACME-1001", claims=[("accessorial_overcharge", 0.75),
                                              ("linehaul_undercharge", -0.75)])
    path = str(tmp_path / "findings.csv")
    assert run_audit.write_csv([rec], path) == 2
    assert [(r["status"], r["type"], r["dollar_impact"]) for r in read_csv(path)] == [
        ("claim", "accessorial_overcharge", "0.75"), ("info", "linehaul_undercharge", "-0.75")]


def test_worksheet_cells_cannot_be_run_as_formulas(rt, invoice, tmp_path):
    # ids and refs are the carrier's text, and the file is made to be opened in a
    # spreadsheet, where a cell starting with = + - or @ is a formula
    inv = with_phantom(invoice, invoice_id='=HYPERLINK("http://example.invalid","INV-1")')
    inv["lines"][1]["ref"] = "@A1"
    path = str(tmp_path / "findings.csv")
    run_audit.write_csv([run_audit.audit_record(rt, json.dumps(inv), 1)], path)
    [row] = read_csv(path)
    assert row["invoice_id"] == "'" + inv["invoice_id"]
    assert row["line_ref"] == "'@A1"
    assert row["dollar_impact"] == "35.0"       # a number stays a number
