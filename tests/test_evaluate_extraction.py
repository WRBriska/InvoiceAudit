"""The extraction scorecard's own arithmetic, on a five-line set small enough to
count by hand. Offline the harness always reads 1.000, which says nothing about
whether it would notice a model that misreads — these tests supply the misreads."""

import json

import pytest

from invoice_audit import evaluate_extraction
from invoice_audit.llm_client import MockClient

# 2 linehaul lines + 3 accessorial lines
INVOICES = [
    {"invoice_id": "X-1", "customer_id": "ACME-1001", "lane": "DEN-LAX", "ship_date": "2026-05-14",
     "lines": [
         {"ref": "L1", "type": "linehaul", "stated_class": "class_85",
          "stated_weight_lb": 1450, "amount": 298.78},
         {"ref": "A1", "type": "accessorial", "code": "DETENTION", "units": 2,
          "description": "Detention (per 30 min)", "amount": 85.00},
     ]},
    {"invoice_id": "X-2", "customer_id": "GLOBEX-1002", "lane": "CHI-DEN", "ship_date": "2026-05-27",
     "lines": [
         {"ref": "L1", "type": "linehaul", "stated_class": "class_50",
          "stated_weight_lb": 620, "amount": 112.90},
         {"ref": "A1", "type": "accessorial", "code": "LIFTGATE", "units": 1,
          "description": "Liftgate service", "amount": 95.00},
         {"ref": "A2", "type": "accessorial", "code": "INSIDE", "units": 1,
          "description": "Inside delivery", "amount": 78.00},
     ]},
]


class ReadsNothing(MockClient):
    def extract_line(self, raw_text):
        return {}


class MisreadsWeight(MockClient):
    def extract_line(self, raw_text):
        out = super().extract_line(raw_text)
        if out.get("type") == "linehaul":
            out["stated_weight_lb"] += 1
        return out


class MisreadsAmount(MockClient):
    def extract_line(self, raw_text):
        out = super().extract_line(raw_text)
        out["amount"] = round(out["amount"] + 0.01, 2)
        return out


class CannotReadAccessorials(MockClient):
    def extract_line(self, raw_text):
        out = super().extract_line(raw_text)
        return out if out.get("type") == "linehaul" else {}


@pytest.fixture
def score(tmp_path, monkeypatch):
    path = tmp_path / "invoices.jsonl"
    path.write_text("\n".join(json.dumps(inv) for inv in INVOICES) + "\n", encoding="utf-8")

    def run(client, limit=None):
        monkeypatch.setattr(evaluate_extraction, "get_client", lambda: client)
        return evaluate_extraction.evaluate_extraction(str(path), limit=limit)
    return run


def test_a_faithful_reader_scores_one_on_every_count(score):
    r = score(MockClient())
    assert (r["client"], r["invoices"], r["lines"]) == ("MockClient", 2, 5)
    assert r["line_recall"] == 1.0 and r["line_full_accuracy"] == 1.0
    assert r["field_accuracy"] == {"amount": 1.0, "stated_class": 1.0,
                                   "stated_weight_lb": 1.0, "type": 1.0, "units": 1.0}
    # the report, and the table printed from it, list the fields in a fixed order
    assert list(r["field_accuracy"]) == ["amount", "stated_class", "stated_weight_lb",
                                         "type", "units"]


def test_a_reader_that_returns_nothing_scores_zero(score):
    # extract.py keeps each unread row as a stub so the charge reaches review;
    # a stub is not a recovered line and must not be scored as one
    r = score(ReadsNothing())
    assert r["client"] == "ReadsNothing"
    assert r["line_recall"] == 0.0 and r["line_full_accuracy"] == 0.0
    assert set(r["field_accuracy"].values()) == {0.0}
    assert set(r["field_accuracy"]) == {"amount", "stated_class", "stated_weight_lb", "type", "units"}


def test_one_misread_field_is_charged_to_that_field_and_to_the_whole_line(score):
    r = score(MisreadsWeight())
    assert r["line_recall"] == 1.0                    # every line came back...
    assert r["line_full_accuracy"] == 0.6             # ...but only the 3 accessorials whole
    assert r["field_accuracy"] == {"amount": 1.0, "stated_class": 1.0,
                                   "stated_weight_lb": 0.0, "type": 1.0, "units": 1.0}


def test_an_amount_one_cent_out_is_not_a_reading_at_all(score):
    # the amount is copied, never recomputed: there is no "close enough". A figure
    # that is not printed on the row is thrown out by the extractor before it can
    # be scored, so the line counts as unread, not as read wrongly.
    r = score(MisreadsAmount())
    assert r["line_recall"] == 0.0 and r["line_full_accuracy"] == 0.0
    assert set(r["field_accuracy"].values()) == {0.0}


def test_unrecovered_lines_count_against_every_field_they_carry(score):
    r = score(CannotReadAccessorials())
    assert r["line_recall"] == 0.4 and r["line_full_accuracy"] == 0.4      # 2 of 5
    assert r["field_accuracy"] == {"amount": 0.4, "type": 0.4,             # asked of all 5
                                   "stated_class": 1.0, "stated_weight_lb": 1.0,  # of the 2 linehauls
                                   "units": 0.0}                           # of the 3 accessorials


class MisreadsOneAmount(MockClient):
    def extract_line(self, raw_text):
        out = super().extract_line(raw_text)
        if out.get("ref") == "A7":
            out["amount"] = round(out["amount"] + 0.01, 2)
        return out


def test_one_misread_line_in_two_thousand_is_not_a_perfect_score(tmp_path, monkeypatch):
    # 2,000 of 2,001 is 0.9995. The offline gate holds this score to exactly 1.0,
    # so it must not round up to it.
    invoice = {"invoice_id": "X-9", "customer_id": "ACME-1001", "lane": "DEN-LAX",
               "ship_date": "2026-05-14",
               "lines": [{"ref": f"A{n}", "type": "accessorial", "code": "INSIDE", "units": 1,
                          "description": "Inside delivery", "amount": 78.00}
                         for n in range(1, 2002)]}
    path = tmp_path / "big.jsonl"
    path.write_text(json.dumps(invoice) + "\n", encoding="utf-8")
    monkeypatch.setattr(evaluate_extraction, "get_client", lambda: MisreadsOneAmount())
    r = evaluate_extraction.evaluate_extraction(str(path))
    assert (r["lines"], r["line_recall"], r["line_full_accuracy"]) == (2001, 0.999, 0.999)
    assert r["field_accuracy"] == {"amount": 0.999, "type": 0.999, "units": 0.999}


def test_an_accessorial_with_no_unit_count_is_one_unit(tmp_path, monkeypatch):
    # the engine reads a missing count as one unit; so must the answer it is scored against
    invoice = {"invoice_id": "X-3", "customer_id": "GLOBEX-1002", "lane": "CHI-DEN",
               "ship_date": "2026-05-27",
               "lines": [{"ref": "A1", "type": "accessorial", "code": "LIFTGATE",
                          "description": "Liftgate service", "amount": 95.00}]}
    path = tmp_path / "one.jsonl"
    path.write_text(json.dumps(invoice) + "\n", encoding="utf-8")
    monkeypatch.setattr(evaluate_extraction, "get_client", lambda: MockClient())
    r = evaluate_extraction.evaluate_extraction(str(path))
    assert r["line_full_accuracy"] == 1.0 and r["field_accuracy"]["units"] == 1.0


def test_limit_scores_only_the_first_invoices(score):
    r = score(MockClient(), limit=1)
    assert (r["invoices"], r["lines"]) == (1, 2)


def test_an_empty_set_reports_zeros_instead_of_dividing_by_zero(tmp_path, monkeypatch):
    path = tmp_path / "none.jsonl"
    path.write_text("\n", encoding="utf-8")
    monkeypatch.setattr(evaluate_extraction, "get_client", lambda: MockClient())
    r = evaluate_extraction.evaluate_extraction(str(path))
    assert (r["invoices"], r["lines"]) == (0, 0)
    assert r["line_recall"] == 0.0 and r["line_full_accuracy"] == 0.0
    assert r["field_accuracy"] == {}
