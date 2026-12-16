"""Graph-level tests: triage, the classification boundary, the summary, the text
path, and what happens when the language model fails."""

import copy

import pytest

from invoice_audit import llm_client
from invoice_audit.audit_graph import run_one
from invoice_audit.extract import (
    _to_number,
    build_invoice_from_text,
    extract_lines_from_text,
    render_invoice_to_text,
)
from invoice_audit.llm_client import UNCLASSIFIED, MockClient


def use_client(monkeypatch, client):
    monkeypatch.setattr("invoice_audit.audit_graph.get_client", lambda: client)
    monkeypatch.setattr("invoice_audit.extract.get_client", lambda: client)


def detention(ref, amount=42.50, units=1):
    return {"ref": ref, "type": "accessorial", "code": "DETENTION", "units": units,
            "amount": amount}


def described(ref, description, amount):
    """An accessorial line that arrives as words, with no code yet."""
    return {"ref": ref, "type": "accessorial", "description": description, "units": 1,
            "amount": amount}


# ---- triage --------------------------------------------------------------- #

def test_confident_finding_is_claimed(rt, invoice):
    inv = invoice()
    inv["lines"].append({"ref": "A1", "type": "accessorial", "code": "LIFTGATE",
                         "units": 1, "amount": 95.00})
    out = run_one(rt, inv)
    assert [f["type"] for f in out["findings"]] == ["unauthorized_accessorial"]
    assert out["total_overbilled"] == 95.00
    assert out["review_queue"] == [] and out["review_total"] == 0.0


def test_duplicate_goes_to_review_with_its_dollars_held_back(rt, invoice):
    inv = invoice()
    inv["lines"] += [detention("A1"), detention("A2")]
    out = run_one(rt, inv)
    assert out["findings"] == [] and out["total_overbilled"] == 0.0
    assert [f["line_ref"] for f in out["review_queue"]] == ["A2"]
    assert out["review_total"] == 42.50


def test_repeat_line_carrying_the_same_ref_is_still_seen(rt, invoice):
    inv = invoice()
    inv["lines"] += [detention("A1"), detention("A1")]
    out = run_one(rt, inv)
    assert [(f["line_ref"], f["type"]) for f in out["review_queue"]] == \
        [("A1#2", "duplicate_charge")]


def test_unverifiable_line_does_not_stop_the_rest_of_the_invoice(rt, invoice):
    inv = invoice()
    del inv["lines"][0]["stated_class"]
    inv["lines"].append({"ref": "A1", "type": "accessorial", "code": "MISC",
                         "description": "Administrative fee", "units": 1, "amount": 35.00})
    out = run_one(rt, inv)
    assert [f["type"] for f in out["findings"]] == ["phantom_accessorial"]
    assert [f["type"] for f in out["review_queue"]] == ["unverifiable_line"]


def test_invoice_with_no_lines_and_no_text_goes_to_review(rt):
    out = run_one(rt, {"invoice_id": "X-1"})
    assert out["findings"] == [] and out["total_overbilled"] == 0.0
    assert [f["type"] for f in out["review_queue"]] == ["unverifiable_invoice"]
    assert "reconciles" not in out["summary"]


def test_something_that_is_not_an_invoice_is_refused(rt):
    with pytest.raises(TypeError):
        run_one(rt, "INV-2026-00001")


def test_the_callers_invoice_is_left_exactly_as_it_was(rt, invoice):
    # the pipeline writes refs and normalized codes onto lines: its own copy's
    inv = invoice()
    inv["lines"] += [described("A1", "lift-gate svc", 95.00), detention("A1")]
    before = copy.deepcopy(inv)
    run_one(rt, inv)
    assert inv == before
    text = text_invoice(invoice)
    before = copy.deepcopy(text)
    run_one(rt, text)
    assert text == before


# ---- classification boundary ---------------------------------------------- #

class ExplodingClient(MockClient):
    """Fails the test if the pipeline asks the model to classify anything."""
    def normalize_line(self, description, raw_code=None, catalog=None):
        raise AssertionError("LLM consulted for a line it had no business reading")


def test_catalog_coded_line_never_reaches_the_llm(rt, invoice, monkeypatch):
    use_client(monkeypatch, ExplodingClient())
    inv = invoice()
    inv["lines"].append({"ref": "A1", "type": "accessorial", "code": "DETENTION",
                         "description": "anything at all", "units": 2, "amount": 85.00})
    assert run_one(rt, inv)["findings"] == []


def test_line_with_nothing_to_read_never_reaches_the_llm(rt, invoice, monkeypatch):
    use_client(monkeypatch, ExplodingClient())
    inv = invoice()
    inv["lines"].append({"ref": "A1", "type": "accessorial", "units": 1, "amount": 50.00})
    out = run_one(rt, inv)
    assert out["findings"] == []
    assert [(f["line_ref"], f["type"]) for f in out["review_queue"]] == \
        [("A1", "unverifiable_line")]


class FailingClient(MockClient):
    """A model whose classification call always fails."""
    def normalize_line(self, description, raw_code=None, catalog=None):
        return UNCLASSIFIED, 0.0


def test_classification_failure_is_reviewed_not_asserted_as_phantom(rt, invoice, monkeypatch):
    # A legitimate liftgate line whose description the model failed to classify
    # must NOT become a confident "phantom accessorial" claim.
    use_client(monkeypatch, FailingClient())
    inv = invoice()
    inv["dest"]["dock"] = False
    inv["lines"].append(described("A1", "Lift-gate svc", 95.00))
    out = run_one(rt, inv)
    assert out["findings"] == [] and out["total_overbilled"] == 0.0
    assert [f["line_ref"] for f in out["review_queue"]] == ["A1"]
    held = out["review_queue"][0]
    # ...and the reviewer is told what actually happened, not that a code named
    # "UNCLASSIFIED" has no contractual basis.
    assert held["type"] == "unverifiable_line"
    assert "could not be classified" in held["explanation"]
    assert UNCLASSIFIED not in held["explanation"]


def test_genuinely_unmapped_description_is_a_confident_phantom(rt, invoice):
    inv = invoice()
    inv["lines"].append(described("A1", "Administrative fee", 35.00))
    out = run_one(rt, inv)
    assert [f["type"] for f in out["findings"]] == ["phantom_accessorial"]
    assert out["total_overbilled"] == 35.00


class MatchesNothing(MockClient):
    """A model that reads a line as matching no catalog code, with a given confidence."""
    def __init__(self, confidence):
        self.confidence = confidence

    def normalize_line(self, description, raw_code=None, catalog=None):
        return "MISC", self.confidence


def test_phantom_the_model_is_sure_of_is_claimed(rt, invoice, monkeypatch):
    use_client(monkeypatch, MatchesNothing(0.95))
    inv = invoice()
    inv["lines"].append(described("A1", "Paperwork handling", 35.00))
    out = run_one(rt, inv)
    assert [(f["line_ref"], f["type"]) for f in out["findings"]] == [("A1", "phantom_accessorial")]
    assert out["review_queue"] == []


def test_phantom_the_model_is_unsure_of_is_held_not_claimed(rt, invoice, monkeypatch):
    # "I think this matches nothing, 30% sure" is not grounds for a dollar claim
    use_client(monkeypatch, MatchesNothing(0.3))
    inv = invoice()
    inv["lines"].append(described("A1", "LG/RES combo", 35.00))
    out = run_one(rt, inv)
    assert out["findings"] == [] and out["total_overbilled"] == 0.0
    assert [(f["line_ref"], f["type"]) for f in out["review_queue"]] == \
        [("A1", "phantom_accessorial")]
    assert out["review_total"] == 35.00


def test_free_text_alias_maps_to_catalog_code(rt, invoice):
    inv = invoice()
    inv["dest"]["dock"] = False
    inv["lines"].append(described("A1", "lift-gate svc", 95.00))
    assert run_one(rt, inv)["findings"] == []     # valid: destination has no dock


class ShakyClient(MockClient):
    """A model that picks a catalog code but is not sure of it."""
    def normalize_line(self, description, raw_code=None, catalog=None):
        return "DETENTION", 0.3


def test_shaky_classification_that_draws_a_finding_is_held_not_claimed(rt, invoice, monkeypatch):
    # read (shakily) as one detention unit = 42.50; billed 95.00
    use_client(monkeypatch, ShakyClient())
    inv = invoice()
    inv["lines"].append(described("A1", "waiting chg", 95.00))
    out = run_one(rt, inv)
    assert out["findings"] == [] and out["total_overbilled"] == 0.0
    assert [(f["line_ref"], f["type"]) for f in out["review_queue"]] == \
        [("A1", "accessorial_overcharge")]
    assert out["review_total"] == 52.50


def test_shaky_classification_that_audits_clean_is_still_reviewed(rt, invoice, monkeypatch):
    # The same shaky read, billed at exactly what that code would cost. "Clean"
    # here only means clean IF the guess was right, so it is not passed in silence.
    use_client(monkeypatch, ShakyClient())
    inv = invoice()
    inv["lines"].append(described("A1", "waiting chg", 42.50))
    out = run_one(rt, inv)
    assert out["findings"] == []
    assert len(out["review_queue"]) == 1
    held = out["review_queue"][0]
    assert (held["line_ref"], held["type"]) == ("A1", "unconfirmed_classification")
    assert held["charged"] == 42.50 and held["dollar_impact"] == 0.0
    assert "DETENTION" in held["explanation"] and "0.30" in held["explanation"]
    assert "reconciles to contract" not in out["summary"]


@pytest.mark.parametrize("confidence", [None, float("nan"), "0.9", 7, -1, True])
def test_confidence_that_is_not_a_probability_clears_no_floor(rt, invoice, monkeypatch, confidence):
    # NaN compares false with everything, so an unguarded "nan < floor" would
    # wave the line through as trusted
    class OddClient(MockClient):
        def normalize_line(self, description, raw_code=None, catalog=None):
            return "DETENTION", confidence

    use_client(monkeypatch, OddClient())
    inv = invoice()
    inv["lines"].append(described("A1", "waiting chg", 42.50))
    out = run_one(rt, inv)
    assert [(f["line_ref"], f["type"]) for f in out["review_queue"]] == \
        [("A1", "unconfirmed_classification")]


@pytest.mark.parametrize("confidence, trusted", [
    (1.0, True),      # a model that is certain says exactly 1.0
    (1, True),
    (0.6, True),      # the floor itself is trusted; only BELOW it is not
    (0.59, False),
    (0.0, False),
])
def test_where_the_confidence_floor_sits(rt, invoice, monkeypatch, confidence, trusted):
    class Reads(MockClient):
        def normalize_line(self, description, raw_code=None, catalog=None):
            return "DETENTION", confidence

    use_client(monkeypatch, Reads())
    inv = invoice()
    inv["lines"].append(described("A1", "waiting chg", 95.00))      # one unit is 42.50
    out = run_one(rt, inv)
    claimed = [(f["line_ref"], f["type"]) for f in out["findings"]]
    held = [(f["line_ref"], f["type"]) for f in out["review_queue"]]
    found = [("A1", "accessorial_overcharge")]
    assert (claimed, held) == ((found, []) if trusted else ([], found))


def test_classification_exactly_at_the_floor_that_audits_clean_is_trusted(rt, invoice, monkeypatch):
    class AtTheFloor(MockClient):
        def normalize_line(self, description, raw_code=None, catalog=None):
            return "DETENTION", 0.6

    use_client(monkeypatch, AtTheFloor())
    inv = invoice()
    inv["lines"].append(described("A1", "waiting chg", 42.50))
    out = run_one(rt, inv)
    assert out["findings"] == [] and out["review_queue"] == []


def test_held_shaky_line_reports_its_charge_in_whole_cents(rt, invoice, monkeypatch):
    use_client(monkeypatch, ShakyClient())
    inv = invoice()
    inv["lines"].append(described("A1", "waiting chg", 42.504))     # within tolerance of 42.50
    assert run_one(rt, inv)["review_queue"][0]["charged"] == 42.5


# ---- what the classifier is asked, and when --------------------------------- #

class Recording(MockClient):
    """Notes every classification request, then answers as the mock would."""
    def __init__(self):
        self.asked = []

    def normalize_line(self, description, raw_code=None, catalog=None):
        self.asked.append((description, raw_code, catalog))
        return super().normalize_line(description, raw_code, catalog)


def test_classifier_gets_the_words_the_carriers_code_and_exactly_the_catalog(rt, invoice, monkeypatch):
    client = Recording()
    use_client(monkeypatch, client)
    assert "_note" in rt["accessorials"]         # a comment key, not an accessorial
    inv = invoice()
    inv["lines"].append({"ref": "A1", "type": "accessorial", "code": "ADMIN",
                         "description": "Administrative fee", "units": 1, "amount": 35.00})
    out = run_one(rt, inv)
    assert client.asked == [("Administrative fee", "ADMIN",
                             ["DETENTION", "INSIDE", "LIFTGATE", "LIMITED", "REDELIVERY",
                              "RESIDENTIAL"])]
    # ...and the phantom is reported under the carrier's own code
    assert out["findings"][0]["explanation"] == "ADMIN does not map to any contracted accessorial."


def test_only_accessorial_lines_that_were_read_go_to_the_classifier(rt, invoice, monkeypatch):
    # A linehaul's description is not an accessorial to be named, and a row the
    # extractor could not read has nothing for the classifier to name.
    client = Recording()
    use_client(monkeypatch, client)
    inv = invoice()
    inv["lines"][0]["description"] = "Linehaul CHI-DEN class_85 880lb"
    inv["lines"].append({"ref": "A1", "type": "accessorial", "description": "Fuel adj",
                         "amount": 12.00, "unread_reason": "the row could not be read"})
    out = run_one(rt, inv)
    assert client.asked == []
    assert out["findings"] == []
    assert [(f["line_ref"], f["type"]) for f in out["review_queue"]] == \
        [("A1", "unverifiable_line")]


def test_linehaul_finding_never_rests_on_the_classifier(rt, invoice, monkeypatch):
    use_client(monkeypatch, ShakyClient())       # unsure of everything it is shown
    inv = invoice()
    inv["lines"][0].update(description="Linehaul chg", amount=250.00)    # contract: 223.07
    out = run_one(rt, inv)
    assert [(f["line_ref"], f["type"]) for f in out["findings"]] == [("L1", "linehaul_overcharge")]
    assert out["review_queue"] == [] and out["total_overbilled"] == 26.93


def test_carriers_own_code_is_read_together_with_its_description(rt, invoice):
    # "LG" is not a catalog code, but beside "Liftgate svc" it is plainly a liftgate
    inv = invoice()
    inv["dest"]["dock"] = False
    inv["lines"].append({"ref": "A1", "type": "accessorial", "code": "LG",
                         "description": "Liftgate svc", "units": 1, "amount": 95.00})
    out = run_one(rt, inv)
    assert out["findings"] == [] and out["review_queue"] == []


def test_code_that_is_not_text_is_reported_as_such_without_asking_the_model(rt, invoice, monkeypatch):
    use_client(monkeypatch, ExplodingClient())
    inv = invoice()
    inv["lines"].append({"ref": "A1", "type": "accessorial", "code": ["DETENTION"],
                         "units": 1, "amount": 42.50})
    out = run_one(rt, inv)
    assert out["findings"] == []
    assert [(f["line_ref"], f["type"]) for f in out["review_queue"]] == \
        [("A1", "unverifiable_line")]
    assert "is not text" in out["review_queue"][0]["explanation"]


def test_line_that_is_not_an_object_is_held_and_the_rest_is_still_audited(rt, invoice):
    inv = invoice()
    inv["lines"] += ["A1 liftgate 95.00",
                     {"ref": "A2", "type": "accessorial", "code": "LIFTGATE", "units": 1,
                      "amount": 95.00}]
    out = run_one(rt, inv)
    assert [(f["line_ref"], f["type"]) for f in out["findings"]] == \
        [("A2", "unauthorized_accessorial")]
    assert [(f["line_ref"], f["type"]) for f in out["review_queue"]] == \
        [("#2", "unverifiable_line")]
    assert "not a structured line item" in out["review_queue"][0]["explanation"]


# ---- dollars: what is claimed, and what is only held ------------------------- #

def test_small_confident_overcharge_is_counted_in_full(rt, invoice):
    # 75 cents over is past the 50-cent tolerance, and it is 75 cents of claim
    inv = invoice()
    inv["lines"].append(detention("A1", amount=43.25))
    out = run_one(rt, inv)
    assert [(f["type"], f["dollar_impact"]) for f in out["findings"]] == \
        [("accessorial_overcharge", 0.75)]
    assert out["total_overbilled"] == 0.75


def test_small_held_amount_is_quoted_in_full(rt, invoice):
    inv = invoice()
    inv["lines"] += [detention("A1", amount=0.75), detention("A2", amount=0.75)]
    out = run_one(rt, inv)
    assert out["review_total"] == 0.75
    assert out["summary"].endswith("duplicate_charge on A2 (up to $0.75).")


def test_held_shortfall_does_not_shrink_what_else_is_held(rt, invoice):
    # 223.07 + 42.50 + 42.50 = 308.07 on the lines, 300.00 printed: the total is
    # 8.07 SHORT. That is a review item, but it is not money to net against the
    # repeat detention a reviewer may still recover.
    inv = invoice(invoice_total=300.00)
    inv["lines"] += [detention("A1"), detention("A2")]
    out = run_one(rt, inv)
    held = {f["line_ref"]: (f["type"], f["dollar_impact"]) for f in out["review_queue"]}
    assert held == {"A2": ("duplicate_charge", 42.50), "INVOICE": ("total_mismatch", -8.07)}
    assert out["review_total"] == 42.50
    assert "(up to $42.50)" in out["summary"]


# ---- the summary never says more than the findings do ----------------------- #

class NoSummaryClient(MockClient):
    """Fails the test if the model is asked to phrase anything."""
    def summarize_findings(self, invoice_id, findings):
        raise AssertionError("model asked to summarize an invoice with no confident finding")


def test_clean_invoice_costs_no_model_call(rt, invoice, monkeypatch):
    use_client(monkeypatch, NoSummaryClient())
    assert run_one(rt, invoice())["summary"] == \
        "No discrepancies found; invoice reconciles to contract."


def test_invoice_with_something_held_is_never_said_to_reconcile(rt, invoice, monkeypatch):
    use_client(monkeypatch, NoSummaryClient())
    inv = invoice()
    inv["lines"] += [detention("A1"), detention("A2")]
    assert run_one(rt, inv)["summary"] == ("No confident discrepancies. Held for human "
                                           "review: duplicate_charge on A2 (up to $42.50).")


def test_summary_carries_both_the_claim_and_what_is_held(rt, invoice):
    inv = invoice()
    inv["lines"] += [{"ref": "A1", "type": "accessorial", "code": "LIFTGATE", "units": 1,
                      "amount": 95.00}, detention("A2"), detention("A3")]
    assert run_one(rt, inv)["summary"] == (
        "Flagged: unauthorized_accessorial on A1 (+$95.00). "
        "Held for human review: duplicate_charge on A3 (up to $42.50).")


def test_held_item_with_no_dollars_at_stake_quotes_none(rt, invoice):
    assert run_one(rt, invoice(lane="NYC-MIA"))["summary"] == \
        "No confident discrepancies. Held for human review: unverifiable_line on L1."


def test_summary_signs_an_undercharge(rt, invoice):
    inv = invoice()
    inv["lines"][0]["amount"] = 200.00
    assert run_one(rt, inv)["summary"] == "Flagged: linehaul_undercharge on L1 (-$23.07)."


# ---- text path ------------------------------------------------------------ #

TEXT = """T-1 | GLOBEX-1002 | CHI-DEN | ship 2026-05-04
L1  Linehaul Chg  cls 85  880 lb ....... $223.07
A1  Detention (per 30 min)  x2 ......... $85.00
A2  Administrative fee ......... $35.00"""


def text_invoice(invoice, text=TEXT, **extra):
    inv = invoice(raw_text=text, **extra)
    del inv["lines"]
    return inv


def test_text_invoice_audits_like_structured(rt, invoice):
    out = run_one(rt, text_invoice(invoice, invoice_total=343.07))
    assert [(f["line_ref"], f["type"]) for f in out["findings"]] == [("A2", "phantom_accessorial")]
    assert out["total_overbilled"] == 35.00
    assert out["review_queue"] == []


def test_text_and_shipment_context_can_be_joined_by_hand(rt, invoice):
    # the same trip without the graph's own extract step: read the rows, attach them
    context = {k: v for k, v in invoice().items() if k != "lines"}
    inv = build_invoice_from_text(TEXT, context)
    assert [line["ref"] for line in inv["lines"]] == ["L1", "A1", "A2"]
    assert inv["customer_id"] == "GLOBEX-1002" and "lines" not in context
    out = run_one(rt, inv)
    assert [(f["line_ref"], f["type"]) for f in out["findings"]] == [("A2", "phantom_accessorial")]


class DropsDetention(MockClient):
    """A model that returns nothing usable for one row."""
    def extract_line(self, raw_text):
        return {} if "Detention" in raw_text else super().extract_line(raw_text)


def test_row_the_model_cannot_read_still_reaches_review(rt, invoice, monkeypatch):
    use_client(monkeypatch, DropsDetention())
    lines = extract_lines_from_text(TEXT)
    assert [l["ref"] for l in lines] == ["L1", "A1", "A2"]      # nothing vanished
    assert lines[1]["extraction_failed"] is True

    out = run_one(rt, text_invoice(invoice))
    review = {f["line_ref"]: f for f in out["review_queue"]}
    assert {ref: f["type"] for ref, f in review.items()} == {"A1": "unverifiable_line"}
    assert "Detention (per 30 min)" in review["A1"]["explanation"]   # the row itself is quoted


# Rows a carrier prints that are not "REF  description  $amount".
EXTRA_ROWS = TEXT + """
    Residential delivery ........ $48.00
TOTAL DUE ........ $391.07
Remit within 30 days"""


def test_printed_charge_without_a_line_ref_is_read_and_named_by_its_row(rt, invoice):
    lines = extract_lines_from_text(EXTRA_ROWS)
    # the header, the total and the footer are not charges; the unreferenced row is
    assert [l["ref"] for l in lines] == ["L1", "A1", "A2", "ROW5"]
    assert [l["row"] for l in lines] == [2, 3, 4, 5]
    assert lines[3]["type"] == "accessorial" and lines[3]["amount"] == 48.00

    # 223.07 + 85.00 + 35.00 + 48.00 = 391.07: the total reconciles, and the row
    # is audited like any other (this destination is not residential)
    out = run_one(rt, text_invoice(invoice, text=EXTRA_ROWS, invoice_total=391.07))
    assert [(f["line_ref"], f["type"]) for f in out["findings"]] == \
        [("A2", "phantom_accessorial"), ("ROW5", "unauthorized_accessorial")]
    assert out["review_queue"] == []


class ReadsOnlyReferencedRows(MockClient):
    """A reader that returns nothing for a row with no line reference."""
    def extract_line(self, raw_text):
        out = super().extract_line(raw_text)
        return out if "ref" in out else {}


def test_unreferenced_row_the_reader_skips_is_kept_for_review(rt, invoice, monkeypatch):
    use_client(monkeypatch, ReadsOnlyReferencedRows())
    lines = extract_lines_from_text(EXTRA_ROWS)
    assert [l["ref"] for l in lines] == ["L1", "A1", "A2", "ROW5"]      # nothing vanished
    assert lines[3]["amount"] == 48.00 and lines[3]["extraction_failed"] is True

    # with the stray row's amount carried, the printed total reconciles and only
    # the row itself is held
    out = run_one(rt, text_invoice(invoice, text=EXTRA_ROWS, invoice_total=391.07))
    review = {f["line_ref"]: f for f in out["review_queue"]}
    assert set(review) == {"ROW5"}
    assert review["ROW5"]["type"] == "unverifiable_line"
    assert review["ROW5"]["charged"] == 48.00
    assert "Residential delivery" in review["ROW5"]["explanation"]
    # never asserted: a row nobody read is no basis for a claim
    assert [(f["line_ref"], f["type"]) for f in out["findings"]] == [("A2", "phantom_accessorial")]


class InventsAnAmount(MockClient):
    """A reader that "corrects" what the carrier printed."""
    def extract_line(self, raw_text):
        out = super().extract_line(raw_text)
        if "Detention" in raw_text:
            out["amount"] = 58.00
        return out


def test_amount_that_is_not_printed_on_the_row_is_discarded(rt, invoice, monkeypatch):
    # the reader copies an amount; it never supplies one. 58.00 appears nowhere
    # on the detention row, so the reading is thrown out and the row is held
    # with the amount that IS printed on it.
    use_client(monkeypatch, InventsAnAmount())
    a1 = extract_lines_from_text(TEXT)[1]
    assert a1["extraction_failed"] is True and a1["amount"] == 85.00
    assert "58.00" in a1["unread_reason"] and "not printed on this row" in a1["unread_reason"]
    out = run_one(rt, text_invoice(invoice, invoice_total=343.07))
    assert [(f["line_ref"], f["type"]) for f in out["review_queue"]] == [("A1", "unverifiable_line")]


class ReadsATotalAsACharge(MockClient):
    pass            # the regex mock already returns an amount for "TOTAL DUE ... $391.07"


def test_a_total_row_is_never_a_charge_whoever_says_so():
    lines = extract_lines_from_text(EXTRA_ROWS, client=ReadsATotalAsACharge())
    assert 391.07 not in [l.get("amount") for l in lines]
    # ...including one a scan has damaged
    damaged = EXTRA_ROWS.replace("TOTAL DUE", "T0TALDUE")
    assert [l["ref"] for l in extract_lines_from_text(damaged, client=MockClient())] == \
        ["L1", "A1", "A2", "ROW5"]


def test_amount_is_read_through_ocr_lookalikes_and_credit_notation():
    from invoice_audit.extract import _money_end, _printed_amounts
    assert _money_end("LINEHAUL cls 85 ... $61O.45") == 610.45      # O for 0
    assert _money_end("Detention ... $8S.OO") == 85.00              # S for 5, O for 0
    assert _money_end("Discount 62% ... $378.48-") == 378.48
    assert _money_end("Discount 62% ... ($378.48)") == 378.48
    assert _money_end("Discount 62% ... 378.48 CR") == 378.48
    assert _money_end("ship 2026-05-04") is None
    assert _money_end("see memo INFO.SO") is None                   # letters only: a word
    assert _printed_amounts("Detention x2 @ 42.50 ..... $85.00") == {42.50, 85.00}


def test_which_printed_rows_count_as_charges():
    rows = "\n".join([
        "T-1 | GLOBEX-1002 | CHI-DEN | ship 2026-05-04",      # 1  header: no line ref
        "",                                                     # 2  blank
        "L1 | GLOBEX-1002 | CHI-DEN",                           # 3  starts like a ref; still a header
        "  a1 | Detention (per 30 min)  x2 ..... $85.00",       # 4  a charge: indented, with a pipe
        "A2  Liftgate service",                                 # 5  a charge whose amount is missing
        "Fuel adj ........ 12.00",                              # 6  no ref, and no dollar sign either
    ])
    lines = extract_lines_from_text(rows, client=MockClient())
    assert [l["ref"] for l in lines] == ["A1", "A2", "ROW6"]
    assert lines[0]["amount"] == 85.00 and lines[0]["units"] == 2
    assert "unread_reason" not in lines[0]
    assert "amount" not in lines[1] and "Liftgate service" in lines[1]["unread_reason"]
    assert (lines[2]["type"], lines[2]["amount"]) == ("fuel", 12.00)


class SubCentAmount(MockClient):
    """A model that hands back an amount with more digits than money has."""
    def extract_line(self, raw_text):
        return dict(super().extract_line(raw_text), amount=85.004)


def test_amount_the_model_returns_is_kept_to_the_cent():
    row = "A1  Detention (per 30 min)  x2 ..... $85.00"
    assert extract_lines_from_text(row, client=SubCentAmount())[0]["amount"] == 85.00


def test_rendering_is_repeatable_per_invoice_and_varies_with_the_seed(invoice):
    # The extraction eval scores a model against these renderings, so the same
    # invoice must render the same way on every run — while different seeds
    # really do produce different layouts of the same facts.
    inv = invoice()
    inv["lines"] += [
        {"ref": "A1", "type": "accessorial", "code": "LIFTGATE", "units": 1,
         "description": "Lift-gate svc", "amount": 95.00},
        {"ref": "A2", "type": "accessorial", "code": "INSIDE", "amount": 78.00},   # no words, no units
    ]
    assert render_invoice_to_text(inv) == render_invoice_to_text(inv)
    texts = {render_invoice_to_text(inv, seed=s) for s in range(20)}
    assert len(texts) > 1
    for text in texts:
        header, l1, a1, a2 = text.splitlines()
        assert header == "T-1 | GLOBEX-1002 | CHI-DEN | ship 2026-05-04"
        assert l1.startswith("L1  ") and l1.endswith("$223.07")
        # the carrier's wording is what gets printed; the code only when there is none
        assert a1.startswith("A1  Lift-gate svc") and a1.endswith("$95.00")
        assert a2.startswith("A2  INSIDE") and a2.endswith("$78.00")
        quantity = a2.split()[2]                # a line with no unit count is one unit:
        assert quantity == "x1" or set(quantity) == {"."}      # "x1" or nothing, never "x0"


class GarbageFields(MockClient):
    """A model that returns the right keys with unusable values."""
    def extract_line(self, raw_text):
        out = super().extract_line(raw_text)
        if out.get("type") == "linehaul":
            out["stated_weight_lb"] = "about nine hundred"
            out["amount"] = "$223.07"
        return out


def test_model_returned_values_are_type_checked(rt, invoice, monkeypatch):
    use_client(monkeypatch, GarbageFields())
    l1 = extract_lines_from_text(TEXT)[0]
    assert l1["amount"] == 223.07               # "$223.07" parsed, not trusted raw
    assert "stated_weight_lb" not in l1         # unparseable -> dropped, not guessed
    out = run_one(rt, text_invoice(invoice))
    assert "weight" in next(f for f in out["review_queue"]
                            if f["line_ref"] == "L1")["explanation"]


class BareNumberClass(MockClient):
    """A model that returns the freight class as a number, not as 'class_85'."""
    def extract_line(self, raw_text):
        out = super().extract_line(raw_text)
        if out.get("type") == "linehaul":
            out["stated_class"] = 85
        return out


def test_class_returned_as_a_bare_number_is_still_a_class(rt, invoice, monkeypatch):
    use_client(monkeypatch, BareNumberClass())
    assert extract_lines_from_text(TEXT)[0]["stated_class"] == "class_85"
    assert run_one(rt, text_invoice(invoice))["review_queue"] == []


class Returns(MockClient):
    """A model that returns exactly these fields, whatever the row says."""
    def __init__(self, **fields):
        self.fields = fields

    def extract_line(self, raw_text):
        return dict(self.fields)


def read_linehaul(**fields):
    reply = {"type": "linehaul", "amount": 223.07, **fields}
    return extract_lines_from_text("L1  Linehaul ....... $223.07", client=Returns(**reply))[0]


def read_accessorial(**fields):
    reply = {"type": "accessorial", "amount": 85.00, "description": "Detention", **fields}
    return extract_lines_from_text("A1  Detention ....... $85.00", client=Returns(**reply))[0]


@pytest.mark.parametrize("returned, kept", [
    (85, "class_85"), (77.5, "class_77.5"), ("85", "class_85"),
    ("class_85", "class_85"), (" Class 85 ", "class_85"),
])
def test_freight_class_is_normalized_however_the_model_writes_it(returned, kept):
    assert read_linehaul(stated_class=returned)["stated_class"] == kept


@pytest.mark.parametrize("returned", [None, "", "   ", [], {"class": 85}, True])
def test_freight_class_the_model_did_not_give_is_left_out_not_invented(returned):
    assert "stated_class" not in read_linehaul(stated_class=returned)


def test_weight_keeps_its_fraction_and_loses_only_its_formatting():
    assert read_linehaul(stated_weight_lb="1,450")["stated_weight_lb"] == 1450
    assert isinstance(read_linehaul(stated_weight_lb=1450.0)["stated_weight_lb"], int)
    assert read_linehaul(stated_weight_lb="880.5")["stated_weight_lb"] == 880.5   # not cut to 880


def test_unit_count_is_read_or_passed_on_for_the_engine_to_refuse():
    assert read_accessorial()["units"] == 1                     # none given: one unit
    assert read_accessorial(units="2")["units"] == 2
    assert isinstance(read_accessorial(units=2.0)["units"], int)
    assert read_accessorial(units="two")["units"] == "two"      # unparseable: the engine flags it
    assert read_accessorial(units=1.5)["units"] == 1.5          # a part unit is not rounded away
    assert read_accessorial(description=["Detention"]).get("description") is None


def test_only_real_finite_quantities_are_numbers():
    # "nan" and "inf" parse as floats in Python; neither is a weight or an amount
    for junk in ("nan", "inf", "-inf", float("nan"), float("inf"), True, None, [], "12 or so"):
        assert _to_number(junk) is None
    assert _to_number("$1,450.00") == 1450.0
    assert _to_number(7) == 7.0


# ---- MockClient parsing --------------------------------------------------- #

def test_amount_with_thousands_separator():
    got = MockClient().extract_line("L1  LINEHAUL  class 125  6,200 lb .... $1,234.56")
    assert got["amount"] == 1234.56
    assert got["stated_weight_lb"] == 6200 and got["stated_class"] == "class_125"


def test_line_without_an_amount_gets_no_amount():
    assert "amount" not in MockClient().extract_line("A1  Liftgate service")


def test_number_inside_description_is_not_a_unit_count():
    got = MockClient().extract_line("A3  Dock 4 handling fee ..... $50.00")
    assert got["units"] == 1 and got["description"] == "Dock 4 handling fee"


def test_quantity_token_forms():
    for token, n in (("x3", 3), ("qty 4", 4), ("units 2", 2)):
        got = MockClient().extract_line(f"A1  Detention (per 30 min)  {token} ..... $85.00")
        assert got["units"] == n and got["description"] == "Detention (per 30 min)"


def test_mock_reads_the_line_ref_whatever_its_case():
    assert MockClient().extract_line("  a1  Liftgate service ..... $95.00")["ref"] == "A1"
    assert "ref" not in MockClient().extract_line("Fuel adj ..... $12.00")


def test_mock_classifier_on_its_own():
    mock = MockClient()
    # a catalog code is taken as read
    assert mock.normalize_line("anything", "LIFTGATE") == ("LIFTGATE", 0.99)
    # ...from the catalog it is handed, not from its built-in list
    assert mock.normalize_line("anything", "FUEL_ADJ", ["FUEL_ADJ"]) == ("FUEL_ADJ", 0.99)
    assert mock.normalize_line("anything", "LIFTGATE", ["FUEL_ADJ"]) == ("LIFTGATE", 0.9)
    assert mock.normalize_line("Lift-gate svc") == ("LIFTGATE", 0.9)
    assert mock.normalize_line("Administrative fee") == ("MISC", 0.9)
    assert mock.normalize_line("Administrative fee", "ADMIN") == ("ADMIN", 0.9)   # keeps the carrier's code


def test_get_client_is_mock_offline_and_cached():
    assert isinstance(llm_client.get_client(), MockClient)
    assert llm_client.get_client() is llm_client.get_client()
