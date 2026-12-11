"""Graph-level tests: triage, the classification boundary, the text path, and
what happens when the language model fails."""

import llm_client
from audit_graph import run_one
from extract import extract_lines_from_text
from llm_client import MockClient, UNCLASSIFIED


def use_client(monkeypatch, client):
    monkeypatch.setattr("audit_graph.get_client", lambda: client)
    monkeypatch.setattr("extract.get_client", lambda: client)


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
    inv["lines"] += [
        {"ref": "A1", "type": "accessorial", "code": "DETENTION", "units": 1, "amount": 42.50},
        {"ref": "A2", "type": "accessorial", "code": "DETENTION", "units": 1, "amount": 42.50}]
    out = run_one(rt, inv)
    assert out["findings"] == [] and out["total_overbilled"] == 0.0
    assert [f["line_ref"] for f in out["review_queue"]] == ["A2"]
    assert out["review_total"] == 42.50


def test_unverifiable_line_does_not_stop_the_rest_of_the_invoice(rt, invoice):
    inv = invoice()
    del inv["lines"][0]["stated_class"]
    inv["lines"].append({"ref": "A1", "type": "accessorial", "code": "MISC",
                         "description": "Administrative fee", "units": 1, "amount": 35.00})
    out = run_one(rt, inv)
    assert [f["type"] for f in out["findings"]] == ["phantom_accessorial"]
    assert [f["type"] for f in out["review_queue"]] == ["unverifiable_line"]


# ---- classification boundary ---------------------------------------------- #

class ExplodingClient(MockClient):
    """Fails the test if the pipeline asks the model to classify anything."""
    def normalize_line(self, description, raw_code=None, catalog=None):
        raise AssertionError("LLM consulted for a line that already has a catalog code")


def test_catalog_coded_line_never_reaches_the_llm(rt, invoice, monkeypatch):
    use_client(monkeypatch, ExplodingClient())
    inv = invoice()
    inv["lines"].append({"ref": "A1", "type": "accessorial", "code": "DETENTION",
                         "description": "anything at all", "units": 2, "amount": 85.00})
    assert run_one(rt, inv)["findings"] == []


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
    inv["lines"].append({"ref": "A1", "type": "accessorial",
                         "description": "Lift-gate svc", "units": 1, "amount": 95.00})
    out = run_one(rt, inv)
    assert out["findings"] == [] and out["total_overbilled"] == 0.0
    assert [f["line_ref"] for f in out["review_queue"]] == ["A1"]


def test_genuinely_unmapped_description_is_a_confident_phantom(rt, invoice):
    inv = invoice()
    inv["lines"].append({"ref": "A1", "type": "accessorial",
                         "description": "Administrative fee", "units": 1, "amount": 35.00})
    out = run_one(rt, inv)
    assert [f["type"] for f in out["findings"]] == ["phantom_accessorial"]


def test_free_text_alias_maps_to_catalog_code(rt, invoice):
    inv = invoice()
    inv["dest"]["dock"] = False
    inv["lines"].append({"ref": "A1", "type": "accessorial",
                         "description": "lift-gate svc", "units": 1, "amount": 95.00})
    assert run_one(rt, inv)["findings"] == []     # valid: destination has no dock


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
    review = {f["line_ref"]: f["type"] for f in out["review_queue"]}
    assert review == {"A1": "unverifiable_line"}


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


def test_get_client_is_mock_offline_and_cached():
    assert isinstance(llm_client.get_client(), MockClient)
    assert llm_client.get_client() is llm_client.get_client()
