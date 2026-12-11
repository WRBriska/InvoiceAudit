"""AnthropicClient failure handling, with the SDK's network layer stubbed out.
No API key and no network: only the client's own parsing and fallbacks run."""

import types

import anthropic
import httpx
import pytest

from llm_client import AnthropicClient, UNCLASSIFIED, DEFAULT_MODEL, MODEL_ENV


def client_replying(reply):
    """An AnthropicClient whose messages.create returns `reply` as text, or
    raises it if it is an exception."""
    def create(**kwargs):
        if isinstance(reply, Exception):
            raise reply
        return types.SimpleNamespace(content=[types.SimpleNamespace(type="text", text=reply)])

    c = AnthropicClient.__new__(AnthropicClient)
    c._api_error = anthropic.APIError
    c.model = DEFAULT_MODEL
    c.client = types.SimpleNamespace(messages=types.SimpleNamespace(create=create))
    return c


API_DOWN = anthropic.APIConnectionError(request=httpx.Request("POST", "https://example.invalid"))
FINDING = [{"type": "phantom_accessorial", "line_ref": "A1", "dollar_impact": 35.0}]


def test_normalize_parses_a_good_reply():
    c = client_replying('{"code": "LIFTGATE", "confidence": 0.93}')
    assert c.normalize_line("lift gate svc") == ("LIFTGATE", 0.93)


def test_normalize_accepts_misc_as_a_decision():
    c = client_replying('Sure: {"code": "MISC", "confidence": 0.8}')
    assert c.normalize_line("Administrative fee") == ("MISC", 0.8)


@pytest.mark.parametrize("reply", [
    API_DOWN,                                     # network / API failure
    "I'm not sure what that is.",                 # no JSON at all
    '{"code": "FUEL_ADJ", "confidence": 0.9}',    # a code that isn't in the catalog
    '{"confidence": 0.9}',                        # missing the code
    '["LIFTGATE"]',                               # JSON, but not an object
])
def test_normalize_failure_is_unclassified_never_a_guess(reply):
    assert client_replying(reply).normalize_line("lift gate svc") == (UNCLASSIFIED, 0.0)


def test_normalize_respects_the_catalog_it_is_given():
    c = client_replying('{"code": "LIFTGATE", "confidence": 0.9}')
    assert c.normalize_line("lift gate", catalog=["DETENTION"]) == (UNCLASSIFIED, 0.0)


@pytest.mark.parametrize("reply", [API_DOWN, "no json here", "[1, 2]"])
def test_extract_failure_returns_empty(reply):
    assert client_replying(reply).extract_line("L1  LINEHAUL ... $10.00") == {}


def test_summary_falls_back_to_the_deterministic_sentence():
    assert client_replying(API_DOWN).summarize_findings("INV-1", FINDING) == \
        "Flagged: phantom_accessorial on A1 (+$35.00)."
    assert client_replying("   ").summarize_findings("INV-1", []) == \
        "No discrepancies found; invoice reconciles to contract."


def test_model_is_overridable_from_the_environment(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    monkeypatch.setenv(MODEL_ENV, "some-other-model")
    assert AnthropicClient().model == "some-other-model"
    monkeypatch.delenv(MODEL_ENV)
    assert AnthropicClient().model == DEFAULT_MODEL
