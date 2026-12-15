"""AnthropicClient failure handling, with the SDK's network layer stubbed out.
No API key and no network: only the client's own parsing and fallbacks run."""

import types

import anthropic
import httpx
import pytest

import llm_client
from llm_client import AnthropicClient, MockClient, UNCLASSIFIED, DEFAULT_MODEL, MODEL_ENV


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


def client_answering(*replies):
    """An AnthropicClient that gives `replies` in turn (raising any that is an
    exception) and records every prompt it was sent. Running out of replies
    fails the test: that is an API call nobody expected."""
    prompts, queue = [], list(replies)

    def create(**kwargs):
        prompts.append(kwargs["messages"][0]["content"])
        assert queue, "unexpected extra API call"
        reply = queue.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return types.SimpleNamespace(content=[types.SimpleNamespace(type="text", text=reply)])

    c = AnthropicClient.__new__(AnthropicClient)
    c._api_error = anthropic.APIError
    c.model = DEFAULT_MODEL
    c.client = types.SimpleNamespace(messages=types.SimpleNamespace(create=create))
    return c, prompts


API_DOWN = anthropic.APIConnectionError(request=httpx.Request("POST", "https://example.invalid"))
FINDING = [{"type": "phantom_accessorial", "line_ref": "A1", "dollar_impact": 35.0}]
LIFTGATE = '{"code": "LIFTGATE", "confidence": 0.93}'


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


@pytest.mark.parametrize("confidence", ["7", "-0.2", "NaN", "Infinity", '"high"'])
def test_confidence_off_the_scale_is_no_confidence_at_all(confidence):
    # triage compares this number to a floor; one that isn't a probability must
    # not sail over it
    c = client_replying('{"code": "LIFTGATE", "confidence": %s}' % confidence)
    assert c.normalize_line("lift gate svc") == (UNCLASSIFIED, 0.0)


@pytest.mark.parametrize("stated, read", [("1", 1.0), ("1.0", 1.0), ("0", 0.0), ("0.6", 0.6)])
def test_confidence_at_either_end_of_the_scale_is_still_a_confidence(stated, read):
    # "certain" and "no idea" are both answers; only values off the scale are not
    c = client_replying('{"code": "LIFTGATE", "confidence": %s}' % stated)
    assert c.normalize_line("lift gate svc") == ("LIFTGATE", read)


def test_reply_without_a_confidence_is_read_as_an_unsure_one():
    # 0.5 sits under the pipeline's 0.6 floor: the reading is kept, and held for a person
    assert client_replying('{"code": "LIFTGATE"}').normalize_line("lift gate svc") == ("LIFTGATE", 0.5)


def test_the_same_wording_is_classified_once():
    c, prompts = client_answering(LIFTGATE)
    assert c.normalize_line("lift gate svc") == ("LIFTGATE", 0.93)
    assert c.normalize_line("lift gate svc") == ("LIFTGATE", 0.93)   # no second call
    assert len(prompts) == 1


def test_a_failed_classification_is_retried_not_remembered():
    c, prompts = client_answering(API_DOWN, LIFTGATE)
    assert c.normalize_line("lift gate svc") == (UNCLASSIFIED, 0.0)
    assert c.normalize_line("lift gate svc") == ("LIFTGATE", 0.93)
    assert len(prompts) == 2


def test_a_different_catalog_is_a_different_question():
    c, prompts = client_answering(LIFTGATE, '{"code": "MISC", "confidence": 0.7}')
    assert c.normalize_line("lift gate svc") == ("LIFTGATE", 0.93)
    assert c.normalize_line("lift gate svc", catalog=["DETENTION"]) == ("MISC", 0.7)
    assert len(prompts) == 2


def test_the_carriers_own_code_is_shown_to_the_model():
    # "LFTGATE" is not in the catalog, but it is evidence of what the charge is
    c, prompts = client_answering(LIFTGATE)
    assert c.normalize_line("svc chg", raw_code="LFTGATE") == ("LIFTGATE", 0.93)
    assert 'Description: "svc chg"' in prompts[0]
    assert 'Carrier code: "LFTGATE"' in prompts[0]


def test_a_code_alone_is_enough_to_ask_about():
    c, prompts = client_answering(LIFTGATE)
    assert c.normalize_line(None, raw_code="LFTGATE") == ("LIFTGATE", 0.93)
    assert "Description" not in prompts[0] and 'Carrier code: "LFTGATE"' in prompts[0]


def test_nothing_to_read_is_unclassified_without_an_api_call():
    c, prompts = client_answering()
    assert c.normalize_line(None) == (UNCLASSIFIED, 0.0)
    assert c.normalize_line("", raw_code="") == (UNCLASSIFIED, 0.0)
    assert prompts == []


def client_returning_blocks(*blocks):
    """An AnthropicClient whose reply is exactly these content blocks."""
    c = client_replying("unused")
    c.client = types.SimpleNamespace(messages=types.SimpleNamespace(
        create=lambda **kwargs: types.SimpleNamespace(content=list(blocks))))
    return c


THINKING = types.SimpleNamespace(type="thinking", thinking="'lift gate' is the liftgate service.")


def test_blocks_that_are_not_text_are_not_the_answer():
    # a model that thinks first returns a thinking block ahead of its reply; it
    # has no .text, and reading it as one would raise out of the audit
    answer = types.SimpleNamespace(type="text", text=LIFTGATE)
    assert client_returning_blocks(THINKING, answer).normalize_line("lift gate svc") == ("LIFTGATE", 0.93)
    note = types.SimpleNamespace(type="text", text="One phantom charge on A1.")
    assert client_returning_blocks(THINKING, note).summarize_findings("INV-1", FINDING) == \
        "One phantom charge on A1."


def test_reply_cut_off_before_any_answer_is_a_failed_read():
    # what a thinking model returns when max_tokens runs out mid-thought: no text
    # block at all. Nothing was read, so nothing is asserted.
    c = client_returning_blocks(THINKING)
    assert c.normalize_line("lift gate svc") == (UNCLASSIFIED, 0.0)
    assert c.extract_line("L1  LINEHAUL ... $10.00") == {}
    assert c.summarize_findings("INV-1", FINDING) == "Flagged: phantom_accessorial on A1 (+$35.00)."


@pytest.mark.parametrize("reply", [API_DOWN, "no json here", "[1, 2]"])
def test_extract_failure_returns_empty(reply):
    assert client_replying(reply).extract_line("L1  LINEHAUL ... $10.00") == {}


def test_summary_falls_back_to_the_deterministic_sentence():
    assert client_replying(API_DOWN).summarize_findings("INV-1", FINDING) == \
        "Flagged: phantom_accessorial on A1 (+$35.00)."
    assert client_replying("   ").summarize_findings("INV-1", []) == \
        "No discrepancies found; invoice reconciles to contract."


@pytest.mark.parametrize("stage, args", [
    ("extract_line", ("A1  Liftgate service ..... $95.00",)),
    ("normalize_line", ("Liftgate service",)),
    ("summarize_findings", ("INV-1", [])),
])
def test_a_client_that_leaves_a_stage_out_fails_loudly(stage, args):
    # returning None from a stage nobody wrote would look like "the model said nothing"
    with pytest.raises(NotImplementedError):
        getattr(llm_client.LLMClient(), stage)(*args)


def test_a_key_in_the_environment_selects_the_real_client(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")    # built, never called
    llm_client.get_client.cache_clear()
    assert isinstance(llm_client.get_client(), AnthropicClient)


def test_real_client_that_cannot_start_falls_back_out_loud(monkeypatch, capsys):
    # scoring the regex mock while the operator believes a model is running would
    # make every extraction number a lie, so the fallback announces itself
    def cannot_start():
        raise RuntimeError("no SDK here")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    monkeypatch.setattr(llm_client, "AnthropicClient", cannot_start)
    llm_client.get_client.cache_clear()
    assert isinstance(llm_client.get_client(), MockClient)
    err = capsys.readouterr().err
    assert "falling back to MockClient" in err and "no SDK here" in err


def test_model_is_overridable_from_the_environment(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    monkeypatch.setenv(MODEL_ENV, "some-other-model")
    assert AnthropicClient().model == "some-other-model"
    monkeypatch.delenv(MODEL_ENV)
    assert AnthropicClient().model == DEFAULT_MODEL
