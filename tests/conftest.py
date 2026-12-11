"""Shared fixtures. Tests run offline: the API key is removed so every test
exercises the deterministic MockClient, exactly as CI does."""

import copy
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import llm_client  # noqa: E402
import pricing  # noqa: E402


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    llm_client.get_client.cache_clear()
    yield
    llm_client.get_client.cache_clear()


@pytest.fixture(scope="session")
def _rates():
    return pricing.load_rates(os.path.join(ROOT, "rate_table.json"))


@pytest.fixture
def rt(_rates):
    return copy.deepcopy(_rates)


@pytest.fixture
def invoice():
    """A clean GLOBEX invoice. Hand arithmetic (also golden case GOLD-001):
    CHI-DEN class_85 880 lb -> break 5C @ 43.60/cwt -> 8.8 * 43.60 = 383.68
    GLOBEX 55% discount -> 172.656; 2026-05-04 is ISO W19, fuel 29.2% -> 223.07."""
    def make(**overrides):
        inv = {
            "invoice_id": "T-1", "customer_id": "GLOBEX-1002",
            "ship_date": "2026-05-04", "lane": "CHI-DEN",
            "origin": {"dock": True, "residential": False, "limited_access": False},
            "dest": {"dock": True, "residential": False, "limited_access": False},
            "shipment": {"inside_requested": False, "failed_first_attempt": False},
            "lines": [{"ref": "L1", "type": "linehaul", "stated_class": "class_85",
                       "stated_weight_lb": 880, "amount": 223.07}],
        }
        inv.update(overrides)
        return inv
    return make
