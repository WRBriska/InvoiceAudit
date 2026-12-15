"""
llm_client.py — the language-model boundary.

The LLM does THREE things and nothing else:
  0. extract_line(): parse a messy free-text invoice line into structured fields
     (the text/PDF front-end; see extract.py). Reading, not arithmetic.
  1. normalize_line(): map a free-text invoice line description to a catalog code
     (e.g. "lift-gate svc" -> "LIFTGATE"). This is fuzzy classification — the part
     a language model is genuinely good at and rules are brittle at.
  2. summarize_findings(): turn the deterministic findings into a readable note.

It never computes or judges money. Even extraction only *copies* the stated
amount; it never recomputes it. That keeps the audit's numbers reproducible
regardless of which client is plugged in.

Two implementations:
  - AnthropicClient: real calls (used in production / when ANTHROPIC_API_KEY is set).
  - MockClient: deterministic, offline. For structured synthetic invoices the code
    is already present, so the mock is a near-passthrough — which is exactly why
    the eval's *numbers* don't depend on the LLM at all.

Failure contract: a client never raises out of these three methods. A model call
that errors or returns garbage degrades to "nobody has read this line" — an empty
extraction, or UNCLASSIFIED — which the pipeline routes to human review.
"""

import json
import os
import re
import sys
from functools import lru_cache


CATALOG_HINT = ["LIFTGATE", "RESIDENTIAL", "DETENTION", "REDELIVERY", "INSIDE", "LIMITED"]

# What a client returns when classification itself FAILED (API error, unparseable
# reply, a code outside the catalog). Distinct from "MISC", which is a decision —
# "I read this and it matches nothing" — and carries the model's confidence in
# that decision like any other. MISC becomes a phantom-charge finding;
# UNCLASSIFIED is a line nobody has read yet, and always goes to a human.
UNCLASSIFIED = "UNCLASSIFIED"

DEFAULT_MODEL = "claude-haiku-4-5-20251001"
MODEL_ENV = "INVOICE_AUDIT_MODEL"   # override the model without touching code

_AMOUNT = r"\$?\s*([0-9][0-9,]*(?:\.[0-9]{1,2})?)\s*$"
_QTY = r"\b(?:x|qty|units?)\s*\.?\s*([0-9]+)\b"


class LLMClient:
    def extract_line(self, raw_text):
        """Parse one messy invoice line of text -> structured fields. Language, not math."""
        raise NotImplementedError

    def normalize_line(self, description, raw_code=None, catalog=None):
        """Map a description to a catalog code -> (code, confidence).

        `catalog` is the list of valid codes (from the rate table); defaults to
        CATALOG_HINT. Return (UNCLASSIFIED, 0.0) if classification fails."""
        raise NotImplementedError

    def summarize_findings(self, invoice_id, findings):
        raise NotImplementedError


class MockClient(LLMClient):
    """Offline, deterministic. Used for sandbox runs and CI."""

    _ALIASES = {
        "liftgate": "LIFTGATE", "lift-gate": "LIFTGATE", "lift gate": "LIFTGATE", "lg": "LIFTGATE",
        "residential": "RESIDENTIAL", "resi": "RESIDENTIAL",
        "detention": "DETENTION", "wait time": "DETENTION",
        "redelivery": "REDELIVERY", "re-delivery": "REDELIVERY", "second attempt": "REDELIVERY",
        "inside": "INSIDE", "inside delivery": "INSIDE",
        "limited": "LIMITED", "limited access": "LIMITED",
    }

    def extract_line(self, raw_text):
        """Deterministic offline parse of a messy line. The real model swaps in here.

        Recovers only the genuinely-textual fields (type, amount, and for linehaul
        the stated class & weight; for accessorials the description & units). It
        never computes anything — extraction is reading, not arithmetic.
        """
        t = (raw_text or "").strip()
        out = {}

        # ref is the leading token (L1, A2, ...)
        m = re.match(r"\s*([A-Za-z]\d+)\b", t)
        if m:
            out["ref"] = m.group(1).upper()

        # dollar amount is the trailing $-figure, thousands separators included
        # ("$1,234.56" must not be read as 234.56). No figure -> no amount: the
        # engine routes the line to review instead of auditing a made-up $0.00.
        amt = re.search(_AMOUNT, t)
        if amt:
            out["amount"] = round(float(amt.group(1).replace(",", "")), 2)

        if re.search(r"line\s?haul|linehaul", t, re.I):
            out["type"] = "linehaul"
            cls = re.search(r"(?:cls|class|cl)\s*\.?\s*([0-9]+(?:\.[0-9])?)", t, re.I)
            if cls:
                out["stated_class"] = "class_" + cls.group(1).replace(".0", "")
            wt = re.search(r"([0-9][0-9,]{1,6})\s*(?:lb|lbs|#)", t, re.I)
            if wt:
                out["stated_weight_lb"] = int(wt.group(1).replace(",", ""))
        else:
            out["type"] = "accessorial"
            # description: strip leading ref, trailing amount, dot leaders, then qty
            desc = re.sub(r"^\s*[A-Za-z]\d+\s+", "", t)
            desc = re.sub(r"[.\s]*" + _AMOUNT, "", desc).rstrip(" .")
            # the quantity token sits at the end of what's left; anchoring it there
            # keeps a number inside the description ("Dock 4 fee") from being read
            # as a unit count.
            qty = re.search(_QTY + r"\s*$", desc, re.I)
            out["units"] = int(qty.group(1)) if qty else 1
            if qty:
                desc = desc[:qty.start()]
            out["description"] = desc.strip(" .")
        return out

    def normalize_line(self, description, raw_code=None, catalog=None):
        if raw_code in (catalog or CATALOG_HINT):
            return raw_code, 0.99
        d = (description or "").lower()
        for alias, code in self._ALIASES.items():
            if alias in d:
                return code, 0.9
        # Read it, and it matches nothing: a decision, made as firmly as a match.
        # (The pipeline holds a phantom for review when the model is NOT sure.)
        return raw_code or "MISC", 0.9

    def summarize_findings(self, invoice_id, findings):
        if not findings:
            return "No discrepancies found; invoice reconciles to contract."
        # signed, so an informational undercharge reads "-$26.16", not "+$-26.16"
        parts = [f"{f['type']} on {f['line_ref']} "
                 f"({'-' if f['dollar_impact'] < 0 else '+'}${abs(f['dollar_impact']):.2f})"
                 for f in findings]
        return "Flagged: " + "; ".join(parts) + "."


class AnthropicClient(LLMClient):
    """Real calls. Requires ANTHROPIC_API_KEY. Math still never goes through here."""

    def __init__(self, model=None):
        import anthropic
        self._api_error = anthropic.APIError
        self.client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
        self.model = model or os.environ.get(MODEL_ENV) or DEFAULT_MODEL

    def _ask_json(self, prompt, max_tokens):
        """One prompt -> parsed JSON object, or None on ANY failure (an API error
        that outlived the SDK's own retries, a refusal, a non-JSON reply). Callers
        turn None into a review item; one bad line must never abort a batch audit."""
        try:
            msg = self.client.messages.create(
                model=self.model, max_tokens=max_tokens,
                messages=[{"role": "user", "content": prompt}])
            text = "".join(b.text for b in msg.content if b.type == "text")
            data = json.loads(text[text.find("{"): text.rfind("}") + 1])
            return data if isinstance(data, dict) else None
        except (self._api_error, ValueError):
            return None

    def extract_line(self, raw_text):
        prompt = (
            "Extract structured fields from one freight invoice line. Reply as JSON "
            "with keys: ref (string like 'L1'), type ('linehaul' or 'accessorial'), "
            "amount (number, the dollar charge). If linehaul also give stated_class "
            "(e.g. 'class_85') and stated_weight_lb (integer). If accessorial also "
            "give description (string) and units (integer, default 1). "
            "Do not compute or alter the amount — copy it. No prose.\n"
            f'Line: "{raw_text}"'
        )
        # failure -> {}: extract.py keeps the row as a stub so the charge still
        # reaches human review, and the harness scores it as an unrecovered line.
        return self._ask_json(prompt, max_tokens=120) or {}

    def normalize_line(self, description, raw_code=None, catalog=None):
        codes = list(catalog or CATALOG_HINT)
        if not (description or raw_code):
            return UNCLASSIFIED, 0.0   # nothing was given to read
        # The same wording is the same charge: ask once per batch, not once per
        # line. Besides the calls it saves, it makes a batch self-consistent — one
        # description can't be classified two ways on two invoices.
        memo = self.__dict__.setdefault("_classified", {})
        key = (description, raw_code, tuple(codes))
        if key in memo:
            return memo[key]
        # Everything the line says about itself. A carrier's own code that isn't in
        # the catalog ("LFTGATE") is still evidence of what the charge is, so it is
        # shown to the model rather than dropped.
        said = [f'Description: "{description}"'] if description else []
        if raw_code:
            said.append(f'Carrier code: "{raw_code}"')
        prompt = (
            "Map this freight invoice line description to exactly one code from "
            f"{codes} or MISC if none fit. Reply as JSON "
            '{"code": "...", "confidence": 0.0-1.0}. No prose.\n' + "\n".join(said)
        )
        data = self._ask_json(prompt, max_tokens=60)
        try:
            code, conf = data["code"], float(data.get("confidence", 0.5))
        except (TypeError, KeyError, ValueError):
            return UNCLASSIFIED, 0.0
        if not 0.0 <= conf <= 1.0:
            return UNCLASSIFIED, 0.0   # NaN or off-scale: no usable confidence
        if code not in codes and code != "MISC":
            return UNCLASSIFIED, 0.0   # an invented code is a failure, not a phantom
        memo[key] = (code, conf)       # failures are not remembered; the next line retries
        return code, conf

    def summarize_findings(self, invoice_id, findings):
        try:
            msg = self.client.messages.create(
                model=self.model, max_tokens=200,
                messages=[{"role": "user", "content":
                    "Write one concise sentence summarizing these freight-audit findings "
                    f"for {invoice_id}. Do not invent numbers.\n{json.dumps(findings)}"}])
            text = "".join(b.text for b in msg.content if b.type == "text").strip()
        except self._api_error:
            text = ""
        # The summary is cosmetic; the findings are the product. Fall back to the
        # deterministic sentence rather than fail an audit that already succeeded.
        return text or MockClient().summarize_findings(invoice_id, findings)


@lru_cache(maxsize=1)
def get_client():
    """The active client, built once per process (not once per invoice)."""
    if os.environ.get("ANTHROPIC_API_KEY"):
        try:
            return AnthropicClient()
        except Exception as e:
            # Say so: silently scoring the regex mock while the operator believes a
            # real model is running would make every extraction number a lie.
            print(f"warning: ANTHROPIC_API_KEY is set but the Anthropic client failed "
                  f"to start ({type(e).__name__}: {e}); falling back to MockClient.",
                  file=sys.stderr)
    return MockClient()
