"""
audit_graph.py — the LangGraph pipeline.

Nodes (LLM boundary marked):
  extract   [LLM*] text invoice -> working lines, read AND classified in one call
                   (*passthrough for JSON input)
  classify  [LLM*] name any accessorial line that still has no catalog code
                   (*no call when every line already carries one)
  audit     [det ] deterministic pricing & rule checks  (pricing.audit_invoice)
  triage    [det ] downgrade/divert low-confidence findings to human review
  report    [LLM ] human-readable summary

State flows as a typed dict. The graph is intentionally linear and legible;
the value is in WHICH node owns money (only `audit`, and it never calls the LLM).
"""

import copy
from functools import lru_cache
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from . import pricing
from .llm_client import UNCLASSIFIED, get_client

CONFIDENCE_FLOOR = 0.6  # below this, a line's classification is not trusted


class AuditState(TypedDict):
    rt: dict[str, Any]
    invoice: dict[str, Any]
    classified: dict[str, float]     # line_ref -> classification confidence
    audit: dict[str, Any]
    review_queue: list[dict[str, Any]]
    summary: str


def catalog_of(rt):
    """The contracted accessorials as {code: description}: what a client may
    classify a charge as, and what each code means."""
    return {code: (acc.get("description") if isinstance(acc, dict) else None)
            for code, acc in sorted(rt["accessorials"].items()) if not code.startswith("_")}


def node_extract(state: AuditState) -> AuditState:
    # If the invoice arrives as messy text (a carrier PDF/text front-end), the LLM
    # parses its line items into structured fields here, in one call. If it's
    # already structured (the synthetic eval path), extraction is a passthrough —
    # the audit numbers are identical either way, by design. An invoice with
    # neither is left as it is: the engine reports that it has nothing to audit.
    inv = state["invoice"]
    if not isinstance(inv.get("lines"), list) and isinstance(inv.get("raw_text"), str):
        from .extract import extract_lines_from_text
        inv["lines"] = extract_lines_from_text(inv["raw_text"], catalog=catalog_of(state["rt"]))
    return state


def node_classify(state: AuditState) -> AuditState:
    inv = state["invoice"]
    lines = inv["lines"] if isinstance(inv.get("lines"), list) else []
    catalog = catalog_of(state["rt"])
    conf = {}
    unnamed = []                        # (line, ref, description, carrier code)
    for line, ref in zip(lines, pricing.unique_refs(lines)):
        if not isinstance(line, dict):
            continue                    # not a line item at all; the engine reports it
        line["ref"] = ref               # the same distinct ref the engine reports
        if line.get("type") != "accessorial" or line.get("unread_reason"):
            continue                    # nothing to classify; defaults to trusted
        code, desc = line.get("code"), line.get("description")
        if code is not None and not isinstance(code, str):
            continue                    # malformed code; the engine reports it
        if "code_confidence" in line and (code in catalog or code == "MISC"):
            # The extractor classified this charge in the same call that read it.
            # Its reading is trusted exactly as far as its stated confidence goes.
            conf[ref] = _confidence(line["code_confidence"])
            continue
        # A line that already carries a catalog code needs no language model. This
        # is what makes "the audit numbers don't depend on the LLM" literally true
        # for structured input: the model is never asked, so it can't disagree.
        if code in catalog:
            conf[ref] = 1.0
            continue
        desc = None if desc is None or isinstance(desc, (dict, list)) else str(desc).strip()
        if not code and not desc:
            continue                    # nothing to read; the engine reports it
        unnamed.append((line, ref, desc or None, code or None))

    # Every line still to be named goes to the model together: one call per
    # invoice, however many lines it has (and none at all if there are none).
    answers = get_client().classify_lines(
        [(desc, code) for _, _, desc, code in unnamed], list(catalog)) if unnamed else []
    if not isinstance(answers, list) or len(answers) != len(unnamed):
        answers = [(UNCLASSIFIED, 0.0)] * len(unnamed)      # an answer we cannot line up
    for (line, ref, _, _), answer in zip(unnamed, answers):
        new_code, c = answer if isinstance(answer, tuple) and len(answer) == 2 else (None, 0.0)
        if not isinstance(new_code, str) or new_code == UNCLASSIFIED:
            # Classification FAILED (API error / unusable reply). Nobody has read
            # this line, so it is not judged at all — least of all as a "phantom".
            line["unread_reason"] = ("its description could not be classified (the model "
                                     "call failed or returned an unusable answer)")
            conf[ref] = 0.0
            continue
        line["code"] = new_code        # the normalized code the audit engine will use
        # "Matches nothing in the catalog" is a reading like any other: a phantom
        # charge is a finding, not a failed classification, and it is asserted
        # with exactly the confidence the model had in that reading. Sure of it,
        # it is a claim; unsure, it is a person's call — never a guess with a
        # dollar figure attached.
        conf[ref] = _confidence(c)
    state["classified"] = conf
    return state


def _confidence(c):
    """A classifier's confidence as a number in [0, 1]. Anything else (None,
    NaN, a string, 7) is no confidence at all, so it cannot clear the floor."""
    usable = isinstance(c, (int, float)) and not isinstance(c, bool) and 0.0 <= c <= 1.0
    return float(c) if usable else 0.0


def node_audit(state: AuditState) -> AuditState:
    state["audit"] = pricing.audit_invoice(state["rt"], state["invoice"])
    return state


def node_triage(state: AuditState) -> AuditState:
    """Findings resting on low-confidence classification go to human review,
    not to the customer as an assertion. Precision protection."""
    conf = state["classified"]
    keep, review = [], []
    for f in state["audit"]["findings"]:
        low_classify = conf.get(f["line_ref"], 1.0) < CONFIDENCE_FLOOR
        low_finding = f.get("confidence") == "low"
        if low_classify or low_finding:
            f["confidence"] = "low"
            review.append(f)
        else:
            keep.append(f)

    # The other half of the same protection. A shaky classification that happened
    # to audit CLEAN is still shaky: the line reconciles only if the guessed code
    # is the right one. Passing it in silence would make this the one place the
    # pipeline trusts a read it has no confidence in.
    flagged = {f["line_ref"] for f in state["audit"]["findings"]}
    lines = state["invoice"].get("lines")
    for line in lines if isinstance(lines, list) else []:
        if not isinstance(line, dict):
            continue
        ref = line.get("ref")
        c = conf.get(str(ref), 1.0)
        if c < CONFIDENCE_FLOOR and ref not in flagged:
            review.append({
                "line_ref": ref, "type": "unconfirmed_classification",
                "charged": round(line["amount"], 2), "expected": None, "dollar_impact": 0.0,
                "explanation": (f"Read as {line.get('code')} with low confidence ({c:.2f}). The "
                                f"charge reconciles under that code; confirm the reading "
                                f"before relying on it."),
                "confidence": "low"})

    state["audit"]["findings"] = keep
    state["audit"]["total_overbilled"] = round(
        sum(f["dollar_impact"] for f in keep if f["dollar_impact"] > 0), 2)
    state["review_queue"] = review
    return state


def _review_note(review):
    """The deterministic half of the summary: what is waiting on a person."""
    held = round(sum(f["dollar_impact"] for f in review if f["dollar_impact"] > 0), 2)
    what = ", ".join(f"{f['type']} on {f['line_ref']}" for f in review)
    return f"Held for human review: {what}" + (f" (up to ${held:,.2f})." if held else ".")


def node_report(state: AuditState) -> AuditState:
    findings, review = state["audit"]["findings"], state["review_queue"]
    # The model phrases only what was confidently found. Two things are never left
    # to it: a clean invoice costs no model call at all, and an invoice is not said
    # to "reconcile" while something on it is still waiting on a human.
    if findings:
        text = get_client().summarize_findings(state["invoice"].get("invoice_id"), findings)
    elif review:
        text = "No confident discrepancies."
    else:
        text = "No discrepancies found; invoice reconciles to contract."
    if review:
        text = f"{text} {_review_note(review)}"
    state["summary"] = text
    return state


@lru_cache(maxsize=1)
def build_graph():
    """Compile the pipeline. Cached: the graph is stateless, so one compiled
    instance serves every invoice in the process."""
    g = StateGraph(AuditState)
    g.add_node("extract", node_extract)
    g.add_node("classify", node_classify)
    g.add_node("audit", node_audit)
    g.add_node("triage", node_triage)
    g.add_node("report", node_report)
    g.add_edge(START, "extract")
    g.add_edge("extract", "classify")
    g.add_edge("classify", "audit")
    g.add_edge("audit", "triage")
    g.add_edge("triage", "report")
    g.add_edge("report", END)
    return g.compile()


def run_graph(rt, invoice):
    """Run the pipeline and return (the invoice as audited, the final state).
    For callers that need to see how each line was read (the eval harness)."""
    if not isinstance(invoice, dict):
        raise TypeError("an invoice must be a JSON object")
    # The pipeline annotates lines as it goes (refs, normalized codes). It works
    # on its own copy so the caller's invoice is exactly what they passed in.
    invoice = copy.deepcopy(invoice)
    out = build_graph().invoke({"rt": rt, "invoice": invoice, "classified": {},
                                "audit": {}, "review_queue": [], "summary": ""})
    return invoice, out


def as_record(invoice, out):
    """The audit record for one invoice, from the pipeline's final state."""
    review = out["review_queue"]
    return {
        "invoice_id": invoice.get("invoice_id"),
        "findings": out["audit"]["findings"],
        "total_overbilled": out["audit"]["total_overbilled"],
        "review_queue": review,
        # dollars a reviewer could still recover — held back, not claimed
        "review_total": round(sum(f["dollar_impact"] for f in review
                                  if f["dollar_impact"] > 0), 2),
        "summary": out["summary"],
    }


def run_one(rt, invoice):
    """Audit one invoice end to end. The single entry point every caller uses
    (batch runner, golden oracle, demo, tests), so they can't drift apart."""
    return as_record(*run_graph(rt, invoice))
