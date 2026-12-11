"""
audit_graph.py — the LangGraph pipeline.

Nodes (LLM boundary marked):
  extract   [LLM*] structured invoice -> working lines      (*passthrough for JSON input)
  classify  [LLM ] normalize each line description -> code + confidence
  audit     [det ] deterministic pricing & rule checks  (pricing.audit_invoice)
  triage    [det ] downgrade/divert low-confidence findings to human review
  report    [LLM ] human-readable summary

State flows as a typed dict. The graph is intentionally linear and legible;
the value is in WHICH node owns money (only `audit`, and it never calls the LLM).
"""

from functools import lru_cache
from typing import TypedDict, List, Dict, Any
from langgraph.graph import StateGraph, START, END

import pricing
from llm_client import get_client, UNCLASSIFIED

CONFIDENCE_FLOOR = 0.6  # below this, a line's classification is not trusted


class AuditState(TypedDict):
    rt: Dict[str, Any]
    invoice: Dict[str, Any]
    classified: Dict[str, float]     # line_ref -> classification confidence
    audit: Dict[str, Any]
    review_queue: List[Dict[str, Any]]
    summary: str


def node_extract(state: AuditState) -> AuditState:
    # If the invoice arrives as messy text (a carrier PDF/text front-end), the LLM
    # parses its line items into structured fields here. If it's already structured
    # (the synthetic eval path), extraction is a passthrough — the audit numbers are
    # identical either way, by design.
    inv = state["invoice"]
    if "raw_text" in inv and "lines" not in inv:
        from extract import extract_lines_from_text
        inv["lines"] = extract_lines_from_text(inv["raw_text"])
    return state


def node_classify(state: AuditState) -> AuditState:
    llm = get_client()
    inv = state["invoice"]
    conf = {}
    catalog = sorted(c for c in state["rt"]["accessorials"] if not c.startswith("_"))
    for i, line in enumerate(inv["lines"]):
        line.setdefault("ref", f"#{i + 1}")   # same fallback ref the engine reports
        if line.get("type") != "accessorial":
            continue                    # nothing to classify; defaults to trusted
        ref = line["ref"]
        # A line that already carries a catalog code needs no language model. This
        # is what makes "the audit numbers don't depend on the LLM" literally true
        # for structured input: the model is never asked, so it can't disagree.
        if line.get("code") in catalog:
            conf[ref] = 1.0
            continue
        code, c = llm.normalize_line(line.get("description"), line.get("code"), catalog)
        line["code"] = code            # the normalized code the audit engine will use
        if code == UNCLASSIFIED:
            # Classification FAILED (API error / unusable reply). Nobody has read
            # this line, so whatever the engine says about it goes to review.
            conf[ref] = 0.0
        elif code not in catalog:
            # A line that maps to NO catalog code isn't ambiguous — it's a confident
            # phantom (charge with no contractual basis). Don't bury it in review.
            conf[ref] = 1.0
        else:
            conf[ref] = c
    state["classified"] = conf
    return state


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
    state["audit"]["findings"] = keep
    state["audit"]["total_overbilled"] = round(
        sum(f["dollar_impact"] for f in keep if f["dollar_impact"] > 0), 2)
    state["review_queue"] = review
    return state


def node_report(state: AuditState) -> AuditState:
    llm = get_client()
    state["summary"] = llm.summarize_findings(
        state["invoice"].get("invoice_id"), state["audit"]["findings"])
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


def run_one(rt, invoice):
    """Audit one invoice end to end. The single entry point every caller uses
    (batch runner, golden oracle, demo, tests), so they can't drift apart."""
    out = build_graph().invoke({"rt": rt, "invoice": invoice, "classified": {},
                                "audit": {}, "review_queue": [], "summary": ""})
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
