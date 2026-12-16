"""
fault_injection.py — break the code on purpose and see who notices.

A suite that has only ever passed proves little: nobody has seen whether it CAN
fail. This script plants one deliberate bug at a time in a throwaway copy of the
repo (the working tree is never touched) and asks three independent safety nets
whether they notice:

  tests      the unit tests                          python -m pytest
  golden     the hand-labeled independent oracle     evaluate_golden.py
  scorecard  the synthetic eval at CI's thresholds   generate -> audit -> evaluate

The faults come in two families:

  single   one bug in one file: a rule dropped, a guard removed, a boundary moved.
  shared   the same wrong belief about the contract written into BOTH the engine
           and the generator that writes the answer keys. The synthetic scorecard
           cannot see these by construction — its keys and its auditor are wrong
           together, so they still agree. This family is the measured form of the
           claim that 1.000 on the scorecard means "self-consistent" while 1.000
           on the golden set means "correct".

    python -m invoice_audit.fault_injection                    # every fault (several minutes)
    python -m invoice_audit.fault_injection --family shared    # only the shared-formula faults
    python -m invoice_audit.fault_injection --only waiver      # faults whose name contains "waiver"
    python -m invoice_audit.fault_injection --list             # name the faults and exit

Exits nonzero if a fault no longer applies to the source (the list has gone
stale; tests/test_fault_injection.py catches that on every test run), if a fault
slips past every net, or if a shared fault slips past the golden oracle, whose
whole job is to catch exactly those.

Runs offline: ANTHROPIC_API_KEY is withheld from everything it launches, so it
never makes a model call.

The faults were picked by hand, one per rule worth having. Read the result as
"each of these rules has something that fails without it", not as an estimate of
how much of the code is covered.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections import namedtuple

from . import check_gate

ROOT = os.path.dirname(os.path.abspath(__file__))      # the package: what gets mutated
REPO = os.path.dirname(os.path.dirname(ROOT))            # the checkout: tests/ live here
PACKAGE = os.path.join("src", "invoice_audit")           # the package, inside a copy
DATA = ("rate_table.json", "golden_invoices.jsonl", "golden_truth.jsonl")
OWN_TEST = "test_fault_injection.py"
NETS = ("tests", "golden", "scorecard")
TIMEOUT = 600   # seconds per process; a fault may hang the code, which is not a pass

# edits: [(file, text to find, text to put there, how many times it must occur)]
Fault = namedtuple("Fault", "family name edits")


class StaleFault(Exception):
    """A fault's pattern no longer matches the source it was written against."""


def single(name, file, old, new):
    return Fault("single", name, [(file, old, new, 1)])


def shared(name, *edits):
    return Fault("shared", name, list(edits))


P, G = "pricing.py", "generate_invoices.py"
GRAPH, EXTRACT, RUNNER = "audit_graph.py", "extract.py", "run_audit.py"
SCORER, ORACLE = "evaluate.py", "evaluate_golden.py"
FLOOR = 'rt["tariff"]["minimum_charge"]'

FAULTS = [
    # ---- the linehaul formula -------------------------------------------------
    single("minimum-charge floor dropped", P,
           f"base = max((weight_lb / 100.0) * cwt, {FLOOR})",
           "base = (weight_lb / 100.0) * cwt"),
    single("fuel charged on the pre-discount base", P,
           "return round(discounted * (1 + fuel_pct), 2)",
           "return round(discounted + base * fuel_pct, 2)"),
    single("customer discount ignored", P,
           "discounted = base * (1 - disc)", "discounted = base"),
    single("linehaul truncated to the cent, not rounded", P,
           "return round(discounted * (1 + fuel_pct), 2)",
           "return int(discounted * (1 + fuel_pct) * 100) / 100"),
    single("a weight break excludes its own first pound", P,
           'if b["min_lb"] <= weight_lb < b["max_lb"] + 1:',
           'if b["min_lb"] < weight_lb < b["max_lb"] + 1:'),
    single("fuel looked up a week early", P,
           'return f"{y}-W{w:02d}"', 'return f"{y}-W{w - 1:02d}"'),
    single("tolerance widened from $0.50 to $5", P,
           "TOLERANCE = 0.50 ", "TOLERANCE = 5.00 "),
    single("a bill exactly at tolerance judged on floating-point noise", P,
           "if abs(_diff(charged, exp)) <= TOLERANCE:", "if abs(charged - exp) <= TOLERANCE:"),

    # ---- accessorial rules ----------------------------------------------------
    single("free allowances ignored", P,
           'billable = max(0, units - cust.get("free_allowances", {}).get(code, 0))\n'
           '    if acc.get("basis") == "per_unit":',
           'billable = units\n    if acc.get("basis") == "per_unit":'),
    single("waivers ignored", P,
           'if code in cust.get("waived_accessorials", []):\n        return 0.0, "waived"',
           'if False:\n        return 0.0, "waived"'),
    single("flat charge multiplied by its units", P,
           'return (round(acc["rate"], 2) if billable > 0 else 0.0), "ok"',
           'return round(acc["rate"] * billable, 2), "ok"'),
    single("unknown shipment flag read as false", P,
           "return value if isinstance(value, bool) else None",
           "return value if isinstance(value, bool) else False"),
    single("one unknown flag blocks a definite basis", P,
           "        if verdict is True:\n            return True\n"
           "        if verdict is None:\n            unknown.append(reads)",
           "        if verdict is None:\n            unknown.append(reads)\n"
           "        if verdict is True and not unknown:\n            return True"),
    single("repeat accessorial asserted, not held for review", P,
           'f"verify it reflects a distinct event.", confidence="low")',
           'f"verify it reflects a distinct event.", confidence="high")'),
    single("repeat linehaul not noticed", P,
           '    if first_ref != ref:\n        return _finding(ref, "duplicate_charge", charged, 0.0,\n'
           '                        f"Linehaul',
           '    if False:\n        return _finding(ref, "duplicate_charge", charged, 0.0,\n'
           '                        f"Linehaul'),
    single("excess units asserted, not held for review", P,
           'f"{units:g} units; verify each unit reflects a distinct event.",\n'
           '                        confidence="low")',
           'f"{units:g} units; verify each unit reflects a distinct event.",\n'
           '                        confidence="high")'),

    # ---- root-cause diagnosis -------------------------------------------------
    single("diagnosis limited to one misapplied term", P,
           "MAX_SWAPS = 2 ", "MAX_SWAPS = 1 "),
    single("printed evidence not preferred over inference", P,
           "hits.append((sum(not o.printed for o in swaps), len(swaps), swaps))",
           "hits.append((0, len(swaps), swaps))"),
    single("a tie between two explanations broken by picking one", P,
           '        if len(stories) > 1:\n            return "ambiguous"',
           '        if False:\n            return "ambiguous"'),
    single("printed terms not taken at face value", P,
           '    if stated:\n        lead = ("The invoice prints "',
           '    if False:\n        lead = ("The invoice prints "'),
    single("carrier-printed percentages ignored", P,
           "return v if _is_number(v) and 0 <= v < 1 and abs(v - contract) > 1e-9 else None",
           "return None"),

    # ---- refusing to judge ----------------------------------------------------
    single("an unread line judged anyway", P,
           'if line.get("unread_reason"):', "if False:"),
    single("invoice total never reconciled", P,
           "if abs(gap) >= 0.01:", "if False:"),
    single("unreadable invoice total skipped in silence", P,
           "if total is not None and not _is_number(total):", "if False:"),
    single("invoice with no lines passes as clean", P,
           'findings.append(_unverifiable_invoice("it carries no line items"))', "pass"),
    single("NaN and Infinity accepted as amounts", P,
           "        return math.isfinite(v)          # NaN",
           "        return True          # NaN"),
    single("lines sharing a ref not told apart", P,
           "        while ref in seen:", "        while False:"),

    # ---- fuel and discount billed as their own lines ---------------------------
    single("a fuel line audited apart from its linehaul", P,
           "composites, absorbed, held = linehaul_components(lines, refs)",
           "composites, absorbed, held = {}, set(), {}"),
    single("a fuel line folded into one of several linehauls", P,
           "    if len(hauls) != 1:", "    if not hauls:"),
    single("a discount line added to the bill", P,
           'return -abs(amount) if line.get("type") == "discount" else amount', "return amount"),
    single("the percentage printed on a fuel line dropped", P,
           "            haul[field] = own[0][field]", "            pass"),

    # ---- the graph ------------------------------------------------------------
    single("the extractor's confidence in its own code ignored", GRAPH,
           'conf[ref] = _confidence(line["code_confidence"])', "conf[ref] = 1.0"),
    single("low-confidence classification not diverted to review", GRAPH,
           'low_classify = conf.get(f["line_ref"], 1.0) < CONFIDENCE_FLOOR',
           "low_classify = False"),
    single("shaky classification that audits clean passed in silence", GRAPH,
           "        if c < CONFIDENCE_FLOOR and ref not in flagged:", "        if False:"),
    single("failed classification judged anyway", GRAPH,
           "if not isinstance(new_code, str) or new_code == UNCLASSIFIED:", "if False:"),
    single("unsure phantom promoted to a confident claim", GRAPH,
           "conf[ref] = _confidence(c)",
           "conf[ref] = 1.0 if new_code not in catalog else _confidence(c)"),
    single("classifier confidence not sanity-checked", GRAPH,
           "return float(c) if usable else 0.0", "return c"),
    single("summary says 'reconciles' while items are held", GRAPH,
           'text = "No confident discrepancies."',
           'text = "No discrepancies found; invoice reconciles to contract."'),
    single("pipeline edits the caller's invoice", GRAPH,
           "invoice = copy.deepcopy(invoice)", "invoice = invoice"),

    # ---- extraction -----------------------------------------------------------
    single("printed row without a line ref dropped", EXTRACT,
           'if money is not None or (has_ref and "|" not in raw):',
           'if has_ref and (money is not None or "|" not in raw):'),
    single("an amount that is not printed on the row accepted", EXTRACT,
           "    if not _copied(amount, raw):", "    if False:"),
    single("a total row read as a charge", EXTRACT,
           "        if _is_total_row(raw):\n            continue", "        if False:\n            continue"),
    single("the reader's line ref trusted over the printed one", EXTRACT,
           'line = {"ref": printed_ref.group(1).upper() if printed_ref else f"ROW{n}", "row": n}',
           'line = {"ref": fields.get("ref") or f"ROW{n}", "row": n}'),
    single("non-finite numbers from the model accepted", EXTRACT,
           "return n if math.isfinite(n) else None", "return n"),

    # ---- the batch runner -----------------------------------------------------
    single("failed record reported as a clean invoice", RUNNER,
           '"review_queue": [item], "review_total": 0.0,',
           '"review_queue": [], "review_total": 0.0,'),
    single("--strict does nothing", RUNNER,
           "        if args.strict:\n            return 1", "        if False:\n            return 1"),
    single("CSV formula guard removed", RUNNER,
           'return "\'" + value', "return value"),

    # ---- the scorer, the generator and the oracle themselves ------------------
    single("scorer nets undercharges into recovered dollars", SCORER,
           "            if impact > 0:\n                over_planted += impact",
           "            if True:\n                over_planted += impact"),
    single("scorer compares compound causes as strings", SCORER,
           'return set(reported.split("+")) == set(planted.split("+"))',
           "return reported == planted"),
    single("scorer counts a held item as a miss", SCORER,
           "            elif ref in review:", "            elif False:"),
    single("a score one short of perfect rounded up to 1.000", SCORER,
           "    return 0.999 if r >= 1.0 and part < whole else r", "    return r"),
    single("generator prices a flat charge per unit", G,
           'return round(acc["rate"], 2) if billable_units > 0 else 0.0  # one fee, not per unit',
           'return round(acc["rate"] * billable_units, 2)'),
    single("oracle ignores the finding type", ORACLE,
           'if "type" in want and finding["type"] != want["type"]:', "if False:"),
    single("oracle ignores the cause", ORACLE,
           'if set(got.split("+")) != set(want["cause"].split("+")):', "if False:"),

    # ---- the same wrong belief in the engine AND in the generator --------------
    # Each is applied to every copy of the formula, so the planted invoices and
    # the auditor stay perfectly consistent with each other — and both wrong.
    shared("no minimum-charge floor",
           (P, f"    base = max((weight_lb / 100.0) * cwt, {FLOOR})",
               "    base = (weight_lb / 100.0) * cwt", 1),
           (G, f"    base = max(base, {FLOOR})", "    pass", 1),
           (G, f'max((s["weight_lb"] / 100.0) * wrong_rate, {FLOOR})',
               '((s["weight_lb"] / 100.0) * wrong_rate)', 1),
           (G, f'max((s["weight_lb"] / 100.0) * cwt, {FLOOR})',
               '((s["weight_lb"] / 100.0) * cwt)', 2)),
    shared("fuel charged on the pre-discount base",
           (P, "    return round(discounted * (1 + fuel_pct), 2)",
               "    return round(discounted + base * fuel_pct, 2)", 1),
           (G, "    fuel = discounted * fuel_pct", "    fuel = base * fuel_pct", 1),
           (G, "charged = round(base * (1 - disc) * (1 + fuel_pct), 2)",
               "charged = round(base * (1 - disc) + base * fuel_pct, 2)", 1),
           (G, 'charged = round(lh["discounted"] * (1 + wrong_pct), 2)',
               'charged = round(lh["discounted"] + lh["base"] * wrong_pct, 2)', 1),
           (G, "charged = round(base * (1 - wrong_disc) * (1 + fuel_pct), 2)",
               "charged = round(base * (1 - wrong_disc) + base * fuel_pct, 2)", 1),
           (G, "charged = round(base * (1 - disc) * (1 + fuel), 2)",
               "charged = round(base * (1 - disc) + base * fuel, 2)", 1)),
    shared("a weight break excludes its own first pound",
           (P, 'if b["min_lb"] <= weight_lb < b["max_lb"] + 1:',
               'if b["min_lb"] < weight_lb < b["max_lb"] + 1:', 1),
           (G, 'if b["min_lb"] <= weight_lb <= b["max_lb"]:',
               'if b["min_lb"] < weight_lb <= b["max_lb"]:', 1)),
    shared("linehaul truncated to the cent, not rounded",
           (P, "    return round(discounted * (1 + fuel_pct), 2)",
               "    return int(discounted * (1 + fuel_pct) * 100) / 100", 1),
           (G, '        "total": round(total, 2),', '        "total": int(total * 100) / 100,', 1)),
    shared("free allowances ignored",
           (P, 'billable = max(0, units - cust.get("free_allowances", {}).get(code, 0))',
               "billable = max(0, units)", 1),
           (P, "    billable = max(0, units - free)", "    billable = max(0, units)", 1),
           (G, "billable_units = max(0, units - free)", "billable_units = max(0, units)", 1)),
    shared("flat charge multiplied by its units",
           (P, '        return (round(acc["rate"], 2) if billable > 0 else 0.0), "ok"',
               '        return round(acc["rate"] * billable, 2), "ok"', 1),
           (G, '        return round(acc["rate"], 2) if billable_units > 0 else 0.0'
               "  # one fee, not per unit",
               '        return round(acc["rate"] * billable_units, 2)', 1)),
    shared("per-unit charge billed as one flat fee",
           (P, '        return round(acc["rate"] * billable, 2), "ok"',
               '        return (round(acc["rate"], 2) if billable > 0 else 0.0), "ok"', 1),
           (G, '    return round(acc["rate"] * billable_units, 2)',
               '    return round(acc["rate"], 2) if billable_units > 0 else 0.0', 1)),
    shared("'either end' validity rule read as 'both ends'",
           (P, "        if verdict is True:\n            return True\n"
               "        if verdict is None:\n            unknown.append(reads)",
               "        if verdict is False:\n            return False\n"
               "        if verdict is None:\n            unknown.append(reads)", 1),
           (P, "f\"or not true/false ({', '.join(unknown)})\")\n    return False",
               "f\"or not true/false ({', '.join(unknown)})\")\n    return True", 1),
           (G, "    return any(checks.get(v, False) for v in valid_for)",
               "    return all(checks.get(v, False) for v in valid_for)", 1)),
]


def source(file):
    """A source file as it stands in the working tree (newlines normalized)."""
    with open(os.path.join(ROOT, file), encoding="utf-8") as f:
        return f.read()


def mutate(fault):
    """The fault applied to the real source, as {file: mutated text}. Nothing is
    written. Raises StaleFault if a pattern doesn't occur exactly as often as the
    fault expects — the code has moved on and the fault must be rewritten."""
    texts: dict[str, str] = {}
    for file, old, new, count in fault.edits:
        text = texts[file] if file in texts else source(file)
        found = text.count(old)
        if found != count:
            raise StaleFault(f"fault {fault.name!r} no longer applies: expected {count} "
                             f"occurrence(s) of {old!r} in {file}, found {found}")
        texts[file] = text.replace(old, new)
    return texts


def make_copy():
    """The code, tests and hand-written data in a fresh temporary directory."""
    if not os.path.isdir(os.path.join(REPO, "tests")):
        raise RuntimeError("fault injection needs a source checkout (tests/ not found); "
                           "it cannot run from an installed package")
    work = tempfile.mkdtemp(prefix="invoice-audit-faults-")
    os.makedirs(os.path.join(work, "tests"))
    os.makedirs(os.path.join(work, PACKAGE, "data"))
    shutil.copy(os.path.join(REPO, "pyproject.toml"), os.path.join(work, "pyproject.toml"))
    for name in sorted(os.listdir(ROOT)):
        if name.endswith(".py"):
            shutil.copy(os.path.join(ROOT, name), os.path.join(work, PACKAGE, name))
    for name in DATA:
        shutil.copy(os.path.join(ROOT, "data", name), os.path.join(work, PACKAGE, "data", name))
    for name in sorted(os.listdir(os.path.join(REPO, "tests"))):
        # This script's own test asserts that every fault still applies to the
        # source. In a copy that HAS a fault applied it would fail for that reason
        # alone, and every fault would look caught.
        if name.endswith(".py") and name != OWN_TEST:
            shutil.copy(os.path.join(REPO, "tests", name), os.path.join(work, "tests", name))
    return work


def _write(work, file, text):
    with open(os.path.join(work, PACKAGE, file), "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def ask_nets(work):
    """Does each net notice something wrong with the copy in `work`?
    Returns ({net: caught?}, the first failing unit test or '')."""
    # PYTHONPATH puts the copy's package ahead of any installed one: every net
    # must be judging the mutated code, not the working tree's.
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1",
               PYTHONPATH=os.path.join(work, "src"))
    env.pop("ANTHROPIC_API_KEY", None)      # offline: the mock client, no model calls

    def start(*args):
        return subprocess.Popen([sys.executable, *args], cwd=work, env=env, text=True,
                                encoding="utf-8", errors="replace",
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

    def finish(proc):
        try:
            out, _ = proc.communicate(timeout=TIMEOUT)
            return proc.returncode, out
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            return -1, ""

    # The unit tests and the oracle only read; they run alongside the pipeline.
    tests = start("-m", "pytest", "-q", "-x", "--tb=no", "-p", "no:cacheprovider")
    golden = start("-m", "invoice_audit.evaluate_golden")

    report_path = os.path.join(work, "eval_report.json")
    if os.path.exists(report_path):
        os.remove(report_path)              # never score a previous fault's report
    card_ok = all(finish(start(*step))[0] == 0 for step in (
        ("-m", "invoice_audit.generate_invoices"),
        ("-m", "invoice_audit.run_audit", "--strict", "--quiet"),
        ("-m", "invoice_audit.evaluate")))
    if card_ok:
        with open(report_path, encoding="utf-8") as f:
            report = json.load(f)
        card_ok = all(check_gate.passes(report.get(metric), op, want)
                      for metric, op, want in check_gate.GATES["eval_report.json"])

    tests_code, tests_out = finish(tests)
    golden_code, _ = finish(golden)
    first = next((line.split(" - ")[0].split(" ", 1)[1] for line in tests_out.splitlines()
                  if line.startswith(("FAILED ", "ERROR "))), "")
    return {"tests": tests_code != 0, "golden": golden_code != 0, "scorecard": not card_ok}, first


HEADINGS = {
    "single": "single faults (one bug, one file)",
    "shared": "shared faults (the same bug in the engine and in the generator)",
}


def run(faults, out=print):
    """Apply each fault in turn to a scratch copy. Returns [(fault, {net: caught?})]."""
    plan = [(fault, mutate(fault)) for fault in faults]   # stale? fail before the long part
    width = max(len(fault.name) for fault in faults) + 2
    work = make_copy()
    rows = []
    try:
        caught, first = ask_nets(work)
        if any(caught.values()):
            broken = ", ".join(net for net in NETS if caught[net])
            raise RuntimeError(f"the unmodified code already fails: {broken} {first}".strip())
        for family, heading in HEADINGS.items():
            group = [(fault, texts) for fault, texts in plan if fault.family == family]
            if not group:
                continue
            out(f"\n{heading}")
            out(f"  {'fault':{width}s} {'tests':7s} {'golden':7s} {'scorecard':9s}  first failing test")
            for fault, texts in group:
                for file, text in texts.items():
                    _write(work, file, text)
                try:
                    caught, first = ask_nets(work)
                finally:
                    for file in texts:
                        _write(work, file, source(file))
                rows.append((fault, caught))
                marks = [("CAUGHT" if caught[net] else "missed") for net in NETS]
                out(f"  {fault.name:{width}s} {marks[0]:7s} {marks[1]:7s} {marks[2]:9s}  {first}")
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return rows


def verdict(rows, out=print):
    """Print the tally. Returns the process exit code."""
    def caught(net, family=None):
        return sum(c[net] for fault, c in rows if family in (None, fault.family))

    out(f"\n{len(rows)} faults: " + ", ".join(f"{net} caught {caught(net)}" for net in NETS))
    for family in HEADINGS:
        n = sum(fault.family == family for fault, _ in rows)
        if n:
            out(f"  {family} ({n}): " + ", ".join(f"{net} {caught(net, family)}" for net in NETS))

    survivors = [fault.name for fault, c in rows if not any(c.values())]
    unseen = [fault.name for fault, c in rows if fault.family == "shared" and not c["golden"]]
    for name in survivors:
        out(f"SURVIVED every net: {name}")
    for name in unseen:
        out(f"SHARED FAULT the golden oracle did not catch: {name}")
    return 1 if survivors or unseen else 0


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Plant deliberate bugs in a scratch copy and see which safety net notices.")
    ap.add_argument("--family", choices=list(HEADINGS), help="only this family of faults")
    ap.add_argument("--only", metavar="TEXT", help="only faults whose name contains TEXT")
    ap.add_argument("--list", action="store_true", help="name the faults and exit")
    args = ap.parse_args(argv)

    chosen = [fault for fault in FAULTS
              if (not args.family or fault.family == args.family)
              and (not args.only or args.only.lower() in fault.name.lower())]
    if args.list:
        for fault in chosen:
            files = ", ".join(sorted({edit[0] for edit in fault.edits}))
            print(f"{fault.family:6s}  {fault.name}  [{files}]")
        return 0
    if not chosen:
        print("error: no fault matches", file=sys.stderr)
        return 2
    try:
        rows = run(chosen, out=lambda line: print(line, flush=True))
    except (StaleFault, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return verdict(rows)


if __name__ == "__main__":
    sys.exit(main())
