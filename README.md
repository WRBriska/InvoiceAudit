# Freight Invoice Auditor

[![eval](https://github.com/WRBriska/InvoiceAudit/actions/workflows/eval.yml/badge.svg)](https://github.com/WRBriska/InvoiceAudit/actions/workflows/eval.yml)

Audits LTL freight invoices against contract terms, flags overbilling with the
exact dollar impact, and **routes what it isn't sure about to a human instead of
guessing**. Built on LangGraph around one rule: the language model reads the
invoice, and deterministic Python does every calculation.

It ships with a synthetic-data generator, a labeled evaluation set, an
independent hand-labeled oracle, and a fault-injection tool, so each claim below
is reproducible with one command. CI re-runs all of it on every pull request and
fails the build if quality regresses.

```bash
make install-dev   # the package, plus pytest, ruff and mypy
make all           # generate data -> audit -> score -> check against the oracle
make test          # unit tests
make check         # everything CI runs
```

No `python3` launcher (e.g. Windows)? Append `PYTHON=python` to any target.

## See it run

`INV-2026-00000` is billed `$731.14` of linehaul on lane CHI-DEN. The engine
recomputes the contract figure (rate → minimum → 55% discount → 28.5% fuel) at
`$618.79`, flags the difference, and says why: re-rating the shipment at the
wrong weight break lands on the billed amount to the cent.

```json
{
  "line_ref": "L1",
  "type": "linehaul_overcharge",
  "charged": 731.14,
  "expected": 618.79,
  "dollar_impact": 112.35,
  "explanation": "Linehaul exceeds contracted rate/discount/fuel for stated class & weight. Charge reproduces when rated with break 5C at $43.60/cwt (stated weight 2900 lb belongs in 1M at $36.90/cwt).",
  "confidence": "high",
  "cause": "weight_break_error"
}
```

When a charge is ambiguous it is held, not asserted. A second detention line
could be a duplicate or a real second event, so it goes to the review queue, and
the summary reads `No confident discrepancies. Held for human review:
duplicate_charge on A2 (up to $255.00).` `make extract-demo` shows the same
invoice as carrier-style text, read back and audited to the same dollars.

## Design

Freight invoices are overbilled in ways that look normal: a charge this
customer's contract waives, a discount not applied, fuel rated against the wrong
week. Catching those means checking each line against the contract, which is
arithmetic, and LLMs are good at reading and bad at arithmetic. So:

| Stage | Owner |
|---|---|
| read printed rows into structured fields; name each charge | **LLM**, one call per invoice |
| compute expected charges, compare, diagnose the cause | **deterministic Python** |
| send low-confidence findings to a human | **deterministic** |
| write the summary | **deterministic** (the LLM on request) |

```
extract ─▶ classify ─▶ audit ─▶ triage ─▶ report
 [LLM]      [LLM]       [det]    [det]     [det]
```

A structured line that already carries a catalog code is never sent to a model.
On the text path the reply is constrained to a JSON schema, carrier text is
fenced off as data, and an amount the model returns is discarded unless it is
printed on the row it cites.

It catches eight discrepancy types and their combinations (`rate_overcharge`,
`weight_break_error`, `fuel_surcharge_error`, `discount_error`,
`unauthorized_accessorial`, `waived_charge_violation`, `duplicate_charge`,
`phantom_accessorial`), names the misapplied term for each linehaul variance, and
audits fuel and discount whether they are inside the linehaul figure or billed as
their own rows. Details: [docs/architecture.md](docs/architecture.md).

## Results

**The rule engine**, on 240 synthetic invoices carrying 128 planted errors and 31
valid-but-unusual decoys (`make all`):

```
  Precision (confident)      1.000
  Recall (confident)         1.000
  Dollar-recovery accuracy   0.974  ($12,977 / $13,327 overbilled)
      held for review        $350      falsely claimed  $0
  Diagnosis accuracy         1.000  (124 / 124 caught errors, right cause)
  False positives on decoy (valid-but-unusual) lines: 0
```

The $350 gap is four ambiguous duplicate charges held for review by design.
These answer keys share the engine's pricing formula, so a 34-invoice golden set
with hand-derived dollars checks the engine independently, and `make faults`
plants 62 deliberate bugs to show which safety net catches each.
Details: [docs/evaluation.md](docs/evaluation.md).

**The text front-end** is scored separately, on seven renderings of each invoice
(`make extract-eval`). Offline that scores a regex parser, which is a baseline,
not a model result:

```
  variant     lines read whole   right code   same verdict   falsely claimed
  clean             1.000           1.000          0.829              $0
  split             1.000           1.000          1.000              $0
  shorthand         1.000           0.704          0.579          $7,474
  ocr               0.652           0.809          0.375         $10,734
  noisy             0.728           0.494          0.192         $33,723
```

The tidy rendering was the easy case; the noisy ones are what a reader has to
survive. **The real-model run has not been published yet**: the harness is ready
and reports extraction and classification accuracy, cost and latency per
invoice, and a calibration check on the 0.6 confidence cutoff, but it needs a
working API key. See [docs/real-model-run.md](docs/real-model-run.md) and
[docs/text-front-end.md](docs/text-front-end.md).

## Auditing your own invoices

```bash
invoice-audit --invoices mine.jsonl --out mine_audits.jsonl --csv findings.csv
```

Input is one JSON invoice per line, either with structured `lines` or with
`raw_text` plus the shipment context. The command prints a batch summary and can
export one CSV row per finding with a `status` of `claim` (confident
overbilling), `review` (held for a human) or `info` (a confident undercharge).
`--rates` points at a different contract table; the table is validated before
anything is audited. One bad record never costs the batch: it becomes an
`audit_error` review item, and `--strict` makes the run exit nonzero.

Runs offline by default through a deterministic mock client. Set
`ANTHROPIC_API_KEY` to route reading and classification through Claude
(`claude-haiku-5-5` at low effort; override with `INVOICE_AUDIT_MODEL` and
`INVOICE_AUDIT_EFFORT`).

## Repo layout and docs

```
src/invoice_audit/   the engine (pricing.py), the client, the text reader, the graph,
                     the CLI, the generator, the scorers, and data/ (contract + golden set)
tests/               647 unit tests
docs/                the long form of everything above
```

[Architecture](docs/architecture.md) ·
[Evaluation](docs/evaluation.md) ·
[Text front-end](docs/text-front-end.md) ·
[Real-model run](docs/real-model-run.md) ·
[Roadmap](docs/roadmap.md)

All data is synthetic: no real invoices, rates, or customers. MIT licensed; see
[LICENSE](LICENSE).
