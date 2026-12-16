# Real-model run

**Status: not yet run.** The harness, the client and the command below are in
place and tested against a stubbed API, but the run itself has not been made:
the API key supplied for it was rejected by the API (`401 invalid x-api-key`).
No model numbers are published here until a run produces them. Every figure in
this repository that comes from `MockClient` is labeled as the regex baseline.

## Running it

```bash
make install-dev PYTHON=python
make generate PYTHON=python                 # the 240 invoices and their answer keys
export ANTHROPIC_API_KEY=...                # a valid key
make extract-eval-live PYTHON=python        # writes docs/results/real-model-run.json
```

That is 240 invoices in 7 renderings: about 1,680 read calls, one per invoice,
plus one classification call for the structured comparison. The default model is
`claude-haiku-5-5` at `low` effort. At its list price ($0.10 / $0.50 per million
tokens in / out) and roughly 1,000 tokens in and a few hundred out per invoice,
expect the whole run to cost well under a dollar; that is an estimate from the
prompt size, not a measurement. To score another model:

```bash
INVOICE_AUDIT_MODEL=claude-sonnet-5-5 make extract-eval-live PYTHON=python
```

(Claude Haiku 4.5 has no effort setting: add `INVOICE_AUDIT_EFFORT=none`.)

Start with a slice to confirm the key and the cost before the full run:

```bash
python -m invoice_audit.evaluate_extraction --limit 20 --variants clean,noisy --workers 4
```

## What the run reports

The report (printed, and written as JSON) answers the four questions this run
exists for:

| Question | Where it is in the report |
|---|---|
| **Extraction accuracy** | per variant: `line_recall`, `line_full_accuracy`, `field_accuracy`, `by_type` |
| **Classification accuracy** | per variant: `classification.accuracy`, and `confusions` (which code was read as which) |
| **Cost and latency per invoice** | per variant: `usage.cost_usd_per_invoice`, `usage.latency_seconds` (mean, p50, p95, max), `calls_per_invoice`, `failed_calls`, token counts |
| **Is 0.6 the right cutoff** | `calibration`: accuracy by confidence band, expected calibration error, and for each candidate cutoff how many readings it holds, how many of those were wrong, and how many wrong readings it lets through |

It also reports the end-to-end audit of the text against the answer key (confident
precision and recall, dollars falsely claimed, review-queue size), verdict parity
with the structured path, and the injection probe (hostile rows read as the plain
charge they are, and whether the rest of the invoice was still read correctly).

## Reading the calibration check

The floor earns its place only if the readings it holds back are wrong more often
than the ones it lets through. Three outcomes are possible, and the table tells
them apart:

- **The floor is doing work**: `held_that_were_wrong` is a large share of the
  wrong readings and `held_that_were_right` is small. Keep it.
- **The floor is never reached**: nothing is held at 0.6 and wrong readings pass
  with high stated confidence. Then the cutoff is not the control it appears to
  be; raise it to where the wrong readings start, or stop relying on stated
  confidence for this model.
- **The floor is too strict**: most of what it holds was right. Lower it, or
  accept the review cost knowingly.

The regex baseline is the second case by construction (it reports 0.9 for
everything), which is why its false claims on shorthand text are not held.

## What to update once it has run

Replace the status line above with the date, model and effort of the run, paste
the printed table, and add the model's row beside the regex baseline in
[text-front-end.md](text-front-end.md) and the README.
