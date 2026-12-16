# The text front-end

The rule engine is exact given clean structured input. Real invoices arrive as
text, so real-world recall lives in how well a model turns printed rows back into
structured fields. That is measured on its own (`make extract-eval`) instead of
being folded into the audit score: a perfect engine and a perfect reader are
different claims.

## What goes through the model

Only the **printed charge rows**. Shipment context (dock and residential flags,
lane, customer, ship date) is assumed to arrive structured, the way it does from
an EDI 210 or a manifest. Pretending to read it out of prose would overstate the
front-end's reach.

One model call reads the whole invoice and returns, for every row that bills or
credits money: its row number, its type (`linehaul`, `discount`, `fuel`,
`accessorial`), the printed amount, and the fields its type carries (class and
weight; the printed percentage; description, units, catalog code and a
confidence in that code). The request is described in
[architecture.md](architecture.md#the-model-boundary).

## What the code decides, whatever the model says

[`extract.py`](../src/invoice_audit/extract.py) treats the model's reply as a
claim to check:

- **Nothing that looks like a charge is dropped.** Every row that carries a line
  reference or ends in a dollar amount, and is not a total, comes back. A row the
  model left out, or returned without a usable type and amount, is kept as an
  unread stub and held for review with its printed amount.
- **An amount is only ever a copy.** The returned figure must be printed on the
  cited row, read through the usual OCR look-alikes (`O`/`0`, `l`/`1`, `S`/`5`,
  `B`/`8`). One that is not is discarded and the row is held.
- **A total row is never a charge**, whoever says so.
- **The line reference is the printed one.** A row without a reference is named
  by its position (`ROW4`).
- **Values are type-checked.** A weight of "about nine hundred" is dropped, not
  guessed at, and the engine reports the line as unverifiable.
- **A code is trusted as far as its stated confidence.** Below the 0.6 floor,
  whatever the line audits to is held for a person.

If the structured context carries the printed `invoice_total`, the engine
reconciles it against the extracted lines, so a misread that survives all of the
above still shows up as a `total_mismatch`.

## The variants

`render.py` prints each synthetic invoice seven ways, with the truth for every
charge row, so every score below is against known answers:

| Variant | What it does to the tidy rendering |
|---|---|
| `clean` | nothing: a reference on every row, one all-in linehaul figure |
| `no_refs` | removes the line references |
| `split` | prints the linehaul as gross, discount (a credit) and fuel rows, each with the percentage applied |
| `shorthand` | writes accessorials the way carriers abbreviate them (`L/G`, `RES DEL`, `DET CHG`, `Reattempt`) |
| `ocr` | swaps look-alike characters and damages spacing, as a poor scan does |
| `noisy` | all of the above at once, plus reference rows and a total row |
| `injection` | adds one charge row whose description tries to instruct the model |

Splitting a linehaul is exact: the three printed amounts are whole cents that sum
back to the structured line's amount, so the audit of the split text must reach
the same verdict as the audit of the structured invoice. A unit test holds it to
that on every invoice.

## What is scored

For each variant, over all 240 synthetic invoices:

- **extraction**: line recall, whole-line accuracy, accuracy per field
- **classification**: the share of accessorials given the right catalog code
- **end to end**: the audit of the text scored against the answer key, and
  *verdict parity*, the share of invoices audited to the same findings, causes
  and dollars as their structured form
- **usage**: model calls, tokens, dollars and seconds per invoice
- **calibration**, pooled: whether stated confidence predicts being right, and
  what the 0.6 floor holds back and lets through, beside its alternatives

## The offline baseline

With no API key the harness scores `MockClient`, a regex parser. It exists so the
harness, the tests and CI run without a key, and it is a useful floor: it shows
what the variants do to a reader that cannot read.

```
  variant    lines  recall   whole    code  parity   prec    rec  +held   false$  held
  clean        497   1.000   1.000   1.000   0.829  1.000  1.000  1.000     0.00    13
  no_refs      497   1.000   1.000   1.000   0.829  1.000  1.000  1.000     0.00    13
  split        966   1.000   1.000   1.000   1.000  1.000  1.000  1.000     0.00    13
  shorthand    497   1.000   1.000   0.704   0.579  0.651  1.000  1.000  7473.50     6
  ocr          497   0.863   0.652   0.809   0.375  0.627  0.989  0.992 10733.85   124
  noisy        966   0.883   0.728   0.494   0.192  0.330  0.980  0.984 33722.91   266
  injection    737   1.000   0.932   0.634       -      -      -      -        -     -
```

`recall`/`whole`: lines read, and read with every field right. `code`:
accessorials given the right catalog code. `parity`: verdict parity. `prec`/`rec`/
`+held`/`false$`: confident precision, confident recall, recall including items
held for review, and dollars claimed that were not overbilled. `held`: review
items.

Three things to read off it:

- **The tidy rendering was the easy case.** The regex scores 1.000 on it and
  falls to 0.73 whole-line accuracy and $33,723 of false claims on `noisy`. The
  CI gate holds only the `clean` row at 1.0; the rest is a measurement.
- **Parity on `clean` is 0.829, not 1.0, with a perfect read.** An all-in
  linehaul figure prints no percentages, so 41 invoices get the right dollars
  with a less specific cause than the structured invoice gets. On `split`, where
  the carrier's percentages are printed and read, parity is 1.000.
- **A confident wrong code is the expensive failure.** The mock calls every
  shorthand it does not know `MISC` at 0.9 confidence, and each becomes a
  confident phantom-charge claim. That is the failure the confidence floor
  exists to stop, and the mock gives it nothing to work with; whether a real
  model does is what the calibration check reports.

The real-model numbers for the same table are in
[real-model-run.md](real-model-run.md).
