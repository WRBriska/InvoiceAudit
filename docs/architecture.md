# Design and architecture

## The problem

Freight and parcel invoices are overbilled constantly, and the expensive errors
aren't the obvious ones. A charge can look completely normal and still be wrong
because *this customer's contract* waives it, or because a discount wasn't applied,
or because fuel was rated against the wrong week. Catching those requires checking
each line against a contractual source of truth — not eyeballing it for anomalies.
An anomaly detector flags a weird-looking charge and waves through a normal-looking
one that violates the contract. That's backwards.

This system audits against the contract.

## Why hybrid (the one design decision that matters)

LLMs are good at reading messy language and bad at arithmetic. So the boundary is
drawn precisely:

| Stage | Owner | Why |
|---|---|---|
| extract messy line text → structured fields | **LLM** | language, not math |
| map free-text descriptions → catalog codes | **LLM** | fuzzy classification |
| compute expected charges, compare, flag | **deterministic Python** | money must be reproducible |
| triage low-confidence findings → human | **deterministic** | a verdict, not a vibe |
| write the one-line summary | **deterministic** by default; the LLM on request | the figures in it are the findings' own |

The payoff: **wrong arithmetic is structurally impossible.** The audit's numbers
don't depend on which model is plugged in, on temperature, or on a prompt. Swap the
LLM and the dollar figures are identical. That property is the point.

## Architecture

A linear LangGraph pipeline; the value is in *which* node owns money (only `audit`,
and it never calls the LLM).

```
extract ─▶ classify ─▶ audit ─▶ triage ─▶ report
 [LLM*]     [LLM*]      [det]    [det]     [det*]
```

- **extract** — passthrough for already-structured input. When an invoice
  arrives as raw text, the [text front-end](text-front-end.md) reads every
  printed row and classifies every accessorial in **one model call**.
- **classify** — names any accessorial line that still has no catalog code,
  again in one call for the whole invoice; a line that already carries a catalog
  code is never sent to a model. "Matches nothing in the catalog" is a reading
  like any other: it becomes a phantom-charge finding, asserted with exactly the
  confidence the model had in it.
- **audit** — `pricing.py`, the deterministic engine. Recomputes the contractually
  correct linehaul (rate → minimum → discount → fuel) and every accessorial
  (honoring waivers, free allowances, validity rules, and whether the contract
  bills it flat or per unit), reports variances, and
  [diagnoses the root cause](#root-cause-diagnosis) of each linehaul variance.
- **triage** — any finding resting on low classification confidence, or any finding
  that declares its own low confidence (a repeat charge that *might* be a real
  second event, a line the engine [couldn't verify](#when-the-engine-cant-tell)),
  is diverted to a review queue rather than asserted. So is a line that audits
  *clean* under a classification nobody is sure of.
- **report** — a one-line summary of the confident findings plus a note of
  what is held for review, both deterministic. Set `INVOICE_AUDIT_LLM_SUMMARY=1`
  to have the model phrase the findings instead; a clean invoice costs no model
  call either way.

So a text invoice costs exactly one model call, a structured invoice with
catalog codes costs none, and a structured invoice with unrecognized codes
costs one.

### The model boundary

The real client ([`llm_client.py`](../src/invoice_audit/llm_client.py)) is held
to "reads, never computes" by construction rather than by prompt alone:

- **Structured outputs.** Every reply is constrained to a JSON schema
  (`output_config.format`) with the contract's accessorial codes as an enum. A
  code that is not in the catalog and a reply that is not JSON cannot be
  returned, so neither is parsed around.
- **Carrier text is fenced as data.** Whatever a carrier printed sits in the
  user turn inside a tag that carries a random id drawn for that request; the
  instructions sit in the system prompt and say that nothing inside the tag is
  an instruction. A description cannot close the fence because it cannot know
  the id. The [injection probe](text-front-end.md#the-variants) measures whether
  this holds.
- **An amount is only ever a copy.** The figure the model returns must be
  printed on the row it cites. One that is not is thrown out and the row is held
  for review with the amount that *is* printed on it. The line reference is the
  one printed on the row, never the model's.
- **Failure is "nobody read this".** An API error, a refusal, or a reply cut
  off by `max_tokens` yields no lines; every printed charge row then reaches
  review as an unread stub with its amount.

### Fuel and discount as their own lines

Carriers usually print a linehaul as three rows: the gross charge, the discount
as a credit, and the fuel surcharge. The invoice model has a line type for each
(`linehaul`, `discount`, `fuel`), on the structured path and the text path alike.

The contract prices them as one thing (rate → minimum → discount → fuel), so the
engine audits them as one: the component amounts are summed into the linehaul
line, and a percentage printed on a component row is carried over as the
carrier's own statement of the term it applied. Summing printed amounts is the
only arithmetic involved. The finding lands on the linehaul line, lists the rows
it covers, and names the term that was wrong:

```json
{
  "line_ref": "L1",
  "type": "linehaul_overcharge",
  "charged": 226.18,
  "expected": 223.07,
  "dollar_impact": 3.11,
  "cause": "fuel_surcharge_error",
  "components": ["L1", "D1", "F1"],
  "explanation": "... Charge reproduces when rated with fuel at 31% (schedule for 2026-W19: 29.2%), as printed on the invoice. (Billed across lines L1, D1, F1; audited as their sum, $226.18.)"
}
```

A fuel or discount row can only be folded into exactly one readable linehaul
line. With none, or with several (a multi-class shipment), nothing on the
invoice says which freight the row belongs to, and a gross linehaul audited
alone would read as an overcharge, so every row involved goes to review instead.
An invoice with a single all-in linehaul line is audited exactly as before.

## What it catches

Eight discrepancy types, each requiring a different lookup — which is why this is an
agent and not a regex:

`rate_overcharge` · `weight_break_error` · `fuel_surcharge_error` ·
`unauthorized_accessorial` · `duplicate_charge` · `waived_charge_violation` ·
`discount_error` · `phantom_accessorial`

…and their combinations: two terms misapplied on one linehaul line are diagnosed
as a compound cause (`weight_break_error+discount_error`), and an invoice can carry
errors on several lines at once.

Plus a ninth labeled category in the eval set — **valid-but-unusual decoys**
(e.g. a legitimately high detention charge) — that the system must *not* flag.
They exist to make the false-positive metric mean something.

### Root-cause diagnosis

Knowing a linehaul is $112 over is half a dispute; the carrier will ask *which
term* was misapplied. So every linehaul variance carries a `cause`, found
deterministically. The engine re-rates the shipment under every combination of up
to two misapplied terms — another weight break; no discount, or the discount the
carrier printed; another week's fuel rate, or the rate the carrier printed — and
accepts a combination only if it reproduces the billed amount within two cents.
Three rules keep that honest:

- **Evidence outranks inference.** A percentage printed on the invoice is the
  carrier's own statement; "they must have used week 21's fuel" is a guess that
  happens to fit. Among the combinations that reproduce the bill, the one resting
  on the fewest guesses wins, then the one changing the fewest terms.
- **A tie is reported as a tie.** If two different stories fit equally well the
  cause is `ambiguous` and both are listed. The dollars never depended on it.
- **`rate_overcharge` is a remainder, and it comes with its number.** When nothing
  reproduces the bill, what the carrier printed is still taken at face value and
  the explanation says what is left over: *"The invoice prints a 52% discount
  (contract: 62%); on those terms the line rates to $191.87, and the remaining
  $39.34 implies a base rate of $60.13/cwt against the tariff's $49.90/cwt."*
  The engine never claims "everything else checked out"; it says exactly what it
  searched and what the bill implies.

Why two terms and not three: every extra hypothesis is another way for an ordinary
overcharge to land on a re-rated figure by coincidence, and a coincidence here is a
wrong accusation with a confident label on it. Measured on this tariff, over
200,000 arbitrary overcharges with nothing printed on the line, a one-term search
names a cause that isn't there on 0.02–0.08% of them (the range is three different
spreads of markup and weight), a two-term search on 0.08–0.38%, and a three-term
search on 0.10–0.40%. The cap is a judgment inside that trade, not something the
measurement dictates: two terms names the compound errors while keeping wrong
labels under 0.4%. A line with all three terms wrong is still caught, for the
right dollars; it gets the remainder treatment above.

### When the engine can't tell

"Routes what it isn't sure about to a human" has to hold for bad *inputs* too, not
just ambiguous charges. Each of these goes to the review queue instead of crashing
the batch, being silently passed, or being asserted on a guess:

| Situation | What happens |
|---|---|
| A line can't be priced — unknown lane or customer, a class or weight the extractor failed to read, a ship date outside the fuel schedule, an amount that is missing or not a finite number | `unverifiable_line`, with the specific missing input named; no expected value and no dollars are claimed |
| A shipment flag the charge depends on is missing, `null`, or not a real true/false (`"dock": "false"`) | `unverifiable_line` naming the flag. Unknown is never read as "no" — but one definite basis is enough: a liftgate is valid if *either* end definitely has no dock |
| The printed invoice total doesn't match the sum of its lines — typically a line the extractor dropped or misread | `total_mismatch` on the invoice; a total that can't be read at all is `unverifiable_total`, not a skipped check |
| A flat charge is billed for several units (a $95 liftgate ×2 at $190) | `excess_units`: the contract supports one fee, and whether the second is a real second event is a person's call |
| The same freight is billed twice — a second linehaul line for the same class and weight | `duplicate_charge`, held. A second line for a *different* class is a multi-class shipment and is rated on its own |
| The model's classification call *fails* (API error, unparseable reply, a code outside the catalog) | the line is marked unread and reported as such — a failed read is never promoted to a confident "phantom charge" |
| The model classifies a line but isn't sure (confidence below 0.6) | anything found on it is held, including an unsure "matches nothing". If it audits *clean* under the shaky code it is still held, as `unconfirmed_classification`: clean-if-the-guess-was-right isn't clean |
| The model returns nothing usable for a printed row, or leaves out a row that ends in a dollar amount | the row is kept as an unread stub and held for review, never judged and never dropped. The stub keeps its printed amount, so the invoice total still reconciles; the extraction eval counts a stub as unrecovered |
| The model returns an amount that is not printed on the row it cites | the reading is discarded and the row is held, with the amount that is printed on it |
| Fuel or a discount is billed on its own row and the invoice has no linehaul line, several, or one of the rows is unreadable | `unverifiable_line` on every row involved; a gross linehaul is never audited apart from its discount |
| The record has no line items | `unverifiable_invoice`. In a batch, a record that isn't a JSON object, or can't be parsed at all, becomes an `audit_error` item and the run carries on |

One refinement in the other direction: a repeat of a charge that is *valid on its
own* is ambiguous and deferred, but a repeat of a charge with no contractual basis
at all (waived, unauthorized, phantom) is wrong on every line it appears on and is
asserted each time.
