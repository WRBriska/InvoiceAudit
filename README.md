# Freight Invoice Auditor

[![eval](https://github.com/WRBriska/InvoiceAudit/actions/workflows/eval.yml/badge.svg)](https://github.com/WRBriska/InvoiceAudit/actions/workflows/eval.yml)

A production-shaped AI system that audits LTL freight invoices against contract
terms, flags overbilling with exact dollar impact, and **routes what it isn't sure
about to a human instead of guessing**. Built with LangGraph, with a deliberate
architectural rule: the language model never touches a number.

It ships with a synthetic-data generator, a labeled evaluation set, an eval harness,
and an **independent hand-labeled oracle** that catches even bugs shared between the
generator and the engine — so every claim below is reproducible with one command, and
**CI re-runs the whole pipeline on every pull request and every push to `main`, and
fails the build if quality regresses.**

```bash
make install   # langgraph + anthropic
make all       # generate data -> audit -> score -> check vs independent oracle
make golden    # run just the independent hand-labeled golden-set check
make test      # unit tests (after `make install-dev`)
make faults    # plant 54 bugs in a scratch copy; see which safety net catches each
```

No `python3` launcher (e.g. Windows)? Append `PYTHON=python` to any target.

## See it run

A real invoice making the full trip — structured fields in, deterministic verdict
out. `INV-2026-00000` is billed `$731.14` of linehaul on lane CHI-DEN; the engine
recomputes the contractually correct figure (rate → minimum → 55% discount →
28.5% fuel) at `$618.79`, flags the difference, and says *why* — re-rating the
shipment at the wrong weight break lands on the billed amount to the cent:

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

Carriers rarely get just one thing wrong. On `INV-2026-00210` two terms are
misapplied on the same line, and the diagnosis names both — one inferred from the
arithmetic, one read off the invoice itself:

```json
{
  "line_ref": "L1",
  "type": "linehaul_overcharge",
  "charged": 239.83,
  "expected": 142.22,
  "dollar_impact": 97.61,
  "explanation": "Linehaul exceeds contracted rate/discount/fuel for stated class & weight. Charge reproduces when rated with break L5C at $56.10/cwt (stated weight 620 lb belongs in 5C at $46.40/cwt) and a 47% discount (contract: 62%), as printed on the invoice.",
  "confidence": "high",
  "cause": "weight_break_error+discount_error"
}
```

And the part most "anomaly detectors" get wrong — declining to assert when a charge
is genuinely ambiguous. On another invoice, a second detention line *could* be a
duplicate or a real second event, so it goes to the review queue instead of to the
customer:

```json
{
  "line_ref": "A2",
  "type": "duplicate_charge",
  "charged": 255.0,
  "expected": 0.0,
  "dollar_impact": 255.0,
  "explanation": "DETENTION already billed on A1; repeat charge — verify it reflects a distinct event.",
  "confidence": "low"
}
```

The invoice's one-line summary says so too. It reads `No confident discrepancies.
Held for human review: duplicate_charge on A2 (up to $255.00).` — never "invoice
reconciles" while something on it is still waiting on a person.

`make extract-demo` shows the same invoice rendered as messy carrier-style text,
parsed back to these structured fields by the LLM, and audited to the identical
verdict — the [extraction front-end](#extraction-front-end) below.

---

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
| write the human-readable summary | **LLM** | language again |

The payoff: **wrong arithmetic is structurally impossible.** The audit's numbers
don't depend on which model is plugged in, on temperature, or on a prompt. Swap the
LLM and the dollar figures are identical. That property is the point.

## Architecture

A linear LangGraph pipeline; the value is in *which* node owns money (only `audit`,
and it never calls the LLM).

```
extract ─▶ classify ─▶ audit ─▶ triage ─▶ report
 [LLM*]     [LLM]       [det]    [det]     [LLM]
```

- **extract** — passthrough for already-structured input; runs the LLM
  [text-extraction front-end](#extraction-front-end) when an invoice arrives as
  raw text. Either way the audit numbers are identical.
- **classify** — normalizes each line description to a catalog code with a
  confidence. "Matches nothing in the catalog" is a reading like any other: it
  becomes a phantom-charge finding, asserted with exactly the confidence the model
  had in it.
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
- **report** — natural-language summary of the confident findings, plus a
  deterministic note of what is held for review. A clean invoice costs no model
  call at all.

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
| The model returns nothing usable for a printed row, or a row ends in a dollar amount but carries no line reference | the row is kept as an unread stub and held for review, never judged and never dropped. A ref-less row keeps its printed amount, so the invoice total still reconciles; the extraction eval counts a stub as unrecovered |
| The record has no line items | `unverifiable_invoice`. In a batch, a record that isn't a JSON object, or can't be parsed at all, becomes an `audit_error` item and the run carries on |

One refinement in the other direction: a repeat of a charge that is *valid on its
own* is ambiguous and deferred, but a repeat of a charge with no contractual basis
at all (waived, unauthorized, phantom) is wrong on every line it appears on and is
asserted each time.

## Evaluation

The generator plants known errors and emits a hidden answer key, so scoring is
exact. The set is 240 invoices: 200 carrying at most one planted error, and a
further 40 that each carry two — two terms wrong on one linehaul line (21 of
them), or errors on two different lines (19). That is 128 discrepant lines in
all, a line with two terms wrong counting once, plus 31 decoys:

```
  Precision (confident)      1.000
  Recall (confident)         1.000
  Recall (incl. deferred)    1.000
  F1                         1.000
  Dollar-recovery accuracy   0.974  ($12,977 / $13,327 overbilled)
      held for review        $350      falsely claimed  $0
  Undercharges (info only)   7 / 7 reported  (-$85, not netted against overbilling)
  Diagnosis accuracy         1.000  (124 / 124 caught errors, right cause)
  Two-discrepancy invoices   40 / 40 fully resolved
-------------------------------------------------------------------------
  TP=124  FP=0  FN=0  deferred=4
  False positives on decoy (valid-but-unusual) lines: 0
  Review queue: 13 items = 4 planted errors + 9 decoys + 0 other
-------------------------------------------------------------------------
  error type                              plant caught cause defer  miss
  discount_error                             14     14    14     0     0
  discount_error+fuel_surcharge_error         5      5     5     0     0
  duplicate_charge                            4      0     0     4     0
  fuel_surcharge_error                       15     15    15     0     0
  phantom_accessorial                        26     26    26     0     0
  rate_overcharge                            12     12    12     0     0
  rate_overcharge+discount_error              1      1     1     0     0
  rate_overcharge+fuel_surcharge_error        3      3     3     0     0
  unauthorized_accessorial                   15     15    15     0     0
  waived_charge_violation                    13     13    13     0     0
  weight_break_error                          8      8     8     0     0
  weight_break_error+discount_error           5      5     5     0     0
  weight_break_error+fuel_surcharge_error     7      7     7     0     0
```

The eval does five things a naive scorer doesn't:

- It counts the **review queue** as its own outcome — a deferred item is neither a
  confident catch nor a silent miss — and it counts what the queue *costs*. Nine of
  the thirteen held items are valid decoy charges a reviewer has to clear. Zero
  false claims is cheap if every doubtful line is simply handed to a person, so
  that price is on the scorecard instead of off it.
- It breaks recall down **by error type**, so a concentrated failure mode is
  visible instead of averaged away.
- It reports **dollar recovery over overbilling only**. A carrier undercharge is a
  discrepancy, and catching one is scored as a catch, but it isn't money to
  recover; netting it against overbilling would shrink both sides of the fraction
  and call the result a recovery rate.
- It scores the **diagnosis** — whether the cause reported for each caught error
  matches the type that was planted; for a line with two things wrong, both.
- It scores **two-discrepancy invoices as a unit**: resolved only if every planted
  error was caught with the right cause and nothing else was claimed.

Read the diagnosis number with the same care as the rest. Synthetic linehaul lines
print the discount and fuel percentages the "carrier" applied, which hands the
engine its strongest evidence; on the text path those fields aren't extracted, and
a discount or fuel error is only diagnosed when it matches no-discount or another
scheduled week exactly. Anything else is reported as the remainder —
`rate_overcharge`, with the base rate the bill implies — still caught, still the
right dollars, with a less specific label. Two golden cases (GOLD-010, GOLD-011)
are exactly that situation, on purpose.

### What this eval proves — and what it doesn't

It proves the **rule engine is complete and correct**: given clean extraction, the
deterministic logic catches every planted error across all eight types and their
combinations, and flags none of the decoys. That's the hybrid design delivering —
the numbers can't be wrong because the LLM never produces them.

It does **not** prove real-world end-to-end recall, because the inputs to the
*audit* are already structured. Real-world recall lives in the **extraction layer**:
how reliably the LLM turns a messy invoice into correct structured fields. That
layer now exists and is measured separately — see [Extraction front-end](#extraction-front-end).
Keeping the two scores apart is deliberate: a perfect rule engine and a perfect
extractor are different claims, and collapsing them would flatter both.

The dollar-recovery gap (0.974, not 1.0) is also intentional: the $350 difference
is the four duplicate-charge cases the system **declined to claim** without human
confirmation. Declining to assert overbilling on an ambiguous repeat charge is
correct behavior, not a miss.

### An independent oracle (so 1.000 means "correct," not "self-consistent")

There's a trap in the scorecard above worth calling out, because it's the kind of
thing that makes an eval lie. The answer keys are generated by `generate_invoices.py`,
which computes expected charges with the **same pricing formula the audit engine
runs**. So the dollar metrics are partly *circular*: a perfect score can mean "my two
copies of the formula agree," not "the engine is right." A shared bug — fuel applied
before the discount, a dropped minimum-charge floor — would corrupt the planted
invoices and the auditor identically and still score 1.000.

To break the circle there's a second, **independent** check
([`evaluate_golden.py`](evaluate_golden.py)): a small hand-labeled golden set
([`golden_invoices.jsonl`](golden_invoices.jsonl) +
[`golden_truth.jsonl`](golden_truth.jsonl)) whose expected dollars are **literals
derived by hand** — each with its arithmetic shown, and importing nothing from the
pricing code. The checker runs the *real* production graph over those invoices and
asserts it matches the literals. Here **1.000 means the engine matches ground
truth**, not another instance of its own formula.

The 34 cases (62 assertions) are chosen so a shared formula bug can't hide. They
cover every linehaul error type (rate, weight-break, fuel-week, discount) and three
shapes of two-terms-on-one-line (both printed, neither printed, one of each), all
four accessorial verdicts (phantom, unauthorized, waived, overcharge), every
accessorial code, each validity rule both met and unmet (and met from either end of
the shipment, where a rule reads both), free-allowance arithmetic,
flat-versus-per-unit billing, the minimum-charge floor, a weight-break boundary
(exactly 1000 lb), a multi-class shipment, and an informational undercharge — plus
clean and decoy lines that fail the moment a drifted number draws a phantom
finding. Each error case pins an exact hand-derived `expected` value, and clean
cases that *can't* be pinned that way (a wrong number there shows up as a silent
undercharge, not a finding) are paired with an overcharged twin that can.

The oracle pins **what** was found, not only how much. A waived charge and a
phantom charge both expect $0.00, and a dollars-only check can't tell them apart,
so each flagged line also asserts its finding `type`, and each diagnosable linehaul
its `cause`. The review paths are in the set too: a line on an unknown lane must be
held with *no* expected value (`null`, asserted as such), a `null` shipment flag
must hold the charge rather than deny it, a repeat linehaul must be held with its
dollars, and a total that doesn't add up is asserted at the invoice level.

And the oracle itself is checked. [`tests/test_golden_data.py`](tests/test_golden_data.py)
recomputes every linehaul figure in the set with a separate `Decimal`
implementation (its own weight-break and ISO-week lookups, nothing imported from
the pricing code), so a typo in a hand-derived literal fails a test instead of
being "fixed" by bending the engine to match.

### Breaking it on purpose

A suite that has only ever passed proves little: nobody has seen whether it *can*
fail. `make faults` plants 54 deliberate bugs, one at a time, in a throwaway copy
of the repo and records which safety net notices each one — the unit tests, the
golden oracle, or the synthetic scorecard held to CI's thresholds:

```
54 faults: tests caught 54, golden caught 26, scorecard caught 11
  single (46): tests 46, golden 18, scorecard 11
  shared (8): tests 8, golden 8, scorecard 0
```

The **shared** row is the circularity argument above, measured instead of argued.
Each of those eight is one wrong belief about the contract — no minimum-charge
floor, fuel charged on the pre-discount base, a flat fee multiplied by its units,
"either end" read as "both ends" — written into the engine *and* into every copy
of the formula in the generator. The scorecard read 1.000 on precision, recall and
diagnosis all eight times. The golden oracle failed all eight.

The **single** row is why there are three nets and not one. Twenty-six of those
46 faults are invisible to both evals, because neither data set contains the input
that triggers them — a line the model could not classify, a total that cannot be
read, a bill exactly at the tolerance, a record that fails to audit, a formula in
a CSV cell — and only a unit test pins the behavior. Most of the faults that
corrupt the scorer, the generator or the oracle *themselves* are in that group
too: something has to watch the watchers.

Read the top line for what it is. The faults were written by the same hand as the
tests, one per rule worth having, so "54 of 54" means *each of these rules has
something that fails without it* — not that the tests cover everything. The
unbiased version is a systematic pass that changes every comparison, operator,
constant and guard, one at a time, and asks the tests whether they notice. One was
run by hand while writing these tests: 1,166 mutants across every module except
the generator, with console output left out. Two of the defects listed under
v2 → v3 below came out of it — the tolerance that hung on floating-point noise and
the score that rounded up to 1.000 — and so did a run of rules that nothing
pinned, the scorecard's entire per-type table among them. Those are tested now.
The 77 mutants that still survive were read one at a time: a `>` for a `>=` where
zero cannot occur, a column width, a token budget, and the `__main__` lines of
scripts that only the pipeline itself exercises. It was a one-off with a throwaway
script; wiring a real mutation tool into the repo is on the [roadmap](#roadmap).

`make faults` takes several minutes and runs offline. It is not part of CI; the
cheap half — that every fault still applies to the source as written — runs with
the unit tests, so the list cannot quietly go stale.

### Continuous verification

The scorecard above isn't a point-in-time screenshot. A GitHub Actions workflow
([`.github/workflows/eval.yml`](.github/workflows/eval.yml)) runs `make all` and
`make extract-eval` on every pull request and every push to `main`, then **fails
the build** unless:

- confident precision = 1.0,
- confident recall = 1.0,
- diagnosis accuracy = 1.0,
- false positives on decoy lines = 0,
- every assertion of the independent golden set matches hand-derived ground truth
  (`make golden`),
- every record in the batch was actually audited (`run_audit.py --strict`),
- the offline extraction baseline holds at 1.0, and
- the unit tests pass (`make test`).

The gate is a script, [`check_gate.py`](check_gate.py), so `make gate` runs
locally exactly what CI enforces. The scores it reads are rounded to three places
with one exception — none is ever rounded *up* to 1.000 — so "= 1.0" in that list
means every one, at any size of set. The unit tests ([`tests/`](tests/), 580 of them)
pin the engine's rules with hand-derived dollar literals and cover what the evals
can't reach: unverifiable and malformed inputs, three-valued shipment flags,
tolerance boundaries, total reconciliation, rate-table validation, model-failure
handling (with the Anthropic SDK's network layer stubbed), the batch runner, the
arithmetic of all three scorers (each on a batch small enough to score by hand),
the gate itself, the generator, the fault list, and parser edge cases.

CI runs entirely offline through the deterministic mock client — no API key — so the
guarantee holds for every contributor. Any regression in the audit logic breaks the
build instead of silently eroding the numbers.

### Iteration (v1 → v2)

The first version scored **0.866 precision**. The eval's per-type breakdown
localized both failures immediately:

- **All 9 false positives were duplicate-charge flags on decoy lines.** A second
  detention line was being asserted as a duplicate, but a repeat detention charge
  can be a genuine second event. **Fix:** repeat charges are now flagged
  *low-confidence for review*, not asserted. → decoy false positives: 9 → 0.
- **All 11 phantom charges were being deferred, none confidently caught.** A charge
  mapping to no catalog code was being treated as low-confidence *classification*
  when it's actually a high-confidence *finding*. **Fix:** unmapped codes flag as
  confident phantoms. → phantoms caught: 0/11 → 11/11.

Result: **0.866 → 1.000 precision**, with the genuinely ambiguous cases correctly
sitting in the review queue. The point isn't the 1.0 — it's that the eval found the
defects and the fixes were principled, not number-chasing.

### Iteration (v2 → v3): what a perfect scorecard was hiding

v2 scored 1.000 everywhere, which is exactly when a scorecard stops being
informative. A review of the *outputs* rather than the scores found defects the
eval could not see, because the synthetic set never produced the input that
triggers them:

- **11 invoices said "invoice reconciles to contract" while holding items for
  review.** The summary was written from the confident findings alone. **Fix:** the
  summary states what is held, deterministically, and "reconciles" is reserved for
  an invoice with nothing outstanding.
- **A `null` shipment flag was read as `false`.** `"residential": null` produced a
  confident $48 "unauthorized" claim; a `null` origin dock made a liftgate "valid".
  **Fix:** flags are three-valued, and unknown goes to review.
- **A named cause could be false.** With a 45% discount printed and a bill that
  discount doesn't produce, the diagnosis still said `discount_error`; a line with
  two terms wrong was labeled `rate_overcharge` with the sentence "Discount, fuel
  week and weight break all reconcile". **Fix:** the two-term search above, and a
  remainder that states its number instead of asserting what was never checked.
- **A flat fee billed ×2, the same freight billed twice, and two lines sharing a
  ref all passed as clean.** **Fix:** each is now a review item.
- **The dollar metric netted undercharges against overbilling**, and the answer
  keys carried negative "overbilled" totals. **Fix:** overbilling only; undercharges
  reported beside it.
- **One malformed record ended the batch.** A missing `lines` key, a line that was
  a string instead of an object, a list where an id belongs: each raised out of
  the run, and no invoice after it was audited. An amount of `Infinity` did not
  crash — it became a confident `+$inf` overcharge. **Fix:** every such record
  becomes a review item and the run carries on; `--strict` turns "something
  wasn't audited" into a failing exit code.
- **"Within 50 cents" depended on which 50 cents.** A bill exactly $0.50 over
  contract passed on most lines and was a confident $0.50 overcharge on others,
  because `64.01 - 63.51` is `0.5000000000000071` in binary floating point. The
  2-cent window for reproducing a cause had the same flaw: against a re-rated
  figure of 269.89, a bill of 269.87 was a match and 269.91 was not. (This one
  was found by the [mutation pass](#breaking-it-on-purpose), not by reading
  outputs.) **Fix:** two amounts are compared by their difference *rounded to
  the cent*, in one place.
- **0.9995 printed — and gated — as 1.000.** Every score was rounded to three
  places and then held to `>= 1.0`. Scored against 2,001 planted errors, a batch
  with one error missed, one false claim and one wrong cause still read 1.000 on
  precision, recall and diagnosis, and the gate passed it. Out of reach at
  today's 128 errors, where one slip reads 0.992; a trap for the day the set
  grows. (Also found by the mutation pass.) **Fix:** a ratio is never rounded
  *up* to 1.0 — in one function all three scorers share — so 1.000 means every
  one.

Every one of these is now pinned by a unit test or a golden case, so the scorecard
would no longer be blind to it. The generator also learned to plant two errors on
one invoice, which is what made the diagnosis defects measurable at all.

## Extraction front-end

The text/PDF seam, with its own honest scorecard (`make extract-eval`). Each
structured invoice is rendered to messy carrier-style line text, extracted back to
structured fields through the active LLM client, and scored field-by-field against
the original:

```
EXTRACTION FRONT-END — RECALL  (client: MockClient)
  invoices   240   lines   497
  line recall            1.000
  line full-field acc.   1.000
  field: amount 1.000 · type 1.000 · stated_class 1.000 · stated_weight_lb 1.000 · units 1.000
```

**Read that 1.000 correctly.** The default `MockClient` is a deterministic regex
parser, so against this rendered text it is a *baseline*, not a model result — it
exists so the harness, the offline path, and CI all work without an API key. The
real measurement is one environment variable away: set `ANTHROPIC_API_KEY` and the
identical harness scores a genuine model (`claude-haiku-4-5`) on the same task,
which is where extraction recall becomes a real number. Two boundaries are kept
deliberately honest:

- The LLM **only reads** — `extract_line()` copies the stated dollar amount
  verbatim and never recomputes it, so the hybrid guarantee holds end to end.
- Only the **printed charge lines** go through extraction. Shipment context
  (dock/residential flags, lane, customer) is assumed to arrive structured, the way
  it does from an EDI 210 / manifest. Pretending to OCR it out of prose would
  overstate the front-end's reach.

What the model returns is type-checked before the engine sees it: values that
don't parse are dropped rather than guessed at, which turns a bad read into an
[`unverifiable_line`](#when-the-engine-cant-tell) in the review queue instead of a
wrong verdict. Nothing that looks like a charge is dropped either: a printed row
that ends in a dollar amount but has no line reference is kept as an unread stub
and held for review, never judged. If the structured context carries the printed
`invoice_total`, the engine reconciles it against the extracted lines, so a
dropped line is caught rather than silently never audited.

## Auditing your own invoices

`run_audit.py` takes any JSONL file in the same shape as the synthetic set, prints
a batch summary (confident dollars by cause and by customer, and what is being
held for review), and can export a flat worksheet for a dispute desk:

```bash
python run_audit.py --invoices mine.jsonl --out mine_audits.jsonl --csv findings.csv
```

Each CSV row is one finding with a `status` of `claim` (confident overbilling),
`review` (held for a human) or `info` (a confident undercharge). `--rates` points
at a different contract table.

Two things it does so a batch can be trusted:

- **The contract table is validated before anything is audited.** A lane missing a
  weight break, a validity rule the engine doesn't know, fuel entered as `29.2`
  instead of `0.292`, a waiver for a misspelled accessorial code — which would
  silently switch that waiver *off* — each stops the run with a sentence naming it.
- **One bad record never costs the batch, and never passes as clean.** A line that
  isn't valid JSON, isn't an invoice, or trips an error nobody anticipated becomes
  an `audit_error` item in the review queue, counted in the summary and exported to
  the CSV. Add `--strict` to exit nonzero when that happens (`make audit` does).

## Roadmap

- ~~**Messy-text / PDF extraction front-end**~~ — *done* (see above); the obvious
  next step is feeding real scanned-PDF text rather than rendered lines.
- ~~**Multiple simultaneous discrepancies per invoice**~~ — *done*: the eval set
  carries a 40-invoice two-discrepancy block, and the diagnosis considers
  two-term explanations.
- ~~**Golden cases for the review paths**~~ — *done*: unverifiable lines, unknown
  flags, repeat linehaul, excess units and total reconciliation are in the
  hand-labeled set.
- **Printed percentages on the text path** — render and extract the discount and
  fuel the carrier printed, so the text path diagnoses as well as the structured
  one. Today it falls back to the remainder more often.
- **Move to the current Haiku** — the default model is one generation back. The
  newer one is far cheaper, but it thinks before answering by default and that
  thinking counts against `max_tokens`, so this client's small budgets (60–200
  tokens) can be spent before any answer is written — which it would treat as a
  failed read and send to review. The model ID, the budgets (or thinking turned
  off) and structured outputs belong in one change, verified with a real-model
  run of `make extract-eval`; it has not been tried here.
- **Inference-mode context** — infer `residential`/`no-dock` from address text
  rather than reading explicit flags (harder, more realistic).
- **Exact decimal money** — amounts are floats rounded to the cent, and every
  comparison of two amounts rounds their difference back to the cent first. That
  closes the boundary cases found so far; `Decimal` (or integer cents) end to end
  would close the whole class by construction.
- **Systematic mutation testing** — `make faults` checks a hand-picked list. A
  mutation tool (e.g. `mutmut`) run on a schedule would keep finding the rules
  nobody thought to list.
- **SQLite source of truth** in place of the JSON rate table.

## Repo layout

```
rate_table.json        contract & tariff source of truth
pricing.py             deterministic audit engine (all math + rules live here)
llm_client.py          LLM boundary: real Anthropic client + offline mock
extract.py             messy-text extraction front-end (+ demo)
audit_graph.py         LangGraph pipeline
generate_invoices.py   synthetic invoices + hidden answer keys
run_audit.py           audit a JSONL of invoices -> audits.jsonl (+ summary, CSV export)
evaluate.py            scorecard vs answer keys (same-formula keys; see caveat)
evaluate_extraction.py extraction-recall scorecard
evaluate_golden.py     independent oracle: real engine vs hand-labeled ground truth
golden_invoices.jsonl  hand-crafted invoices for the independent check
golden_truth.jsonl     hand-derived expected dollars, types, causes + outcomes (shown work)
check_gate.py          the quality gate CI enforces (`make gate`)
fault_injection.py     plant deliberate bugs in a scratch copy; report which net notices
tests/                 unit tests: engine rules, rate-table validation, triage, extraction,
                       LLM failures, batch runner, scorers, generator, golden-set arithmetic,
                       the gate, and the fault list
Makefile               make all · make test · make gate · make faults · make extract-demo · make extract-eval
.github/workflows/     CI: runs tests + the pipeline, enforces the quality gate
```

## Notes

- Runs offline by default via a deterministic mock client. Set `ANTHROPIC_API_KEY`
  to route the language stages through a real model; **the audit numbers are
  unchanged either way** — by design.
- For structured invoices that guarantee is mechanical, not statistical: a line
  that already carries a catalog code is never sent to the model, so there is
  nothing for a model to disagree about.
- The model defaults to `claude-haiku-4-5`; set `INVOICE_AUDIT_MODEL` to use
  another. A failed or malformed model call never aborts a batch — the affected
  line goes to review and the audit continues. Identical descriptions are
  classified once per batch, so one wording can't be read two ways on two invoices.
- All data is synthetic. No real invoices, rates, or customers.
