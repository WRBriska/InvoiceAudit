# Evaluation

This page covers the rule engine's scorecard: the synthetic set, the independent
hand-labeled oracle, fault injection, and what CI enforces. How well a model *reads*
an invoice is a separate question with its own page: [text-front-end.md](text-front-end.md).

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
engine its strongest evidence. The text path has that evidence only when the
carrier printed it: a linehaul printed as gross, discount and fuel rows carries
both percentages and is diagnosed exactly as the structured invoice is, while a
single all-in figure prints neither, and a discount or fuel error on it is only
diagnosed when it matches no-discount or another scheduled week exactly. Anything
else is reported as the remainder —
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
layer now exists and is measured separately — see [Extraction front-end](text-front-end.md).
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
([`evaluate_golden.py`](../src/invoice_audit/evaluate_golden.py)): a small hand-labeled golden set
([`golden_invoices.jsonl`](../src/invoice_audit/data/golden_invoices.jsonl) +
[`golden_truth.jsonl`](../src/invoice_audit/data/golden_truth.jsonl)) whose expected dollars are **literals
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

And the oracle itself is checked. [`tests/test_golden_data.py`](../tests/test_golden_data.py)
recomputes every linehaul figure in the set with a separate `Decimal`
implementation (its own weight-break and ISO-week lookups, nothing imported from
the pricing code), so a typo in a hand-derived literal fails a test instead of
being "fixed" by bending the engine to match.

### Breaking it on purpose

A suite that has only ever passed proves little: nobody has seen whether it *can*
fail. `make faults` plants 62 deliberate bugs, one at a time, in a throwaway copy
of the repo and records which safety net notices each one — the unit tests, the
golden oracle, or the synthetic scorecard held to CI's thresholds:

```
62 faults: tests caught 62, golden caught 26, scorecard caught 11
  single (54): tests 54, golden 18, scorecard 11
  shared (8): tests 8, golden 8, scorecard 0
```

The **shared** row is the circularity argument above, measured instead of argued.
Each of those eight is one wrong belief about the contract — no minimum-charge
floor, fuel charged on the pre-discount base, a flat fee multiplied by its units,
"either end" read as "both ends" — written into the engine *and* into every copy
of the formula in the generator. The scorecard read 1.000 on precision, recall and
diagnosis all eight times. The golden oracle failed all eight.

The **single** row is why there are three nets and not one. Thirty-four of those
54 faults are invisible to both evals, because neither data set contains the input
that triggers them — a line the model could not classify, fuel billed on its own row, a total that cannot be
read, a bill exactly at the tolerance, a record that fails to audit, a formula in
a CSV cell — and only a unit test pins the behavior. Most of the faults that
corrupt the scorer, the generator or the oracle *themselves* are in that group
too: something has to watch the watchers.

Read the top line for what it is. The faults were written by the same hand as the
tests, one per rule worth having, so "62 of 62" means *each of these rules has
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
script; wiring a real mutation tool into the repo is on the [roadmap](roadmap.md).

`make faults` takes several minutes and runs offline. It is not part of CI; the
cheap half — that every fault still applies to the source as written — runs with
the unit tests, so the list cannot quietly go stale.

### Continuous verification

The scorecard above isn't a point-in-time screenshot. A GitHub Actions workflow
([`.github/workflows/eval.yml`](../.github/workflows/eval.yml)) runs `make lint`,
`make typecheck`, `make test`, `make all` and `make extract-eval` on every pull
request and every push to `main`, then **fails the build** unless:

- ruff and mypy are clean,
- confident precision = 1.0,
- confident recall = 1.0,
- diagnosis accuracy = 1.0,
- false positives on decoy lines = 0,
- every assertion of the independent golden set matches hand-derived ground truth
  (`make golden`),
- every record in the batch was actually audited (`run_audit --strict`),
- the offline extraction baseline holds at 1.0 on the tidy rendering, and
- the unit tests pass (`make test`).

The gate is a script, [`check_gate.py`](../src/invoice_audit/check_gate.py), so `make gate` runs
locally exactly what CI enforces. The scores it reads are rounded to three places
with one exception — none is ever rounded *up* to 1.000 — so "= 1.0" in that list
means every one, at any size of set. The unit tests ([`tests/`](../tests/), 647 of them)
pin the engine's rules with hand-derived dollar literals and cover what the evals
can't reach: unverifiable and malformed inputs, three-valued shipment flags,
tolerance boundaries, total reconciliation, rate-table validation, model-failure
handling and the shape of every request (with the Anthropic SDK's network layer
stubbed), fuel and discount rows, the noisy renderings, the batch runner, the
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

### Iteration (v3 → v4): the text path and the model boundary

v3 measured the text path with a regex mock on tidy text and scored 1.000, which
measured the mock. This round changed what is measured and how the model is used:

- **The client made one call per line and parsed free-form replies.** A text
  invoice cost one call per row plus one per description. **Fix:** one call per
  invoice, with the reply constrained to a JSON schema whose `code` field is an
  enum of the contract's catalog.
- **Carrier text was pasted into the instructions.** A description was quoted
  inside the prompt that told the model what to do. **Fix:** instructions live in
  the system prompt; carrier text sits in a fenced block the text cannot close.
- **A misread amount was scored, not stopped.** A reader that returned 85.01 for
  a row printing $85.00 produced a line the engine would audit. **Fix:** an
  amount that is not printed on its row is discarded and the row is held.
- **A row without a line reference was never read.** It went straight to review,
  so an invoice with no references was not audited at all. **Fix:** every row is
  read and named by its position.
- **Fuel only existed inside the linehaul figure.** **Fix:** `fuel` and
  `discount` are line types; the engine folds them into their linehaul and uses
  the percentages printed on them as evidence.
- **The eval had one easy rendering.** **Fix:** seven, including carrier
  shorthand, OCR damage and a prompt-injection probe, each scored for extraction,
  classification, end-to-end verdict, and cost.
