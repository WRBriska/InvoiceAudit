# Roadmap

Done:

- ~~**Messy-text extraction front-end**~~, now with one model call per invoice,
  structured outputs, fenced carrier text, and seven scored renderings.
- ~~**Multiple simultaneous discrepancies per invoice**~~: a 40-invoice
  two-discrepancy block, and a diagnosis that considers two-term explanations.
- ~~**Golden cases for the review paths**~~: unverifiable lines, unknown flags,
  repeat linehaul, excess units and total reconciliation are in the hand-labeled set.
- ~~**Printed percentages on the text path**~~: read from discount and fuel rows
  and used as evidence, so a split linehaul is diagnosed as well as a structured one.
- ~~**Move to the current Haiku**~~: the default is `claude-haiku-5-5` at low
  effort, with token budgets that leave room for thinking.
- ~~**Packaging, lint and types**~~: an installable package, ruff and mypy in CI.

Open:

- **Publish the real-model run.** Everything is in place except a valid API key;
  see [real-model-run.md](real-model-run.md). Until then the 0.6 confidence floor
  is a design choice that has not been checked against a model.
- **Fuel and discount rows on a multi-class shipment.** With several linehaul
  lines the engine cannot tell which freight a fuel row belongs to and holds the
  group for review. Auditing the group as a whole would resolve it.
- **Golden cases for split linehauls.** The fold is pinned by unit tests with
  hand arithmetic, not yet by the independent hand-labeled set.
- **Real scanned-PDF text.** The noisy renderings are synthetic; the OCR damage
  is modeled, not sampled from real scans.
- **Inference-mode context.** Infer `residential` / `no-dock` from address text
  instead of reading explicit flags (harder, more realistic).
- **Exact decimal money.** Amounts are floats rounded to the cent, and every
  comparison of two amounts rounds their difference back to the cent first.
  `Decimal` (or integer cents) end to end would close the whole class by
  construction.
- **Systematic mutation testing.** `make faults` checks a hand-picked list. A
  mutation tool (e.g. `mutmut`) run on a schedule would keep finding the rules
  nobody thought to list.
- **SQLite source of truth** in place of the JSON rate table.
