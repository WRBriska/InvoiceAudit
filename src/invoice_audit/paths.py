"""Where the data that ships with the package lives: the contract table and the
hand-labeled golden set. Generated artifacts (synthetic invoices, audits,
reports) are written to the working directory instead."""

import os

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
RATE_TABLE = os.path.join(DATA_DIR, "rate_table.json")
GOLDEN_INVOICES = os.path.join(DATA_DIR, "golden_invoices.jsonl")
GOLDEN_TRUTH = os.path.join(DATA_DIR, "golden_truth.jsonl")
