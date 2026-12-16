"""The fault list is only worth having while it still describes the code. Running
the faults takes minutes, so that is `make faults`; what runs here, on every test
run, is the cheap half: each fault still applies to the source exactly as
written, and still leaves a program that parses."""

import os
import shutil

import pytest

from invoice_audit import fault_injection as fi

IDS = [f"{fault.family}: {fault.name}" for fault in fi.FAULTS]


@pytest.mark.parametrize("fault", fi.FAULTS, ids=IDS)
def test_fault_still_applies_and_leaves_valid_python(fault):
    for file, text in fi.mutate(fault).items():
        assert text != fi.source(file), f"{file} is unchanged"
        compile(text, file, "exec")


def test_fault_names_are_unique_within_a_family():
    names = [(fault.family, fault.name) for fault in fi.FAULTS]
    assert len(names) == len(set(names))


def test_a_single_fault_changes_one_place_in_one_file():
    for fault in fi.FAULTS:
        if fault.family == "single":
            assert len(fault.edits) == 1 and fault.edits[0][3] == 1, fault.name


def test_a_shared_fault_is_planted_in_both_the_engine_and_the_generator():
    shared = [fault for fault in fi.FAULTS if fault.family == "shared"]
    assert shared
    for fault in shared:
        assert {"pricing.py", "generate_invoices.py"} <= {edit[0] for edit in fault.edits}, fault.name


def test_a_pattern_that_has_left_the_source_is_reported_not_skipped():
    gone = fi.single("made up", "pricing.py", "this text is not in the engine", "x")
    with pytest.raises(fi.StaleFault, match="no longer applies"):
        fi.mutate(gone)


def test_a_pattern_that_matches_more_than_one_place_is_stale_too():
    # a fault must name exactly the place it means
    vague = fi.single("vague", "pricing.py", "return", "pass")
    with pytest.raises(fi.StaleFault, match="expected 1 occurrence"):
        fi.mutate(vague)


def test_mutating_writes_nothing():
    before = fi.source("pricing.py")
    fi.mutate(fi.FAULTS[0])
    assert fi.source("pricing.py") == before


def test_the_scratch_copy_has_the_code_and_data_but_not_this_test():
    # In a copy with a fault applied, the "still applies" test above would fail for
    # that reason alone and make every fault look caught.
    work = fi.make_copy()
    try:
        assert os.path.abspath(work) != os.path.abspath(fi.ROOT)
        pkg = fi.PACKAGE
        for needed in (os.path.join(pkg, "pricing.py"), os.path.join(pkg, "generate_invoices.py"),
                       os.path.join(pkg, "data", "rate_table.json"),
                       os.path.join(pkg, "data", "golden_invoices.jsonl"),
                       os.path.join(pkg, "data", "golden_truth.jsonl"), "pyproject.toml",
                       os.path.join("tests", "test_pricing.py"),
                       os.path.join("tests", "conftest.py")):
            assert os.path.exists(os.path.join(work, needed)), needed
        assert not os.path.exists(os.path.join(work, "tests", fi.OWN_TEST))
    finally:
        shutil.rmtree(work, ignore_errors=True)


# --- the verdict, on hand-built results ---------------------------------------- #

def result(family, tests, golden, scorecard):
    fault = fi.Fault(family, f"a {family} fault", [])
    return fault, {"tests": tests, "golden": golden, "scorecard": scorecard}


def judge(*rows):
    lines = []
    return fi.verdict(list(rows), out=lines.append), "\n".join(lines)


def test_every_fault_caught_somewhere_is_a_pass():
    code, text = judge(result("single", True, False, False),
                       result("single", False, False, True),
                       result("shared", True, True, False))
    assert code == 0
    assert "3 faults: tests caught 2, golden caught 1, scorecard caught 1" in text
    assert "single (2): tests 1, golden 0, scorecard 1" in text
    assert "shared (1): tests 1, golden 1, scorecard 0" in text


def test_a_fault_that_slips_past_every_net_fails_the_run():
    code, text = judge(result("single", True, True, True),
                       result("single", False, False, False))
    assert code == 1
    assert "SURVIVED every net: a single fault" in text


def test_a_shared_fault_the_oracle_misses_fails_the_run_even_if_a_test_caught_it():
    # catching shared-formula bugs is the golden set's whole job
    code, text = judge(result("shared", True, False, False))
    assert code == 1
    assert "golden oracle did not catch" in text


def test_listing_and_filtering(capsys):
    assert fi.main(["--list", "--family", "shared"]) == 0
    listed = capsys.readouterr().out.strip().splitlines()
    assert len(listed) == sum(fault.family == "shared" for fault in fi.FAULTS)
    assert all(line.startswith("shared") for line in listed)
    assert fi.main(["--only", "no fault is called this"]) == 2
