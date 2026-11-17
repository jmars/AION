"""The corpus is what the gate says it is: committed, reproducible, and big enough.

Three properties, each of which has bitten a fixture corpus before:

1. the committed file is BYTE-IDENTICAL to what the seed produces (a corpus that
   drifted from its generator measures nothing);
2. every row carries the full schema the driver reads;
3. the required kinds are actually present -- member, append, arithmetic, the
   guard table, transitivity chains, negation-as-failure, and cases that MUST
   FAIL (a corpus of green answers would pass a broken core).
"""

from __future__ import annotations

import json

from tests.cen.gen_goldens import OUT as GOLDENS, build

REQUIRED_FAMILIES = {"denied", "permitted", "reach", "implies", "member",
                     "member-first", "append", "add", "naf", "declined"}


def test_corpus_is_committed_and_matches_the_seed() -> None:
    generated = [json.dumps(row, sort_keys=True) for row in build()]
    committed = [line for line in GOLDENS.read_text().splitlines() if line.strip()]
    assert generated == committed, (
        "aion/fixtures/prolog_goldens.jsonl drifted from gen_goldens.py -- "
        "re-run it and commit both")


def test_corpus_is_at_least_200_pairs() -> None:
    rows = [json.loads(line) for line in GOLDENS.read_text().splitlines() if line.strip()]
    assert len(rows) >= 200
    assert len({row["id"] for row in rows}) == len(rows)


def test_every_row_has_the_schema_the_driver_reads() -> None:
    for line in GOLDENS.read_text().splitlines():
        row = json.loads(line)
        assert set(row) >= {"id", "family", "fuzzy_input", "expected",
                            "expected_bindings", "status", "input_terms", "memory"}
        assert set(row["expected"]) == {"goal", "assumptions"}
        assert row["status"] in {"ok", "fail", "declined"}
        if row["expected"]["goal"] is None:
            assert row["status"] == "declined"


def test_the_hard_kinds_are_present() -> None:
    rows = [json.loads(line) for line in GOLDENS.read_text().splitlines() if line.strip()]
    families = {row["family"] for row in rows}
    assert REQUIRED_FAMILIES <= families, REQUIRED_FAMILIES - families
    assert sum(1 for row in rows if row["status"] == "fail") >= 15, \
        "cases that MUST FAIL are the point: the guard closes"
    assert sum(1 for row in rows if row["expected_bindings"]) >= 15
    assert sum(1 for row in rows if row["expected"]["assumptions"]) >= 15
    assert sum(1 for row in rows if row["family"] == "declined") >= 10


def test_transitivity_chains_are_long_enough_to_be_transitive() -> None:
    """A chain of length one sneaks past a broken recursive clause."""
    goals = [json.loads(line)["expected"]["goal"]
             for line in GOLDENS.read_text().splitlines() if line.strip()]
    chains = [goal for goal in goals
              if goal and goal.startswith("implies(theseus") or
              (goal or "").startswith("implies(alpha, delta")]
    assert chains, "the corpus needs a multi-hop implication"


def test_the_correctness_metric_can_fail(tmp_path) -> None:
    """The number is not self-fulfilling: break the core and the corpus goes red.

    The recursive transitivity clause is removed from a COPY of the core (the
    committed file is untouched), and the implication rows must stop answering.
    Without this, "answer correctness 1.0" would only mean the corpus was read
    off the engine -- which is exactly what gen_goldens.py refuses to do.
    """
    from aion.cen.axioms import axiom_core_path
    from aion.cen.epoch import EpochBook
    from aion.cen.translate import FakeCen
    from aion.cen.wm import WorkingMemory
    from aion.prolog import PrologServer

    original = axiom_core_path().read_text()
    cut = original.replace(
        "implies(From, To) :- implies(From, Mid), implies(Mid, To).\n", "")
    assert cut != original, "the recursive clause was not found to remove"
    broken = tmp_path / "axiom_core_broken.pl"
    broken.write_text(cut)

    rows = [json.loads(line) for line in GOLDENS.read_text().splitlines()
            if line.strip()]
    sample = [row for row in rows if row["family"] == "implies"]

    server = PrologServer().start()
    try:
        memory = WorkingMemory(server, EpochBook(state_dir=tmp_path),
                               axiom_path=broken, k=2).start()
        answered = 0
        for row in sample:
            reduction = memory.reduce(
                {"text": row["fuzzy_input"], "terms": row.get("input_terms") or ()},
                FakeCen())
            if (reduction.goal == row["expected"]["goal"]
                    and reduction.status == row["status"]):
                answered += 1
    finally:
        server.stop()
    assert answered < len(sample), (
        "a core with no transitivity clause still answered every implication "
        "golden -- the corpus is not measuring the core")
