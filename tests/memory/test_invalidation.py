"""The phase's centerpiece: a stale tabled answer must never be served.

The plan (R5/R7) asks for this to be settled BY MEASUREMENT. The measurement
lives in ``probe_swi_invalidation.py`` and is printed by the gate; these tests
consume it in two directions:

  * what the ENGINE does with no policy on top (``query_raw``) — measured, and
    asserted here as the stale answer being served;
  * what the SERVER's shipped tier (3: abolish_all_tables on any mutation) adds
    — the stale answer is gone.

The middle tier (2: abolish_table_subgoals on the goal) is exercised too, and
asserted to be INSUFFICIENT when tables nest, because that measurement is why
tier 3 is what ships.
"""

from __future__ import annotations

import json

import pytest

from aion.cen import EpochBook, EpochClock

CLAUSES_DEP = ["dep(X) :- mem(X)"]


def _table_and_load(srv, target: str, clauses: list[str]) -> None:
    srv.table(target)
    srv.consult(clauses, dynamic=False)


def test_engine_alone_serves_a_stale_answer(server):
    """MEASURED: SWI 10.0.2 does not auto-invalidate tables on dynamic change."""
    server.consult(["mem(rust)"], dynamic=True)
    _table_and_load(server, "dep/1", CLAUSES_DEP)
    assert server.query_raw("dep(X)").bindings == {"X": "rust"}

    server.retract("mem(rust)")
    server.assertz("mem(go)", epoch=1)

    stale = server.query_raw("dep(X)")          # no policy applied
    print(f"\n  engine-alone answer after retract+assert: {stale.bindings}")
    assert stale.bindings == {"X": "rust"}, (
        "SWI auto-invalidated this table; the shipped tier-3 invalidation would "
        "then be unnecessary — re-measure before weakening it")


def test_tier2_is_unsound_with_nested_tables(server):
    """MEASURED: abolishing the goal's subgoals leaves a NESTED stale table alive."""
    server.consult(["mem(rust)"], dynamic=True)
    server.table("inner/1")
    server.consult(["inner(X) :- mem(X)"], dynamic=False)
    server.table("outer/1")
    server.consult(["outer(X) :- inner(X)"], dynamic=False)

    assert server.query_raw("outer(X)").bindings == {"X": "rust"}

    server.retract("mem(rust)")
    server.assertz("mem(go)", epoch=2)

    server.invalidate("outer(_)")               # tier 2, on the queried goal
    after_outer = server.query_raw("outer(X)").bindings
    server.invalidate("inner(_)")               # tier 2, on the inner predicate
    after_inner = server.query_raw("outer(X)").bindings
    print(f"\n  tier 2 after abolishing outer: {after_outer}; after inner too: {after_inner}")
    assert after_outer == {"X": "rust"}
    assert after_inner == {"X": "rust"}, (
        "tier 2 turned out sufficient here; the gate's tier-3 choice should be "
        "re-examined against this measurement")

    server.invalidate_all()
    assert server.query_raw("outer(X)").bindings == {"X": "go"}


def test_shipped_tier_never_serves_stale(server, tmp_path):
    """THE INVALIDATION TEST: mutate, bump the epoch, re-query — always fresh."""
    server.consult(["mem(v0)"], dynamic=True)
    _table_and_load(server, "dep/1", CLAUSES_DEP)

    book = EpochBook(EpochClock(tmp_path))
    book.assert_term("mem(v0)")

    seen = []
    for round_no in range(1, 6):
        fresh = f"v{round_no}"
        epoch = book.retract_term(f"mem(v{round_no - 1})")
        server.retract(f"mem(v{round_no - 1})")
        server.assertz(f"mem({fresh})", epoch=epoch)
        book.assert_term(f"mem({fresh})", epoch=epoch)
        book.note_table(f"dep({fresh})", epoch)

        answer = server.query("dep(X)")
        seen.append(answer.bindings.get("X"))
        assert answer.ok, answer.error
        assert answer.bindings == {"X": fresh}, (
            f"round {round_no}: served {answer.bindings} instead of {fresh}")
        assert answer.invalidated, "a mutation must force a table purge"

    print(f"\n  epilogue answers over 5 mutation rounds: {seen} th=={book.write_epoch}")
    assert seen == [f"v{i}" for i in range(1, 6)]


def test_warm_window_survives_between_mutations(server):
    """Invalidation must not kill the muscle-memory window (plan M6)."""
    # one clause only: tabled answer ORDER is not clause order (MEASURED —
    # findall over a tabled predicate came back [b,a]), so the warm window is
    # measured on a goal with a single answer.
    server.consult(["mem(only)"], dynamic=False)
    server.table("dep/1")
    server.consult(CLAUSES_DEP, dynamic=False)

    cold = server.query("dep(X)")
    warm = server.query("dep(X)")
    print(f"\n  cold inferences={cold.inferences} us={cold.wall_us}; "
          f"warm inferences={warm.inferences} us={warm.wall_us}")
    assert cold.bindings == warm.bindings == {"X": "only"}
    assert not warm.invalidated, "no mutation happened, so no purge may happen"
    assert warm.inferences < cold.inferences


def test_epoch_chain_links_slot_to_table(tmp_path):
    """slot epoch -> assertion epoch -> table invalidation decision."""
    clock = EpochClock(tmp_path)
    book = EpochBook(clock)

    epoch = book.assert_term("mem(v0)")
    book.note_table("dep(X)", epoch)
    assert book.decide("dep(X)").needed is False

    slot_epoch = book.reconsolidate("slot-7")
    assert slot_epoch > epoch
    decision = book.decide("dep(X)")
    print(f"\n  decision after reconsolidation: {decision}")
    assert decision.needed is True
    assert decision.write_epoch == slot_epoch

    book.note_table("dep(X)", book.clock.epoch)
    assert book.decide("dep(X)").needed is False

    # monotonicity across a restart: a reopened clock never goes back
    reopened = EpochClock(tmp_path)
    assert reopened.epoch == clock.epoch
    assert reopened.next("after-restart") == clock.epoch + 1


def test_epoch_file_is_json_under_a_state_dir(tmp_path):
    clock = EpochClock(tmp_path)
    clock.next("first")
    payload = json.loads((tmp_path / "epoch.json").read_text())
    assert payload["epoch"] == 1
    assert payload["history"][-1]["reason"] == "first"


def test_epoch_clock_rejects_corruption(tmp_path):
    (tmp_path / "epoch.json").write_text("{not json")
    with pytest.raises(Exception):
        EpochClock(tmp_path)
