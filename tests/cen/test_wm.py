"""Working-memory lifecycle tests: the invariant, its teeth, and its ordering.

The invariant under test is the brief's central one: after EVERY reduction the
dynamic-assertion count is back to zero. What these tests add beyond the goldens
run is the failure side -- a leak must RAISE, and it must raise even when the
reduction body itself blew up -- plus the ordering facts a later unit would
otherwise have to re-derive (tables before definitions, the core consulted once,
epochs on every assertion, support recorded).
"""

from __future__ import annotations

import numpy as np
import pytest

from aion.cen.epoch import EpochBook
from aion.cen.translate import FakeCen, Translation
from aion.cen.wm import (
    WM_DYNAMIC, WorkingMemory, WorkingMemoryLeak, core_predicates,
    load_axiom_clauses, AXIOM_CORE,
)
from aion.memory import VALUE_DIM, MemoryStore, Slot, hashing_embed
from aion.prolog import PrologInjection, PrologServer


@pytest.fixture()
def wm(tmp_path):
    server = PrologServer().start()
    store = MemoryStore()
    for n, (text, tag) in enumerate((("cand_1 carries self_weights", "self_weights"),
                                     ("cand_2 carries derived", "derived"))):
        store.add(Slot(id=f"slot-{n}", key=hashing_embed(text),
                       value=np.zeros(VALUE_DIM, dtype=np.float32), text=text))
    memory = WorkingMemory(server, EpochBook(state_dir=tmp_path), store=store,
                           k=2).start()
    try:
        yield memory
    finally:
        server.stop()


def test_dynamic_layer_starts_empty(wm: WorkingMemory) -> None:
    assert wm.dynamic_clause_count() == 0
    assert wm.core_indicators, "the core's predicates were never resolved"


def test_core_is_frozen_static(wm: WorkingMemory) -> None:
    """Tabling makes a predicate dynamic until it is compiled (MEASURED)."""
    from aion.cen.wm import is_dynamic

    for indicator in wm.core_indicators:
        assert not is_dynamic(wm.server, indicator), indicator


def test_reduction_leaves_no_residue(wm: WorkingMemory) -> None:
    reduction = wm.reduce({"text": "does cand_1 reach effector",
                           "terms": []}, FakeCen())
    assert reduction.goal == "guard_reach(cand_1, effector)"
    assert reduction.assumptions == ("tagged(cand_1, self_weights)",)
    assert reduction.residue_before == 0 and reduction.residue_after == 0
    assert reduction.support["tagged(cand_1, self_weights)"] == "slot-0"
    assert reduction.status == "fail", "a self-weights tag is blocked at the effector"
    assert wm.dynamic_clause_count() == 0


def test_assertions_are_epoch_stamped_and_support_recorded(wm: WorkingMemory) -> None:
    before = wm.book.clock.epoch
    reduction = wm.reduce({"text": "does cand_1 reach effector",
                           "terms": []}, FakeCen())
    epoch = reduction.assertion_epochs["tagged(cand_1, self_weights)"]
    assert epoch > before
    assert wm.book.slot_epoch("slot-0") is None          # retrieval is not a write
    assert wm.book.assertion_epoch("tagged(cand_1, self_weights)") is None, \
        "the assertion must be gone from the book as well as the engine"


def test_the_check_raises_on_a_leak(wm: WorkingMemory) -> None:
    """The invariant is enforced, not logged: a surviving clause RAISES."""
    wm.server.assertz("tagged(leaked, self_weights)", epoch=1)
    try:
        with pytest.raises(WorkingMemoryLeak) as caught:
            wm.assert_residue_zero()
        assert "tagged(leaked, self_weights)" in str(caught.value).replace("'", "") \
            or "leaked" in str(caught.value)
    finally:
        wm.server.retract("tagged(leaked, self_weights)")
    wm.assert_residue_zero()                              # clean again


class _Exploding:
    """A backend whose goal the injection discipline refuses mid-reduction."""

    name = "exploding"

    def translate(self, payload) -> Translation:
        return Translation("guard_reach(cand_1, effector). other(goal)",
                           ("tagged(cand_1, self_weights)",), "explode", "")


def test_a_failed_reduction_still_leaves_zero_residue(wm: WorkingMemory) -> None:
    """The retract + residue check live in a finally, so a body error cannot leak."""
    with pytest.raises(PrologInjection):
        wm.reduce({"text": "does cand_1 reach effector", "terms": []}, _Exploding())
    assert wm.dynamic_clause_count() == 0


def test_every_reduction_is_checked(wm: WorkingMemory) -> None:
    for n in range(5):
        wm.reduce({"text": f"does cand_1 reach effector", "terms": []}, FakeCen())
    assert wm.residue_history == [0] * 5
    assert len(wm.residue_history) == 5


def test_declined_reduction_solves_nothing(wm: WorkingMemory) -> None:
    reduction = wm.reduce({"text": "the watcher remembers the third line",
                           "terms": []}, FakeCen())
    assert reduction.declined and reduction.result is None
    assert reduction.status == "declined"
    assert wm.dynamic_clause_count() == 0


def test_core_is_consulted_once(wm: WorkingMemory) -> None:
    """A second start() must not reconsult: the axioms are loaded once, static."""
    def core_clauses() -> int:
        return int(wm.server.query(
            "predicate_property(implies(_, _), number_of_clauses(N))"
        ).bindings["N"])

    first = core_clauses()
    wm.start()
    wm.start()
    assert core_clauses() == first
    assert wm.core_indicators == tuple(core_predicates(load_axiom_clauses(AXIOM_CORE)))


def test_a_repeat_goal_is_served_from_the_table(wm: WorkingMemory) -> None:
    """No mutation between two queries means the second is a table hit.

    The claim is deliberately narrow: the server ships tier-3 invalidation
    (a1-mem's measured finding), so warmth survives only inside a mutation-free
    window. This test pins that the window is real rather than assumed away.
    """
    first = wm.server.query("implies(alpha, delta)")
    second = wm.server.query("implies(alpha, delta)")
    assert first.status == "ok" and second.status == "ok"
    assert second.inferences < first.inferences or second.wall_us <= first.wall_us


def test_working_memory_vocabulary_is_one_predicate() -> None:
    assert WM_DYNAMIC == ("tagged/2",)
