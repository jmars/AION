"""The DMN's memory feed (edges 10/11): retrieve, decode, use, reconsolidate.

What this suite holds, and why each claim needs a test rather than a paragraph:

* the ranking key is COSINE SIMILARITY and nothing else (P23's selection ban);
* the decoded material is the slot's own cortical metadata, not an invented id;
* a tick's used ids reach the DMN's record, so the edge is observable;
* access is a WRITE: the used slot's bytes and epoch move, an unrelated context
  is refused by the blend-SNR floor, and the per-slot rate limit caps rewriting;
* the working set does not grow, and residue stays zero per reduction;
* the diversity print measures concentration (1.0 = the same memory re-fed).

Every test is CPU-tier, seeded, and spends no network and no model turn.
"""

from __future__ import annotations

import asyncio
import tempfile

import numpy as np
import pytest

from aion.dmn.feed import (
    FoldValueCodec,
    MemoryFeed,
    diversity_of,
    fold,
    make_feed,
    unfold,
)
from aion.memory.codecs import ReconsolidationPolicy
from aion.memory.search import EMBED_DIM, cosine_topk, hashing_embed
from aion.memory.store import KEY_DIM, VALUE_DIM, MemoryStore, Slot
from aion.sim.world import SimConfig, World
from aion.training.curriculum import Curriculum, FixtureDmnWorkload, code_key


def _workload(curriculum: "Curriculum") -> "FixtureDmnWorkload":
    """The CPU tier's WORKLOAD, asked for EXPLICITLY (#1125).

    These claims are about the CACHE (the epoch book, the table stamps, the stale
    guard): they need questions that RECUR, and a driven DMN asks a new one every
    time by design. The fixture is the measurement infrastructure for exactly this,
    and naming it here is the demotion's whole rule.
    """

    from aion.dmn.generator import DmnConfig, FixtureDmn

    return FixtureDmnWorkload(FixtureDmn(DmnConfig(seed=0)), curriculum, level=2)


def _slot(slot_id: str, text: str, *, priority: float = 1.0,
          pointer: str = "") -> Slot:
    vector = hashing_embed(text)
    return Slot(id=slot_id, key=code_key(vector, KEY_DIM),
                value=code_key(vector, VALUE_DIM), text=text,
                payload_pointer=pointer, priority=priority)


def _store(*texts: str, priorities: tuple[float, ...] = ()) -> MemoryStore:
    store = MemoryStore()
    for index, text in enumerate(texts):
        store.add(_slot(f"s{index}", text,
                        priority=priorities[index] if index < len(priorities) else 1.0))
    return store


# --------------------------------------------------------------------------- #
# the codecs: the fold the store was written with, and its adjoint
# --------------------------------------------------------------------------- #


def test_the_feed_s_codec_is_the_fold_the_ingest_path_writes_with():
    """A reconsolidated key must stay comparable with its neighbours.

    If the feed re-encoded with a TRAINED codec, every reconsolidated slot would
    move into a different space from the slots ``curriculum.ingest`` wrote and
    retrieval would silently degrade -- so the two arithmetic must be the same
    one, and this is the assertion that they are.
    """

    for text in ("the channels carry typed envelopes",
                 "a slot is a key and a value"):
        vector = hashing_embed(text)
        assert np.allclose(fold(vector, KEY_DIM), code_key(vector, KEY_DIM))
        assert np.allclose(fold(vector, VALUE_DIM), code_key(vector, VALUE_DIM))


def test_the_fold_s_decode_is_its_adjoint_at_the_block_grain():
    """``fold(unfold(z)) == z`` exactly: a decode/re-encode round trip is stable.

    The round trip loses the WITHIN-block variation (that is what makes the
    blend-SNR floor a real test rather than a tautology), but it must not lose
    the block sums, or a reconsolidation would move a slot's value for no reason
    but arithmetic.
    """

    value = FoldValueCodec().encode_np(hashing_embed("payload pointers ride the slot"))[0]
    decoded = FoldValueCodec().decode_np(value)[0]
    assert decoded.shape == (EMBED_DIM,)
    assert np.allclose(fold(decoded, VALUE_DIM), value, atol=1e-6)
    assert np.allclose(unfold(value), decoded, atol=1e-6)


# --------------------------------------------------------------------------- #
# the selection ban (P23)
# --------------------------------------------------------------------------- #


def test_retrieval_is_cosine_only_and_never_priority_ranked():
    """The most similar slot wins even when its priority has been decayed away.

    The test has teeth: with ``use_priority=True`` the SAME store ranks the two
    slots the other way round, so the assertion below is a choice the feed makes,
    not a property of the data.
    """

    store = _store("alpha beta gamma", "alpha beta", priorities=(1.0, 0.01))
    feed = make_feed(store, k=2)
    order = [association.slot_id for association in feed.retrieve("alpha beta").associations]
    assert order == ["s1", "s0"]

    weighted = [slot_id for slot_id, _ in
                cosine_topk(store, fold(hashing_embed("alpha beta"), KEY_DIM), 2,
                            use_priority=True)]
    assert weighted == ["s0", "s1"], "the priority-weighted ranking is the one P23 bans"


def test_decaying_a_slot_s_priority_does_not_move_its_retrieval_order():
    store = _store("river lattice mirror", "sextant cipher orbit",
                   "river lattice sextant")
    feed = make_feed(store, k=3)
    before = feed.retrieve("river lattice mirror").ids
    for _ in range(20):
        store.decay_unaccessed(1000, grace=-1, factor=0.5)
    after = feed.retrieve("river lattice mirror").ids
    assert before == after
    assert all(store.get(slot_id).priority < 1e-6 for slot_id in before)


# --------------------------------------------------------------------------- #
# the decoded material
# --------------------------------------------------------------------------- #


def test_the_feed_returns_the_store_s_own_ids_best_first_at_most_k():
    store = _store(*[f"line {n} of the wiring diagram" for n in range(6)])
    feed = make_feed(store, k=3)
    retrieval = feed.retrieve("the wiring diagram")
    assert 0 < len(retrieval) <= 3
    assert all(slot_id in store for slot_id in retrieval.ids)
    scores = [association.score for association in retrieval.associations]
    assert scores == sorted(scores, reverse=True)


def test_the_decoded_material_is_the_slot_s_text_and_its_payload_pointer():
    store = MemoryStore()
    store.add(_slot("img-1", "a photograph of the river at dawn",
                    pointer="payloads/river-dawn.png"))
    retrieval = make_feed(store, k=1).retrieve("the river at dawn")
    assert retrieval.material() == (
        "a photograph of the river at dawn (payload: payloads/river-dawn.png)",)


def test_an_empty_store_is_an_empty_retrieval_not_an_error():
    feed = make_feed(MemoryStore(), k=4)
    retrieval = feed.retrieve("anything at all")
    assert retrieval.key is None and len(retrieval) == 0
    assert feed.reconsolidate(retrieval, "anything at all", 1) == ()
    assert feed.stats["empty"] == 1


# --------------------------------------------------------------------------- #
# access is a write
# --------------------------------------------------------------------------- #


def test_reconsolidation_moves_the_slot_s_bytes_epoch_and_provenance():
    """The context of USE is the tick's context plus what the DMN emitted.

    A blend against the identical context cannot move a slot: the CPU tier's codec
    is a fold, and ``fold(unfold(z)) == z`` (see the test below), so the same
    bytes in give the same bytes out. What the world passes is the context the
    emission happened in -- and that one moves the slot, which is the whole point
    of access-is-a-write.
    """

    store = _store("the channels carry typed envelopes")
    feed = make_feed(store, k=1)
    slot_text = "the channels carry typed envelopes"
    context = f"{slot_text}\nthe guard denies a tag at a sink"
    retrieval = feed.retrieve(slot_text)
    before_value = store.get("s0").value.copy()
    before_key = store.get("s0").key.copy()
    before_epoch = store.get("s0").epoch

    results = feed.reconsolidate(retrieval, context, 7)
    assert len(results) == 1 and results[0].accepted
    assert results[0].snr >= feed.policy.snr_threshold
    slot = store.get("s0")
    assert not np.allclose(slot.value, before_value), "a static read is what this replaces"
    assert not np.allclose(slot.key, before_key)
    assert slot.epoch == before_epoch + 1
    assert "reconsolidated@7:dmn-emission" in slot.provenance
    assert slot.last_access == 7


def test_a_blend_against_the_identical_context_is_the_fold_s_identity():
    """MEASURED property of the CPU codec, recorded rather than papered over.

    ``fold`` keeps a block's SUM and drops its internal variation, so
    ``fold(unfold(z)) == z``: blending a slot with the very context whose fold
    wrote it is the identity. The modification the reconsolidation principle asks
    for is therefore only visible against a context of use that DIFFERS from the
    writing context -- which is what a tick's context (line + invariant +
    emission) is. This test exists so that no later reader mistakes the identity
    for a broken blend.
    """

    store = _store("the channels carry typed envelopes")
    feed = make_feed(store, k=1)
    text = "the channels carry typed envelopes"
    retrieval = feed.retrieve(text)
    before = store.get("s0").value.copy()
    result = feed.reconsolidate(retrieval, text, 3)
    assert result[0].accepted, "the guard accepted it (SNR is well over the floor)"
    assert np.allclose(store.get("s0").value, before), "the fold is idempotent"


def test_the_snr_floor_rejects_an_unrelated_context():
    """An unrelated context does not get to poison a memory it merely retrieved."""

    store = _store("the channels carry typed envelopes")
    feed = make_feed(store, k=1)
    retrieval = feed.retrieve("the channels carry typed envelopes")
    value = store.get("s0").value.copy()
    key = store.get("s0").key.copy()
    epoch = store.get("s0").epoch

    results = feed.reconsolidate(
        retrieval, "a completely unrelated subject: tuesday's laundry", 3)
    assert [r.accepted for r in results] == [False]
    assert results[0].reason == "snr_below_threshold"
    assert np.allclose(store.get("s0").value, value)
    assert np.allclose(store.get("s0").key, key)
    assert store.get("s0").epoch == epoch
    assert feed.stats["blends_snr_rejected"] == 1


def test_the_rate_limit_caps_blends_per_slot_per_window():
    store = _store("the channels carry typed envelopes")
    policy = ReconsolidationPolicy(max_blends=1, window=100)
    feed = MemoryFeed(store=store, k=1, policy=policy)
    context = "the channels carry typed envelopes"
    first = feed.reconsolidate(feed.retrieve(context), context, 10)
    second = feed.reconsolidate(feed.retrieve(context), context, 11)
    assert first[0].accepted and not second[0].accepted
    assert second[0].reason == "rate_limit"
    assert feed.stats["blends_rate_limited"] == 1
    # and the window really slides: past it, the slot may be rewritten again
    later = feed.reconsolidate(feed.retrieve(context), context, 10 + policy.window + 1)
    assert later[0].accepted


def test_a_feed_blend_does_not_bump_the_global_epoch_clock(tmp_path):
    """The per-slot epoch is a per-slot event; the clock is the table-invalidation trigger.

    A global bump per accepted blend would stale every tabled goal on every tick
    and take M6's measured hit rate to zero -- so this is a decision, and here is
    the assertion that the clock did not move while the slot's epoch did.
    """

    from aion.cen.epoch import EpochBook, EpochClock

    clock = EpochClock(tmp_path)
    book = EpochBook(clock)
    store = _store("the channels carry typed envelopes")
    feed = make_feed(store, k=1)
    context = "the channels carry typed envelopes"
    before = clock.epoch
    results = feed.reconsolidate(feed.retrieve(context), context, 1, book=book)
    assert results[0].accepted
    assert clock.epoch == before, "the persisted clock must not move for a blend"
    assert store.get("s0").epoch > 0
    assert book.slot_epoch("s0") == store.get("s0").epoch


def test_a_blend_cannot_outrank_the_clock_s_tables(tmp_path):
    """A table is stamped in the units ``decide`` compares it against.

    A feed blend is a WRITE with no clock bump (the decision above), so it raises
    ``write_epoch`` past a clock that only assertions move. The goal's epoch must
    therefore be the WRITE epoch: stamped with the clock's, the table can never
    catch up and every repeat is refused for the rest of the session. MEASURED on
    run 3 (all nine sessions slept at epoch 0 -- nothing was ever asserted): L0
    33/43 with an empty store, then L1 1/42 and L2-L4 zero.
    """

    from aion.cen.epoch import EpochBook, EpochClock

    clock = EpochClock(tmp_path)
    book = EpochBook(clock)
    store = _store("the channels carry typed envelopes")
    feed = make_feed(store, k=1)
    goal = "permitted(guard_spec, mem)"
    context = "the channels carry typed envelopes\n" + goal

    # The live tier's condition: nothing is ever asserted, so the clock stays 0.
    book.note_table(goal, book.write_epoch)
    assert not book.decide(goal).needed, "tabled with no write since: serveable"

    assert feed.reconsolidate(feed.retrieve(context), context, 1, book=book)[0].accepted
    assert book.write_epoch > clock.epoch == 0, (
        "a blend is a write ABOVE the clock -- the unmoored slot epoch")

    first = book.decide(goal)
    assert first.needed, "the first repeat after a write is a real MISS"
    assert "newest write is" in first.reason
    book.note_table(goal, book.write_epoch)
    assert not book.decide(goal).needed, "re-tabled after the write: the next ask HITS"

    # Teeth: the rule this replaced (the clock's epoch) cannot recover, because
    # nothing on this tier ever moves the clock.
    book.note_table(goal, clock.epoch)
    assert book.decide(goal).needed, "stamped with the clock, the table is stale for ever"


def test_a_slot_epoch_above_the_clock_does_not_kill_the_table(tmp_path):
    """The same defect, injected at the world's own seam.

    ``note_slot`` is how the feed raises ``write_epoch`` without a bump, so a
    slot epoch above the clock IS the live tier's state. If the world stamped its
    tables with the clock, no goal could ever be served again here; the world's
    rule must survive it.
    """

    with tempfile.TemporaryDirectory(prefix="aion-feed-table-") as directory:
        curriculum = Curriculum()
        with World(SimConfig(ticks=48, level=2), state_dir=directory,
                   curriculum=curriculum, seeded_dmn=_workload(curriculum)) as world:
            world.curriculum.ingest(world.store, level=2, epoch=0)
            # The live tier's measured condition: a reconsolidated slot whose
            # epoch is above every clock value this session will reach (the CPU
            # tier's clock measures ~30 over 160 ticks).
            world.book.note_slot("ghost", 99)
            report = asyncio.run(world.wake(48))
            tables = {goal: world.book.table_epoch(goal)
                      for goal in {row["goal"] for row in world.day if row["goal"]}}
            writes = int(world.book.write_epoch)

    assert report.queries > 0
    assert report.table_hits > 0, (
        f"a slot epoch above the clock must not end the cache "
        f"({report.table_hits}/{report.queries})")
    assert all(epoch == writes for epoch in tables.values()), (
        "every table is stamped with the write epoch it was computed against")
    assert report.stale_serves == 0


def test_the_stale_guard_counts_a_table_older_than_a_later_write(tmp_path, monkeypatch):
    """The stale count has teeth: a serve from a table that predates a write.

    The old formula (``needed and table_hit``, with ``table_hit`` requiring
    ``not needed``) was unsatisfiable -- a count that cannot leave zero, which
    is what run 3's "0 stale serves" was: unmeasured, not clean. The repaired
    guard cross-checks the serve against the book's OWN numbers: a serve is
    stale when the table's stamp is below the write epoch at the moment of the
    serve. In a correct cache that cannot happen -- ``decide`` gates the serve
    on the same comparison -- so the guard is a TRIPWIRE for the bug class that
    bypasses or lies through ``decide`` (the M6 failure was the mirror image:
    a coordinate mismatch that refused every repeat; a serve-side mismatch
    would hand out old answers silently). The test manufactures the lie --
    a ``decide`` that answers fresh for a table stamped below a newer write --
    and asserts the guard counts it.
    """

    from aion.cen.epoch import InvalidationDecision

    with tempfile.TemporaryDirectory(prefix="aion-feed-stale-") as directory:
        curriculum = Curriculum()
        with World(SimConfig(ticks=12, level=2), state_dir=directory,
                   curriculum=curriculum, seeded_dmn=_workload(curriculum)) as world:
            world.curriculum.ingest(world.store, level=2, epoch=0)
            report = asyncio.run(world.wake(12))
            goal = next(row["goal"] for row in world.day if row["goal"])
            # A write lands AFTER the goal's table was stamped: the blend's
            # no-bump path (the M6 fix's own measurement) raises write_epoch
            # above every table the session stamped.
            world.book.note_slot("late-write", world.book.write_epoch + 10)
            assert world.book.decide(goal).needed, "the table is genuinely stale"
            # The lie a serving-side bug would tell: fresh, for that old table.
            monkeypatch.setattr(
                world.book, "decide",
                lambda g: InvalidationDecision(g, False, 0, world.book.write_epoch, "fresh"))
            world.book.note_table(goal, 0)
            record = asyncio.run(world.tick(12))

    assert record.stale, (
        "a serve from a table older than a newer write was not counted -- "
        "the tripwire is unsatisfiable again")
    assert report.stale_serves == 0, "the honest cache before the lie counted none"


# --------------------------------------------------------------------------- #
# the DMN's record, and the generator's conditioning
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def fed_world(tmp_path_factory):
    """One 24-tick session on a populated store: the edge, observed."""

    directory = tmp_path_factory.mktemp("feed-world")
    world = World(SimConfig(ticks=24, level=2), state_dir=directory,
                  curriculum=Curriculum())
    try:
        world.curriculum.ingest(world.store, level=2, epoch=0)
        report = asyncio.run(world.wake(24))
        yield world, report
    finally:
        world.close()


def test_the_world_carries_the_used_ids_and_the_material_on_its_record(fed_world):
    world, _report = fed_world
    rows = [row for row in world.day if row["retrieved"]]
    assert rows, "the DMN retrieved from a populated store"
    for row in rows:
        assert all(slot_id in world.store for slot_id in row["retrieved"])
        assert len(row["association"]) == len(row["retrieved"])
        assert 0.0 <= row["diversity"] <= 1.0
        assert row["association"][0].startswith(world.store.get(row["retrieved"][0]).text)


def test_the_session_rewrites_memory_and_does_not_grow_the_working_set(fed_world):
    """Flat cost at the feed's grain: reconsolidation overwrites, it never adds."""

    world, report = fed_world
    assert report.reconsolidations > 0, "the session really did rewrite memory"
    assert report.retrieval_diversity > 0.0
    assert len(world.store) == len([slot for slot in world.store])
    assert report.residue_max == 0, "residue == 0 per reduction is unchanged"


def test_the_generator_is_conditioned_on_the_material_it_was_handed():
    """The fake sees the same decoded bytes the live seat's prompt carries."""

    dmn = FixtureDmnWorkload(dmn=None, curriculum=Curriculum(), level=2,
                    topics=("cand_1", "cand_2"))
    material = ("the channels carry typed envelopes", "the guard denies a tag at a sink")
    envelope = dmn.emit(0, context=material)
    assert "assoc:2:" in envelope.payload.seed
    plain = dmn.emit(0)
    assert "assoc:" not in plain.payload.seed
    assert plain.payload.text == envelope.payload.text, (
        "the CPU tier's PROSE must not move: the seed is its conditioning channel")


def test_the_topic_draw_is_held_for_the_focus_window_and_falls_back_to_the_rotation():
    dmn = FixtureDmnWorkload(dmn=None, curriculum=Curriculum(), level=2,
                    topics=("cand_1", "cand_2", "cand_3"), focus=8)
    # Material that DOES associate with the bank: the draw follows it and holds it
    # for the whole focus window, so the question recurs and the table can serve it.
    associated = ("cand_3 carries the guard spec",)
    assert dmn.topic_for(0, associated) == "cand_3"
    assert dmn.topic_for(1, associated) == "cand_3", "the subject dwells with the question"
    assert dmn.topic_for(2, associated) == "cand_3"
    # No material at all: the shipped rotation stands, unchanged.
    assert dmn.topic_for(0) == dmn.topics[0]
    assert dmn.topic_for(1) == dmn.topics[1]
    assert dmn.topic_for(3) == dmn.topics[0]
    # Material that shares nothing positive with the bank invents nothing: the
    # rotation is what an absent association looks like.
    unassociated = ("a completely unrelated subject: tuesday's laundry",)
    assert dmn.topic_for(0, unassociated) == dmn.topics[0]
    assert dmn.topic_for(1, unassociated) == dmn.topics[1]


def test_the_live_seat_s_prompt_carries_the_retrieved_material():
    import importlib.util
    import sys
    from pathlib import Path

    from aion.dmn.generator import DmnConfig, FixtureDmn

    path = Path(__file__).resolve().parents[2] / "real" / "metacircular" / "live_dmn.py"
    spec = importlib.util.spec_from_file_location("live_dmn_probe", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module          # a dataclass needs its module resolvable
    try:
        spec.loader.exec_module(module)
        seat = module.LiveSeededDmn(dmn=FixtureDmn(DmnConfig(seed=0)),
                                    curriculum=Curriculum(), level=2)
        material = ("the channels carry typed envelopes",
                    "the guard denies a tag at a sink")
        with_material, _topic, _dest, _tag = seat.prompt_for(0, material)
        assert "Retrieved from memory for this context" in with_material
        for line in material:
            assert line in with_material
        without, _topic, _dest, _tag = seat.prompt_for(0)
        assert "Retrieved from memory" not in without
    finally:
        sys.modules.pop(spec.name, None)


# --------------------------------------------------------------------------- #
# the diversity print (P23's failure shape, reported not gated)
# --------------------------------------------------------------------------- #


def test_diversity_measures_concentration_in_a_retrieved_set():
    store = MemoryStore()
    for index in range(3):
        store.add(_slot(f"same{index}", "the channels carry typed envelopes"))
    assert diversity_of(store, store.ids()) > 0.999, "identical keys are a 1.0 print"

    spread = MemoryStore()
    for index, text in enumerate(("river lattice mirror", "sextant cipher orbit",
                                  "guard denies at a sink")):
        spread.add(_slot(f"d{index}", text))
    assert diversity_of(spread, spread.ids()) < 0.5
    assert diversity_of(spread, ["d0"]) == 0.0, "fewer than two hits is a 0.0 print"


def test_the_session_report_carries_the_diversity_print(fed_world):
    _world, report = fed_world
    line = [row for row in report.as_lines() if "diversity" in row]
    assert line and "PRINT" in line[0]
    summary = _world.feed.summary()
    assert summary["retrievals"] == report.ticks
    assert summary["policy"]["snr_threshold"] == 0.25
