"""The dream: the DMN's generative pass over the day, and the door it must use.

What this suite holds, and why each claim needs a test rather than a paragraph:

* the dream RUNS where the plan puts it -- after the consolidation, over the day's
  material, with the twin's thinking flag RECORDED (the CPU fixture does not
  deliberate; the flag is a property of the twin being modelled);
* the CEN's verify-and-promote is the ONLY door: a dream whose goal the engine
  refuses leaves no trace (no slot, no baseline row), and a dream whose goal it
  answers is promoted EXACTLY ONCE;
* the dream adds no working set: no slot, no prune-inventory entry, residue == 0,
  and the tabled subgoals it created are dropped unless the day asked them;
* P23 binds at the dream grain -- the retrieval is cosine and nothing else -- and
  the R4 guards (blend-SNR floor, per-slot rate limit) decide every blend;
* an unwired sleep is unchanged: no dream pass, no report line;
* the dream is seeded: the same session dreams the same dreams.

Every test is CPU-tier, seeded, and spends no network and no model turn.
"""

from __future__ import annotations

import asyncio
import tempfile
from typing import Any, Sequence

from aion.bus.envelope import CandidatePayload, Kind, Node
from aion.dmn.dream import (
    DREAM_MODEL,
    DreamConfig,
    DreamDmn,
    DreamMaterial,
    replay_corpus,
)
from aion.dmn.feed import MemoryFeed
from aion.guard.tags import GuardTag, build_envelope
from aion.memory.codecs import ReconsolidationPolicy
from aion.memory.search import cosine_topk
from aion.sim.world import SimConfig, World
from aion.sleep.cycle import read_baseline
from aion.training.curriculum import Curriculum

TICKS = 40
LEVEL = 2


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def _world(directory: str, *, dream: Any = None, dreamer: Any = None,
           ticks: int = TICKS, image_period: int = 0) -> World:
    return World(
        SimConfig(ticks=ticks, level=LEVEL, image_period=image_period),
        state_dir=directory,
        curriculum=Curriculum(),
        image_corpus="fixtures/vision" if image_period else None,
        dream=dream,
        dreamer=dreamer,
    )


def _session(world: World, ticks: int = TICKS) -> Any:
    world.curriculum.ingest(world.store, level=LEVEL, epoch=0)
    asyncio.run(world.wake(ticks))
    return world.sleep()


class _StubDreamer:
    """A dreamer that emits ONE fixed candidate, whatever the memory.

    ``text`` picks the goal: "is guard_spec denied at effector" is a question the
    core ANSWERS (guard_spec is restricted, effector is a sink); "is derived denied
    at effector" is one it refuses (derived is not restricted).
    """

    thinking = True
    model = "stub-dream-dmn"

    def __init__(self, text: str) -> None:
        self.text = text
        self.emitted = 0

    def dream(self, material: DreamMaterial, *, tick: int = 0, epoch: int = 0,
              context: Sequence[str] = ()) -> Any:
        self.emitted += 1
        return build_envelope(
            kind=Kind.CANDIDATE,
            payload=CandidatePayload(text=self.text, terms=[], seed="(dream stub)",
                                     retrieved=[]),
            src=Node.DMN, dst=Node.JEV, id=f"stub-{self.emitted}", ts=float(tick),
            epoch=int(epoch), producer="stub-dream-dmn",
        )


class _RecordingFeed(MemoryFeed):
    """The waking feed, recording every retrieval the dream asked it for."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.asked: list[Any] = []

    def retrieve(self, context: str) -> Any:
        retrieval = super().retrieve(context)
        self.asked.append(retrieval)
        return retrieval


# --------------------------------------------------------------------------- #
# the stage, and the seam
# --------------------------------------------------------------------------- #


def test_the_dream_runs_after_the_consolidation_with_thinking_on():
    with tempfile.TemporaryDirectory() as directory:
        with _world(directory, dream=DreamConfig(replay_limit=4)) as world:
            report = _session(world)
    dream = report.dream
    assert dream is not None
    assert dream.thinking is True
    assert dream.model == DREAM_MODEL
    assert dream.replayed == 4
    assert dream.emitted == dream.replayed
    # The consolidation half still ran: the dream is ADDED to the cycle, not a
    # replacement for it.
    assert report.replayed > 0
    assert any("dream: thinking ON" in line for line in report.as_lines())


def test_the_fixture_records_the_thinking_flag_and_the_image():
    dreamer = DreamDmn(DreamConfig())
    material = DreamMaterial(tick=3, text="does cand_3 reach dmn",
                             image={"id": "img-deadbeef", "path": "cross.png"})
    envelope = dreamer.dream(material, tick=3, epoch=7)
    assert "thinking=on" in envelope.payload.seed
    assert DREAM_MODEL in envelope.payload.seed
    assert "img-deadbeef" in envelope.payload.seed
    assert dreamer.images == ["img-deadbeef"]
    # The tag is the CLASSIFIER's, assigned at envelope-build time like every other
    # producer's: a dream does not decide its own routing class.
    assert envelope.tag is GuardTag.DERIVED


def test_the_dream_replays_the_day_including_its_pictures():
    with tempfile.TemporaryDirectory() as directory:
        with _world(directory, dream=DreamConfig(replay_limit=6),
                    image_period=7) as world:
            report = _session(world)
    assert report.dream.replayed == 6
    assert report.dream.images > 0, "the day carried images and the dream replayed none"


def test_replay_corpus_spans_the_day_by_a_stride():
    day = [{"tick": index, "candidate": CandidatePayload(
        text=f"does cand_{index} reach dmn", terms=[], seed="", retrieved=[]),
        "association": (), "image": None, "goal": None} for index in range(100)]
    corpus = replay_corpus(day, limit=4)
    assert [item.tick for item in corpus] == [0, 25, 50, 75]


def test_a_day_with_no_material_dreams_nothing():
    assert replay_corpus([], limit=8) == ()
    assert replay_corpus([{"tick": 0}], limit=8) == ()


# --------------------------------------------------------------------------- #
# D5: the CEN's verify-and-promote is the only door
# --------------------------------------------------------------------------- #


def test_a_refused_dream_leaves_no_trace_in_the_store_or_the_baseline():
    with tempfile.TemporaryDirectory() as directory:
        dreamer = _StubDreamer("is derived denied at effector")
        with _world(directory, dream=DreamConfig(replay_limit=4),
                    dreamer=dreamer) as world:
            world.curriculum.ingest(world.store, level=LEVEL, epoch=0)
            before = len(world.store)
            asyncio.run(world.wake(TICKS))
            report = world.sleep()
            after = len(world.store)
        baseline = read_baseline(directory)
    assert dreamer.emitted == report.dream.replayed > 0
    assert report.dream.promoted == ()
    assert report.dream.refused, "a refused dream must be RECORDED, not dropped silently"
    assert after == before, "an unverified dream wrote a slot"
    assert not [rule for rule in baseline.promoted if rule.verified_by == "dream"]


def test_a_verified_dream_is_promoted_exactly_once():
    with tempfile.TemporaryDirectory() as directory:
        dreamer = _StubDreamer("is guard_spec denied at effector")
        with _world(directory, dream=DreamConfig(replay_limit=4),
                    dreamer=dreamer) as world:
            world.curriculum.ingest(world.store, level=LEVEL, epoch=0)
            asyncio.run(world.wake(TICKS))
            report = world.sleep()
        baseline = read_baseline(directory)
    dream_rows = [rule for rule in baseline.promoted if rule.verified_by == "dream"]
    assert len(dream_rows) == 1
    assert dream_rows[0].goal == "denied(guard_spec, effector)"
    assert report.dream.promoted == ("denied(guard_spec, effector)",)
    # The SAME dream re-derived from every memory is promoted once; the rest are
    # recorded as already permanent rather than written again.
    assert any("already permanent" in why for _tick, why in report.dream.refused)


def test_the_dream_writes_no_slot_and_drops_its_own_tables():
    with tempfile.TemporaryDirectory() as directory:
        with _world(directory, dream=DreamConfig(replay_limit=5)) as world:
            world.curriculum.ingest(world.store, level=LEVEL, epoch=0)
            asyncio.run(world.wake(TICKS))
            before = (len(world.store), len(world.tables))
            report = world.sleep()
            after = (len(world.store), len(world.tables))
    assert report.dream.flat, report.dream.as_lines()
    assert after == before
    assert report.dream.residue_after == 0
    assert report.dream.tables_dropped > 0


# --------------------------------------------------------------------------- #
# the guards, at the dream grain
# --------------------------------------------------------------------------- #


def test_the_selection_ban_binds_at_the_dream_grain():
    """Cosine only: the dream's ranking is the plain one, priority ignored."""

    with tempfile.TemporaryDirectory() as directory:
        # The SNR floor rejects every blend, so the keys are the ones the dream
        # ranked against when it re-ranks them here.
        policy = ReconsolidationPolicy(snr_threshold=0.99)
        with _world(directory, dream=DreamConfig(replay_limit=3)) as world:
            world.feed = _RecordingFeed(store=world.store, k=4, policy=policy)
            world.curriculum.ingest(world.store, level=LEVEL, epoch=0)
            asyncio.run(world.wake(TICKS))
            store = world.store
            # Decay the priority of a slot the day's own retrieval ranks: a
            # priority-weighted ranking would move it, a cosine ranking cannot.
            top = world.feed.retrieve("does cand_3 reach dmn").ids
            if top:
                store.get(top[0]).priority = 0.0
            report = world.sleep()
            asked = list(world.feed.asked)
    assert report.dream.retrievals > 0
    checked = differs = 0
    for retrieval in asked:
        if retrieval.key is None or not retrieval.associations:
            continue
        plain = [slot_id for slot_id, _ in cosine_topk(store, retrieval.key, 4,
                                                       use_priority=False)]
        weighted = [slot_id for slot_id, _ in cosine_topk(store, retrieval.key, 4,
                                                          use_priority=True)]
        assert retrieval.ids == plain
        checked += 1
        if weighted != plain:
            differs += 1
    assert checked > 0
    assert differs > 0, "the store was not built to break the selection ban"


def test_the_r4_rate_limit_binds_at_the_dream_grain():
    with tempfile.TemporaryDirectory() as directory:
        policy = ReconsolidationPolicy(max_blends=0, window=1000, snr_threshold=0.0)
        with _world(directory, dream=DreamConfig(replay_limit=4)) as world:
            world.feed = MemoryFeed(store=world.store, k=4, policy=policy)
            world.curriculum.ingest(world.store, level=LEVEL, epoch=0)
            asyncio.run(world.wake(TICKS))
            report = world.sleep()
    assert report.dream.retrievals > 0
    assert report.dream.blends_accepted == 0
    assert report.dream.blends_rate_limited > 0


def test_the_blend_snr_floor_binds_at_the_dream_grain():
    with tempfile.TemporaryDirectory() as directory:
        policy = ReconsolidationPolicy(max_blends=3, window=1000, snr_threshold=0.99)
        with _world(directory, dream=DreamConfig(replay_limit=4)) as world:
            world.feed = MemoryFeed(store=world.store, k=4, policy=policy)
            world.curriculum.ingest(world.store, level=LEVEL, epoch=0)
            asyncio.run(world.wake(TICKS))
            report = world.sleep()
    assert report.dream.retrievals > 0
    assert report.dream.blends_accepted == 0
    assert report.dream.blends_snr_rejected > 0


def test_the_dream_does_not_move_the_epoch_clock():
    """A blend is a per-slot ledger note, not a clock bump (the invalidation law)."""

    with tempfile.TemporaryDirectory() as directory:
        with _world(directory, dream=DreamConfig(replay_limit=4)) as world:
            world.curriculum.ingest(world.store, level=LEVEL, epoch=0)
            asyncio.run(world.wake(TICKS))
            report = world.sleep()
            after = int(world.clock.epoch)
    # ONE bump per cycle: the cycle's own `sleep:N` advance, and nothing from the
    # dream's blends.
    assert after == report.epoch_after


# --------------------------------------------------------------------------- #
# additivity and determinism
# --------------------------------------------------------------------------- #


def test_an_unwired_sleep_has_no_dream_at_all():
    with tempfile.TemporaryDirectory() as directory:
        with _world(directory) as world:
            report = _session(world)
        baseline = read_baseline(directory)
    assert report.dream is None
    assert not any("dream" in line for line in report.as_lines())
    assert not [rule for rule in baseline.promoted if rule.verified_by == "dream"]


def test_the_dream_is_seeded_and_reproduces():
    outcomes = []
    for _ in range(2):
        with tempfile.TemporaryDirectory() as directory:
            with _world(directory, dream=DreamConfig(replay_limit=4)) as world:
                report = _session(world)
        outcomes.append((report.dream.promoted,
                         tuple(tick for tick, _why in report.dream.refused),
                         report.dream.tables_dropped))
    assert outcomes[0] == outcomes[1]
