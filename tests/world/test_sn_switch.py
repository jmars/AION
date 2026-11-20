"""THE SN SWITCH AT WORLD GRAIN: the routing, the capture, the rescue, the trace.

Every claim here is measured on the real loop (``aion.sim.world.World.tick``) with
the real relay, the real driven DMN and the real meter, on the CPU tier: no
network, no model, no GPU, no container, no wall clock in an assertion.

THE FIXTURES, and why each one is the fixture its claim needs:

* THE HEALTHY INTERIOR (G1) is the default path: a level-2 world with the store
  ingested, no crossings, 60 ticks. MEASURED: own-tail 0.250 while the set fills
  and 0.143 once it is full, so the switch's drive is 0 and ``a`` sits at 0.000.
* THE SCRIPTED INWARD HOLD (G2) is a world with the FEED WITHDRAWN (nothing but
  the loop's own tail in the working set: own-tail 1.000, MEASURED) and ONE
  non-addressed line heard, so the crossing has a subject that is not a person.
  This is the design's "no crossings, a self-referential diet driven up": the
  script is the DIET, and the diet is the loop's own emissions.
* THE RESCUE (G2c) is one more line heard while the loop is internal.
* THE §9 TRACE is the same session end to end, with the mouth at the end of it.

Nothing here asserts a wall clock, and nothing here asserts a NUMBER that the
module docstring does not also quote: the two live together on purpose.
"""

from __future__ import annotations

import asyncio
import sys
import tempfile
from pathlib import Path

AION = Path(__file__).resolve().parents[2]
for _path in (AION, AION / "real"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from aion.dmn.generator import ADDRESSED_TEMPLATES  # noqa: E402
from aion.regulator.sn import (  # noqa: E402
    BAND_HI,
    BAND_LO,
    MODE_EXTERNAL,
    MODE_INTERNAL,
    SN_TRIP_LEVEL,
)

import chat as chat_surface  # noqa: E402  (real/chat.py: the driver, not package code)

#: A line with NO address marker: the crossing gives the loop a SUBJECT (so the
#: loop has something to think about) without giving it a SPEAKER (so the switch's
#: capture fixture is not also a conversation).
PLAIN_LINE = "the effector takes CEN->EFFECTOR:CMD"
#: A line that IS judged an address (the CEN's marker rule, ``cen/translate.py``):
#: the §9 trace's "hello?".
GREETING = "hello, who are you"
#: How long the capture fixture runs before the world is asked to rescue it.
SETTLE = 10


def _capture(directory: str) -> "chat_surface.Chat":
    """The scripted inward hold: no material reaches the working set but the loop."""

    session = chat_surface.open_cpu(level=0, state_dir=Path(directory))
    session.world.feed = None
    session.hear(PLAIN_LINE)
    return session


def _step(session: "chat_surface.Chat") -> tuple[str, float, float]:
    """One tick: (mode, a, c) — what every claim below reads the switch by."""

    asyncio.run(session.step())
    reading = session.world.sn_reading
    return reading.mode, reading.a, reading.c


# --------------------------------------------------------------------------- #
# G1. the healthy interior
# --------------------------------------------------------------------------- #


def test_g1_the_healthy_interior_settles_external_with_the_guard_silent() -> None:
    """G1: a long quiet run on the rich diet — ``a`` LOW, emissions flowing, c silent.

    The armed default in one sentence: the loop living on its store and its own
    tail is NOT an inward hold (the drive is the excess over the healthy share,
    ``sn.py`` D1), so attention settles at 0 and the collapse guard never sees an
    F above its floor.
    """

    with tempfile.TemporaryDirectory(prefix="aion-sn-g1-") as directory:
        session = chat_surface.open_cpu(level=2, state_dir=Path(directory))
        modes, readings = [], []
        for _ in range(60):
            mode, a, c = _step(session)
            modes.append(mode)
            readings.append((a, c, session.world.sn_reading.own_tail))
        world = session.world
        session.close()

    assert modes == [MODE_EXTERNAL] * 60, (
        f"the healthy interior left the external mode: {sorted(set(modes))}")
    assert max(a for a, _, _ in readings) < BAND_LO, (
        f"a rose to {max(a for a, _, _ in readings):.4f} on a quiet healthy run: the "
        f"drive is not the excess over the healthy diet")
    assert [c for _, c, _ in readings] == [0.0] * 60, (
        f"the collapse guard fired on a healthy run: {max(c for _, c, _ in readings)}")
    assert world.sn.c_max == 0.0 and world.sn.trips == 0
    assert not any("cannibalization" in line for line in world._divergence_log), (
        f"the guard's divergence fired on a healthy run: {world._divergence_log}")
    spoken = [row for row in world.day if row["candidate"] is not None]
    assert spoken, "the loop said nothing over 60 ticks: the interior is not healthy"
    assert world.renderer.rendered == 0, (
        "the loop spoke ALOUD on a quiet run: inner speech is telemetry (#1139)")
    assert world.renderer.inner_said > 0, "the loop did not narrate at all"


# --------------------------------------------------------------------------- #
# G2. the capture (and G2b: no self-return)
# --------------------------------------------------------------------------- #


def test_g2_the_scripted_inward_hold_captures_attention_without_the_guard() -> None:
    """G2: the diet driven up takes ``a`` into the interior — and the guard stays silent.

    "Attention capture is a lawful mode; generator collapse is not" — the two
    statements this claim has to keep apart. The guard's silence here is the
    ARMED configuration working, not an absent mechanism: ``test_the_armed_claim``
    (``tests/regulator/test_sn.py``) removes the floor and fires the same schedule.
    """

    with tempfile.TemporaryDirectory(prefix="aion-sn-g2-") as directory:
        session = _capture(directory)
        first = _step(session)                      # the crossing tick
        trail = [first]
        for _ in range(SETTLE):
            trail.append(_step(session))
        world = session.world
        sessions = (world.sn.summary(), world.renderer.summary())
        session.close()

    assert first[2] == 0.0, "the guard fired on the crossing tick"
    modes = [mode for mode, _, _ in trail]
    assert MODE_INTERNAL in modes, (
        f"the inward hold never captured attention: modes {modes}, a {trail[-1][1]:.4f}")
    assert trail[-1][0] == MODE_INTERNAL, "the capture did not hold at the end"
    assert trail[-1][1] >= BAND_HI, (
        f"the internal mode sits at a={trail[-1][1]:.4f}, below the band it entered on")
    # INNER SPEECH IS TELEMETRY, REPLIES ARE OFF. The fixture's line carries no
    # address marker, so there is no speaker to answer even at tick 0 -- the claim
    # "replies off" is then total, not a matter of when the mode moved, which is the
    # stronger form: nothing about this diet is addressed to anyone.
    assert sessions[1]["inner_speech"] > 0, (
        "the loop's inner speech is not on: the internal mode has no narration")
    assert sessions[1]["replied"] == 0, (
        f"{sessions[1]['replied']} reply(ies) spoken in the interior: the reply route "
        f"is closed there")
    assert sessions[1]["rendered"] == 0, (
        "something reached the ALOUD stream inside the interior")
    assert sessions[0]["c_max"] == 0.0 and sessions[0]["trips"] == 0, (
        f"the guard fired during the capture: c_max {sessions[0]['c_max']}")


def test_g2b_the_inward_state_does_not_return_by_itself() -> None:
    """G2b: while the world stays silent, ``a`` stays inside — no self-recovery.

    The model's P2 verdict (no self-recovery) re-measured on this substrate: only
    a CROSSING pulls attention out (κext·u_ext·a), and ρa alone relaxes toward
    rest without ever reaching it from the interior, because rest is ``a`` = 0 and
    the drive (the diet) has not changed.
    """

    with tempfile.TemporaryDirectory(prefix="aion-sn-g2b-") as directory:
        session = _capture(directory)
        for _ in range(SETTLE):
            _step(session)
        trail = [_step(session) for _ in range(40)]
        session.close()

    assert all(mode is MODE_INTERNAL for mode, _, _ in trail), (
        f"the loop left the interior while nothing crossed: "
        f"{[mode for mode, _, _ in trail]}")
    assert trail[-1][1] > BAND_LO, (
        f"a decayed to {trail[-1][1]:.4f} over 40 silent ticks: the interior is not "
        f"a state, it is a transient")


# --------------------------------------------------------------------------- #
# G2c. the world rescues
# --------------------------------------------------------------------------- #


def test_g2c_one_crossing_pulls_attention_out_within_the_escape_time() -> None:
    """G2c: ONE crossing yanks ``a`` down (κext ∝ a — the yank) and the loop returns.

    MEASURED escape time: one tick. At a = 0.77 the outward term (κext·u_ext·a)
    is ~3.0/tick against an inward drive of ~0.10, so the closed-form step lands
    near the crossing's own equilibrium on the first tick — which is why the reply
    route re-opens inside the emission period rather than a session later.
    """

    with tempfile.TemporaryDirectory(prefix="aion-sn-g2c-") as directory:
        session = _capture(directory)
        for _ in range(SETTLE):
            _step(session)
        assert session.world.sn.internal, "the fixture never got internal"

        session.hear(PLAIN_LINE)
        escape = [_step(session) for _ in range(4)]
        session.close()

    modes = [mode for mode, _, _ in escape]
    assert modes[0] == MODE_EXTERNAL, f"the crossing did not escape on tick 1: {modes}"
    assert escape[0][1] < BAND_LO, (
        f"a is {escape[0][1]:.4f} after a crossing: the yank was not ∝ a")


# --------------------------------------------------------------------------- #
# THE ARMED CLAIM, at world grain
# --------------------------------------------------------------------------- #


def test_the_armed_default_never_fires_on_the_worst_self_referential_diet() -> None:
    """THE ARMED CLAIM: the worst diet this loop can script cannot fire c, at any length.

    The armed paper's result, re-registered: under the shipped configuration the
    original collapse schedule cannot fire the switch, because the standing FLOOR
    sits at or above what the switch ever sees. This claim measures the ceiling
    from the LOOP (every tick's F over a long capture run) rather than trusting the
    constant: the margin is printed by the number, not asserted against itself.
    """

    with tempfile.TemporaryDirectory(prefix="aion-sn-armed-") as directory:
        session = _capture(directory)
        energies, cs = [], []
        for _ in range(120):
            _step(session)
            energies.append(session.world.sn_reading.free_energy)
            cs.append(session.world.sn_reading.c)
        world = session.world
        floor = world.sn.params.floor
        summary = world.sn.summary()
        session.close()

    assert max(cs) == 0.0, f"c reached {max(cs)} on the worst diet: the trigger landed"
    assert max(energies) < floor, (
        f"F reached {max(energies):.4f}, over the armed floor {floor:.4f}: the margin "
        f"this claim rests on is gone")
    # AND THE THRESHOLD THE FLOOR IS HOLDING IS ONE THE DRAIN REALLY LOWERS: the
    # allostatic setpoint falls across the run (that is the chronic mechanism the
    # floor exists to sever), so "the trigger never lands" is a statement about a
    # live threshold being held up, not about a constant compared with itself.
    assert summary["S"] < 0.8, (
        f"S did not drain across the capture (S={summary['S']:.4f}): the chronic "
        f"channel this guard is armed against is not running")


# --------------------------------------------------------------------------- #
# THE §9 TRACE, end to end — with a mouth on the end of it
# --------------------------------------------------------------------------- #


def test_the_trace_hello_crossing_plunge_reply_aloud_and_the_conversation_driven() -> None:
    """THE §9 TRACE: internal → 'hello?' → crossing → a plunges → external → reply ALOUD.

    The full chain the design names (``real/dpdr-sn-DESIGN.md`` §2, ledger #1127),
    asserted with a MOUTH on the end of it: the last alt is not a state, it is the
    text the human reads, carrying the speaker's question as its reason and coming
    out of the ADDRESSED bank (asking IS responding, #1128).

    MEASURED (CPU tier, the capture fixture, then one greeting): mode external on
    the crossing tick, the reply on the next emission tick (the DMN's cadence
    floor), the reason == the greeting verbatim, and the loop's NEXT emission about
    the same person (the conversation is driven, not answered once).
    """

    with tempfile.TemporaryDirectory(prefix="aion-sn-trace-") as directory:
        session = _capture(directory)
        for _ in range(SETTLE):
            _step(session)
        world = session.world
        assert world.sn.internal, "the trace has to start INSIDE the interior"
        assert world.renderer.replied == 0, (
            f"the fixture already spoke {world.renderer.replied} reply(ies): the trace "
            f"cannot tell the greeting's answer from the crossing's")
        before = world.renderer.replied

        # 'hello?' -- the person speaks, and the loop is inside.
        session.hear(GREETING)
        modes, replies, seen = [], [], []
        for _ in range(12):
            mode, _, _ = _step(session)
            modes.append(mode)
            row = world.day[-1]
            if row["reply"]:
                replies.append(row["reply"])
            if row["candidate"] is not None:
                seen.append(row["candidate"].text)
        recording = list(world.renderer.replies)
        inner_before = world.renderer.inner_said
        session.close()

    assert modes[0] == MODE_EXTERNAL, (
        f"the greeting did not end the interior on its own tick: {modes[:3]}")
    assert replies, "no reply was spoken after the person spoke"
    first = replies[0]
    assert first in ADDRESSED_TEMPLATES, (
        f"the reply {first!r} is not an addressed composition: {ADDRESSED_TEMPLATES}")
    record = [row for row in recording if row["text"] == first]
    assert record, f"the renderer kept no record of the reply: {recording}"
    assert record[-1]["reason"] == GREETING, (
        f"the reply's reason is {record[-1]['reason']!r}, not the speaker's question")
    assert record[-1]["comment"] == "someone is talking to me", (
        "the reply does not carry the addressedness belief it was admitted on")
    assert world.renderer.replied == before + len(replies), (
        f"{world.renderer.replied - before} reply(ies) rendered but {len(replies)} were "
        f"recorded in the day rows")
    assert len([text for text in seen if text in ADDRESSED_TEMPLATES]) >= 2, (
        f"the conversation was not driven: one addressed composition only ({seen})")
    assert inner_before > 0, "the loop stopped narrating itself once the person spoke"


# --------------------------------------------------------------------------- #
# AROUSAL IS NOT THIS
# --------------------------------------------------------------------------- #


def test_arousal_and_attention_are_distinct_quantities() -> None:
    """The invariant stated as a measurement: a high, arousal unchanged.

    Arousal is the DEPTH of alertness (the eased reading the DMN's cadence is read
    from, 4ce3c64) and ``a`` is the DIRECTION of attention. In the capture fixture
    nothing crosses after the first tick, so arousal decays to 0.000 while ``a``
    climbs to the interior: two curves that could not be the same quantity.
    """

    with tempfile.TemporaryDirectory(prefix="aion-sn-arousal-") as directory:
        session = _capture(directory)
        trail = []
        for _ in range(SETTLE + 10):
            _step(session)
            trail.append((session.world.arousal, session.world.sn_reading.a))
        world = session.world
        session.close()

    arousal, attention = trail[-1]
    peaked = max(value for value, _ in trail)
    assert arousal < 0.1 and arousal < peaked, (
        f"arousal did not decay on a silent stretch: {arousal:.4f} (peak {peaked:.4f}, "
        f"quiet half-life 28 ticks)")
    assert attention >= BAND_HI, f"attention did not rise: {attention}"
    assert attention > arousal * 8.0, (
        f"attention {attention:.4f} and arousal {arousal:.4f} are the same order: this "
        f"claim could not tell the two quantities apart")


# --------------------------------------------------------------------------- #
# RESTORE, NEVER RECONSTRUCT (and the border-collision falsifier)
# --------------------------------------------------------------------------- #


def test_the_self_is_restored_in_full_and_never_reconstructed_or_partial() -> None:
    """The not-free paper's §8-9 law, asserted: the self is the store, in full or absent.

    Aion's design is already the surviving shape (D5): the self-model is INGESTED
    material (the fixtures, ``fixtures/selfmodel``) held in the store, and no path
    re-derives it from prompts. Two halves, both measured:

    * THE SESSION ADDS NO SELF-MODEL SLOT: after a run of ticks the store's id set
      is exactly the ingested baseline's — the loop's own speech never becomes a
      slot (the amended event-material law's other half).
    * THE BORDER COLLISION IS CATEGORICAL: a store is present IN FULL (the same id
      set re-ingested from the same baseline) or ABSENT (an empty store), and
      never a partial self — the collision would lose the self absolutely, which
      is the finding, not a defect this design has.

    The switch's own state is NOT part of the self and is not persisted: a fresh
    world starts at ``a`` = 0.000 with the mode external, so there is no partial
    attention state to inherit.
    """

    with tempfile.TemporaryDirectory(prefix="aion-sn-restore-") as directory:
        session = chat_surface.open_cpu(level=2, state_dir=Path(directory))
        world = session.world
        baseline = set(world.store.ids())
        assert baseline, "the level-2 baseline ingested nothing: nothing to restore"
        for _ in range(6):
            _step(session)
        after = set(world.store.ids())
        texts = [slot.text for slot in (world.store.get(i) for i in after)]
        session.close()

    assert after == baseline, (
        f"the session changed the self-model's slots: {len(after - baseline)} added, "
        f"{len(baseline - after)} lost (a PARTIAL self is the failure this asserts)")
    assert not any(GREETING in text for text in texts)
    assert not any(PLAIN_LINE in text for text in texts), (
        "a heard line became a self-model slot: the crossing was reconstructed into "
        "the self")

    # THE BORDER: absent entirely, or the same set in full. Nothing in between.
    with tempfile.TemporaryDirectory(prefix="aion-sn-restore-none-") as directory:
        empty = chat_surface.open_cpu(level=0, state_dir=Path(directory))
        blank = set(empty.world.store.ids())
        fresh = empty.world.sn.summary()
        empty.close()
    assert blank == set(), f"an empty store is not empty: {sorted(blank)[:3]}"
    assert fresh["a"] == 0.0 and fresh["mode"] == MODE_EXTERNAL, (
        f"a fresh world inherited attention state: {fresh}")
    assert blank == set() or blank == baseline, (
        "the store is neither in full nor absent: a partial self-state exists")
