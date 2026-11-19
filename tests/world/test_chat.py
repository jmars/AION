"""The chat surface at gate grain: the loop HEARS, it SPEAKS, and it is not told.

Every claim here is measured on the real loop (``aion.sim.world.World.tick``) and
the real relay (``aion.interface.thalamus.Thalamus``), on the CPU tier: no network,
no model, no GPU, no container, no wall clock inside an assertion. The sessions are
SHORT (a handful of ticks) because the driver (``real/chat.py``) is what runs a
long one; these are the claims, at the smallest size that still measures them.

THE CLAIMS, and why each one is a claim rather than a restatement:

1. THE NO-INJECTION LAW (the design's teeth). A human line is submitted as an
   EVENT; it crosses the relay's existing ``SENSORY -> ODE`` edge and perturbs the
   ODE's state. It does NOT become the tick's sensory line, the memory feed's
   retrieval key, or the DMN's context. Measured here by running the same loop
   twice — once with a line heard, once with nothing heard — and asserting the day
   rows' retrieval key material (``retrieved``, ``association``, the emission's
   text and seed) are IDENTICAL on every tick, while the ODE state is not.

2. SALIENCE ORDER. A crossing is the relay's decision, not the sender's: several
   queued events cross in descending salience, one per tick at rest.

3. THE GUARD APPLIES TO THE HUMAN — at the grain where it can bite. A TEXT event
   cannot reach a confident detection (every text shape the classifier sees is
   ambiguity-only, and ``Node.ODE`` is not a restricted destination), so a typed
   line is tolerated as a stimulus; that is asserted, not glossed. An event that
   CARRIES a confident restricted payload, submitted through the same
   ``Thalamus.submit`` door, is quarantined and never crosses.

4. SPEECH IS NOT CONDITIONED ON INPUT. Every tick emits at least one line, whether
   or not anything was heard: the loop's own life. The compact view prints the
   loop's OUTPUTS only; the internals appear only at ``--verbosity full`` and only
   behind the telemetry marker.

5. NO SENDER PRIVILEGE. The driver's event carries the constructor's own fields and
   nothing else (no marker, no payload, no urgency override), and a line the relay
   has already heard scores lower novelty — attention, not identity.

6. THE BOUNDARY. ``:sleep`` runs one maintenance cycle and consolidates; residues
   are 0 per reduction, at the close and after the cycle; the store does not grow;
   ``:quit`` closes the session cleanly.
"""

from __future__ import annotations

import asyncio
import io
import sys
import tempfile
from pathlib import Path

import pytest

AION = Path(__file__).resolve().parents[2]
for _path in (AION, AION / "real"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from aion.interface.thalamus import Event, EventClass  # noqa: E402

import chat as chat_surface  # noqa: E402  (real/chat.py: the driver, not package code)

TICKS = 10
LINE = "hello, who are you"


def _open(directory: str) -> chat_surface.Chat:
    return chat_surface.open_cpu(level=2, state_dir=Path(directory))


def _drive(directory: str, lines: list[str], *,
           ticks: int | None = TICKS) -> tuple[chat_surface.Chat, str, int]:
    """One headless session: a PRE-LOADED inbox, a fixed tick cap, no sleeps."""

    session = _open(directory)
    inbox: asyncio.Queue = asyncio.Queue()
    for line in lines:
        inbox.put_nowait(line)
    out = io.StringIO()
    rc = asyncio.run(chat_surface.run_loop(session, inbox, ticks=ticks, tick_s=0.0,
                                           out=out))
    return session, out.getvalue(), rc


def _rows(session: chat_surface.Chat) -> list[tuple[object, ...]]:
    """The day rows' RETRIEVAL-KEY material, per tick — what the feed was keyed on.

    ``association`` is the material the DMN was conditioned on, decoded from the
    slots the feed retrieved; ``candidate.text``/``seed`` are the emission and the
    CPU tier's conditioning channel. If any of these move when an event crosses,
    the event reached the generator, which is exactly what the ruling forbids.
    """

    return [
        (tuple(row["retrieved"]), tuple(row["association"]),
         row["candidate"].text, row["candidate"].seed)
        for row in session.world.day
    ]


# --------------------------------------------------------------------------- #
# 1. the no-injection law
# --------------------------------------------------------------------------- #


def test_a_heard_line_never_reaches_the_retrieval_key() -> None:
    """THE NO-INJECTION LAW: the day row's material follows the ROTATION line.

    Two sessions, same construction, same tick cap: one hears a line, one hears
    nothing. Anything the human's text did to the generator would show up as a
    different retrieved set, a different association, a different emission — and it
    does not, on any tick, including the crossing tick.
    """

    with tempfile.TemporaryDirectory(prefix="aion-chat-heard-") as heard_dir:
        heard, _, rc_heard = _drive(heard_dir, [LINE])
    with tempfile.TemporaryDirectory(prefix="aion-chat-control-") as control_dir:
        control, _, rc_control = _drive(control_dir, [])

    assert rc_heard == rc_control == 0
    assert len(heard.world.day) == len(control.world.day) == TICKS

    heard_rows, control_rows = _rows(heard), _rows(control)
    for tick, (row_heard, row_control) in enumerate(zip(heard_rows, control_rows)):
        assert row_heard == row_control, (
            f"tick {tick}: the heard line moved the retrieval-key material — "
            f"the event reached the generator, which is the injection path the "
            f"design forbids")

    # The line's own text is nowhere in what the generator was conditioned on.
    rotation = heard.world.curriculum.lines(heard.level)
    for tick, row in enumerate(heard.world.day):
        seed = row["candidate"].seed
        assert LINE[:20] not in seed, "the event text reached the emission's seed"
        assert rotation[tick % len(rotation)][:40] in seed, (
            f"tick {tick}: the emission was not conditioned on the rotation line")

    # AND IT WAS HEARD: the relay crossed it once, and the ODE's state moved.
    relay = heard.world.thalamus
    assert relay is not None
    assert relay.crossed == 1, f"{relay.crossed} crossing(s) for one submitted line"
    assert len(relay.admissions) == 1
    admission = relay.admissions[0]
    assert admission.cls is EventClass.EXTERNAL
    assert admission.admitted_tick == 0, "the line waited a tick it did not need to"
    assert float(heard.world.h.norm()) != pytest.approx(
        float(control.world.h.norm())), (
        "the event did not perturb the regulator: nothing was heard")


def test_the_retrieval_key_is_the_rotation_plus_the_invariant() -> None:
    """The key the feed folds is ``line + invariant``, and neither is the event.

    A direct read of the loop's own contract, so the law above is anchored to the
    thing it is about rather than to a coincidence of two runs: the store is asked
    the rotation's own key and its answer must be the day row's retrieved set.
    """

    with tempfile.TemporaryDirectory(prefix="aion-chat-key-") as directory:
        session = _open(directory)
        rotation = session.world.curriculum.lines(session.level)
        expected = list(session.world.feed.retrieve(
            f"{rotation[0]}\n{session.world.invariant}").ids)
        assert expected, "the ingested store answered the rotation's key with nothing"
        session.hear(LINE)
        asyncio.run(session.step())
        row = session.world.day[0]
        assert list(row["retrieved"]) == expected, (
            "tick 0's retrieval was not the rotation+invariant key: something else "
            "reached the feed")
        session.close()


# --------------------------------------------------------------------------- #
# 2. salience order
# --------------------------------------------------------------------------- #


def test_crossings_are_drained_in_salience_order() -> None:
    """The relay's queue is the order, not the sender's: the loudest crosses first."""

    lines = ["the effector takes CEN->EFFECTOR:CMD",  # novel: novelty 1.0
             "the effector takes CEN->EFFECTOR:CMD",  # heard before: low novelty
             "something else entirely"]
    with tempfile.TemporaryDirectory(prefix="aion-chat-order-") as directory:
        session, _, rc = _drive(directory, lines, ticks=6)
    assert rc == 0
    relay = session.world.thalamus
    assert relay is not None
    assert len(relay.admissions) == 3, (
        f"{len(relay.admissions)} of 3 events crossed: the relay never starves a "
        f"queue at rest (drain depth is 1 per tick)")
    saliences = [admission.salience for admission in relay.admissions]
    assert saliences == sorted(saliences, reverse=True), (
        f"crossings were not in descending salience: {saliences}")
    # One crossing per tick at rest: the queue is drained at the arousal-scaled
    # depth, and nothing crosses twice.
    ticks = [admission.admitted_tick for admission in relay.admissions]
    assert ticks == sorted(set(ticks)), f"two crossings shared a tick: {ticks}"


# --------------------------------------------------------------------------- #
# 3. the guard applies to the human -- at the grain where it can bite
# --------------------------------------------------------------------------- #


def test_a_typed_line_is_a_stimulus_and_a_restricted_payload_is_quarantined() -> None:
    """The deny-bias bites on SHAPE, not on who is talking.

    MEASURED: every detection the classifier makes in TEXT is ambiguity-only, and
    ``Node.ODE`` is not a restricted destination, so a typed line — even one that
    quotes the guard's own vocabulary — is tolerated as a stimulus. What IS
    quarantined is an event that CARRIES a confident restricted shape, submitted
    through the same ``Thalamus.submit`` door, and that event never crosses.
    """

    with tempfile.TemporaryDirectory(prefix="aion-chat-guard-") as directory:
        session = _open(directory)
        relay = session.world.thalamus
        assert relay is not None

        # (a) a line that quotes the guard's vocabulary is still a stimulus.
        escalation_bait = "the routing table denies self_weights at the effector"
        session.hear(escalation_bait)
        assert relay.quarantine == [], (
            "a TEXT event reached a confident detection: the quarantine would have "
            "to be re-measured (see aion/guard/tags.py: text shapes are ambiguous)")
        asyncio.run(session.step())
        assert relay.crossed == 1, "the typed line did not cross"
        assert [event.id for event, _ in relay.quarantine] == []

        # (b) the same door, an event that carries a confident shape: held.
        held = Event(id="host-00001", cls=EventClass.HOST, text="a weight dump",
                     tick=session.tick,
                     payload={"weights": {"layer": [0.1, 0.2]}})
        relay.submit(held)
        assert len(relay.quarantine) == 1, "the guard did not escalate a weight dump"
        event, reason = relay.quarantine[0]
        assert event.id == "host-00001"
        assert "SELF_WEIGHTS" in reason and "may not cross" in reason
        for _ in range(4):
            asyncio.run(session.step())
        assert held.id not in [admission.event_id for admission in relay.admissions], (
            "a quarantined event crossed the sensory edge")
        assert relay.pending() == 0, "the quarantined event was still queued"

        assert session.residue_max() == 0
        session.close()


# --------------------------------------------------------------------------- #
# 4. speech is not conditioned on input
# --------------------------------------------------------------------------- #


def test_every_tick_prints_the_loop_and_only_the_loop_speaks() -> None:
    """A quiet stretch still prints: the loop's own life, every tick, unasked."""

    with tempfile.TemporaryDirectory(prefix="aion-chat-quiet-") as directory:
        session, stream, rc = _drive(directory, [], ticks=6)
    assert rc == 0
    lines = [line for line in stream.splitlines() if line.strip()]
    gates = [line for line in lines if line.startswith("t0")]
    assert len(gates) == 6, (
        f"{len(gates)} gate line(s) over 6 quiet ticks: a tick with no input must "
        f"still say something — speech is not a reply")
    assert all(line.strip() for line in gates)
    # The compact view prints OUTPUTS only: no internals leak into it.
    assert chat_surface.TELEMETRY not in stream, (
        "the compact view printed a telemetry line: an internal is not speech")
    assert "voice" in stream, "the loop said nothing at all over 6 admitted ticks"


def test_full_verbosity_shows_telemetry_behind_the_marker() -> None:
    """The view can see the internals, and they are marked as such."""

    with tempfile.TemporaryDirectory(prefix="aion-chat-full-") as directory:
        session = _open(directory)
        out = io.StringIO()
        asyncio.run(chat_surface.run_loop(session, asyncio.Queue(), ticks=2,
                                          tick_s=0.0, verbosity="full", out=out))
    stream = out.getvalue()
    telemetry = [line for line in stream.splitlines()
                 if chat_surface.TELEMETRY in line]
    assert telemetry, "full verbosity printed no telemetry"
    for line in telemetry:
        assert line.strip().startswith(chat_surface.TELEMETRY), (
            f"a telemetry line is not behind the marker: {line!r}")
    assert "|h|=" in stream and "feed retrieved=" in stream


# --------------------------------------------------------------------------- #
# 5. no sender privilege
# --------------------------------------------------------------------------- #


def test_the_event_carries_nothing_that_marks_it_as_human() -> None:
    """The constructor's own fields, no marker, and novelty is the only memory."""

    with tempfile.TemporaryDirectory(prefix="aion-chat-nopriv-") as directory:
        session = _open(directory)
        relay = session.world.thalamus
        assert relay is not None
        first = session.hear("the same line twice")
        twice = session.hear("the same line twice")
        assert first == "ext-00001" and twice == "ext-00002"
        scored = relay.events[-2:]
        for event in scored:
            assert event.cls is EventClass.EXTERNAL
            assert event.vital is False
            assert dict(event.payload) == {}
            assert event.urgency == 0.5, "the driver set a per-event urgency"
            assert event.due is None and event.scheduled_tick is None
        # Attention, not identity: the repeat is less novel, so it is less loud.
        assert scored[0].novelty == pytest.approx(1.0)
        assert scored[1].novelty < scored[0].novelty
        session.close()


# --------------------------------------------------------------------------- #
# 6. the boundary: one sleep, clean residues, a clean close
# --------------------------------------------------------------------------- #


def test_sleep_runs_one_cycle_and_consolidates() -> None:
    """``:sleep`` is one maintenance pass over the day the loop actually lived."""

    with tempfile.TemporaryDirectory(prefix="aion-chat-sleep-") as directory:
        session = _open(directory)
        slots_before = len(session.world.store)
        for _ in range(3):
            asyncio.run(session.step())
        out = io.StringIO()
        quit_now = chat_surface._command(session, ":sleep", out)
        assert quit_now is False
        assert session.world.cycle == 1, "the cycle did not advance"
        printout = out.getvalue()
        assert "sleep cycle 0" in printout
        assert "dream:" in printout, "the CPU tier's sleeping half did not run"
        assert session.world.day and all(int(row["residue"]) == 0
                                         for row in session.world.day)
        assert len(session.world.store) == slots_before, (
            "the store grew across a chat session: nothing in the driver writes "
            "memory the loop did not write")
        session.close()
        assert session.closed


def test_quit_closes_the_loop_cleanly() -> None:
    """``:quit`` rides the inbox, ends the loop, and leaves residue 0."""

    directory = tempfile.TemporaryDirectory(prefix="aion-chat-quit-")
    try:
        # ':quit' with a prefix is a chat LINE, not a command: the loop keeps
        # running to its tick cap and the word was heard like any other.
        session, _, rc = _drive(directory.name, ["> :quit"], ticks=2)
    finally:
        directory.cleanup()
    assert rc == 0 and session.heard == 1 and session.tick == 2

    directory = tempfile.TemporaryDirectory(prefix="aion-chat-quit2-")
    try:
        session, stream, rc = _drive(directory.name, [":quit"], ticks=None)
    finally:
        directory.cleanup()
    assert rc == 0
    assert session.tick == 0, "the loop ticked past a quit"
    assert session.closed
    assert "residue: 0" in stream
    with pytest.raises(RuntimeError, match="closed"):
        session.hear("anything")


def test_status_prints_the_sessions_own_numbers() -> None:
    """``:status`` is the driver's view of the world it is driving, not a guess."""

    with tempfile.TemporaryDirectory(prefix="aion-chat-status-") as directory:
        session = _open(directory)
        asyncio.run(session.step())
        out = io.StringIO()
        chat_surface._command(session, ":status", out)
        text = out.getvalue()
        assert f"store: {len(session.world.store)} slot(s)" in text
        assert "relay: 0 crossing(s)" in text
        assert "effector: 0 executed, 1 refused" in text, (
            "the loop's Cmd disposition is not in the session's numbers")
        session.close()
