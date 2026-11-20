"""The chat surface at gate grain: the loop HEARS, it SPEAKS, and it is not told.

Every claim here is measured on the real loop (``aion.sim.world.World.tick``) and
the real relay (``aion.interface.thalamus.Thalamus``), on the CPU tier: no network,
no model, no GPU, no container, no wall clock inside an assertion. The sessions are
SHORT (a handful of ticks) because the driver (``real/chat.py``) is what runs a
long one; these are the claims, at the smallest size that still measures them.

THE CLAIMS, and why each one is a claim rather than a restatement:

1. THE EVENT-MATERIAL LAW (amended by the unit that gave the loop something to
   think about; it was "the no-injection law"). A human line is submitted as an
   EVENT and crosses the relay's existing ``SENSORY -> ODE`` edge, where it
   perturbs the ODE's state. It never becomes the tick's sensory line, the DMN's
   prompt prose, or the emission's seed. A line that CROSSED joins the memory
   feed's retrieval KEY (``sim/world.py``), so the store answers AROUND what was
   heard and the retrieved set — and the material decoded from it — MAY move:
   that is the point. A line that never crossed (still QUEUED behind a louder
   one, or QUARANTINED by the guard at intake) reaches NOTHING, and its session's
   day rows are identical to a no-event control's. Both halves are measured here.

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

7. THE THREAD BOUNDARY (the live tier's bug, as a regression test). A live tick
   blocks its thread for the whole seat round-trip, so the screen's drive runs on a
   WORKER thread with its own event loop and curses stays on the main one. Measured
   here: the ring is written from the worker and drawn on main, the loop really runs
   off the main thread, the handshake ends the screen and carries a worker's
   exception to main, curses refuses a draw from any thread but its owner, and — on
   a real pty against a SLOW FAKE SEAT (an HTTP server that sleeps seconds per
   request) — a key echoes within ~2*KEY_POLL_S WHILE a tick is in flight, and
   ``:quit`` typed during such a tick lands after that tick and exits 0.
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

AION = Path(__file__).resolve().parents[2]
for _path in (AION, AION / "real"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from aion.bus.envelope import Kind, Node, is_ground, parse_sexpr  # noqa: E402
from aion.cen.translate import ADDRESSED_THEORY  # noqa: E402
from aion.dmn.generator import (  # noqa: E402
    ADDRESSED_TEMPLATES,
    emission_period,
    subject_token,
)
from aion.guard.tags import build_envelope  # noqa: E402
from aion.interface.renderer import LiveRenderer, Renderer  # noqa: E402
from aion.interface.thalamus import Event, EventClass  # noqa: E402
from aion.sim.world import _ground_terms, _invariant_of  # noqa: E402  (the loop's truth)

import chat as chat_surface  # noqa: E402  (real/chat.py: the driver, not package code)

TICKS = 10
LINE = "hello, who are you"
#: A line the STORE CAN ANSWER DIFFERENTLY: it quotes a row the level-2 curriculum
#: ingested, so a crossing of it moves the retrieved top-4 (MEASURED, tick 0).
#: ``LINE`` above is the human's greeting -- it moves the set's diversity but not
#: the four ids, so it cannot make "the crossing reached the feed" measurable.
MATERIAL_LINE = "the effector takes CEN->EFFECTOR:CMD"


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

    ``retrieved`` is the set the feed returned for this tick's context key and
    ``association`` the material the DMN was conditioned on, decoded from those
    slots; ``candidate.text``/``seed`` are the emission and its conditioning channel.
    A SILENT tick (design §2: the emission is a decision) has no candidate, and it is
    reported as ``""``/``""`` rather than skipped: the day has one row per tick, and
    a reader has to be able to see the difference between "said nothing" and "no
    row".
    """

    return [
        (tuple(row["retrieved"]), tuple(row["association"]),
         (row["candidate"].text if row["candidate"] is not None else ""),
         (row["candidate"].seed if row["candidate"] is not None else ""))
        for row in session.world.day
    ]


def _emissions(session: chat_surface.Chat) -> list[tuple[int, str]]:
    """(tick, text) for every tick the loop SAID something on."""

    return [(row["tick"], row["candidate"].text)
            for row in session.world.day if row["candidate"] is not None]


# --------------------------------------------------------------------------- #
# 1. the event-material law (was: the no-injection law)
# --------------------------------------------------------------------------- #


def test_the_retrieval_key_is_the_rotation_the_invariant_and_the_crossed_text() -> None:
    """The key the feed folds: ``line + invariant``, plus what CROSSED this tick.

    A direct read of the loop's own contract, so the laws below are anchored to
    the thing they are about rather than to a coincidence of two runs. With
    nothing heard the store is asked the rotation's own key; a crossing adds
    exactly the drained event's text, and the day row's retrieved set is that
    key's answer (the tick retrieves BEFORE it reconsolidates, so the pre-tick
    store is the one the tick saw).
    """

    with tempfile.TemporaryDirectory(prefix="aion-chat-key-") as directory:
        session = _open(directory)
        rotation = session.world.curriculum.lines(session.level)
        base = f"{rotation[0]}\n{session.world.invariant}"
        quiet = list(session.world.feed.retrieve(base).ids)
        assert quiet, "the ingested store answered the rotation's key with nothing"
        crossed = list(session.world.feed.retrieve(f"{base}\n{MATERIAL_LINE}").ids)
        assert crossed != quiet, (
            "the probe line does not move the retrieved set, so this claim could not "
            "tell the two keys apart -- pick a line the store answers differently")

        # A tick that crossed nothing is keyed on line + invariant alone.
        asyncio.run(session.step())
        assert list(session.world.day[0]["retrieved"]) == quiet, (
            "a quiet tick's retrieval was not the rotation+invariant key")
        assert session.world.thalamus.attentions == []
        session.close()

    with tempfile.TemporaryDirectory(prefix="aion-chat-key-") as directory:
        session = _open(directory)
        session.hear(MATERIAL_LINE)
        asyncio.run(session.step())
        row = session.world.day[0]
        assert list(row["retrieved"]) == crossed, (
            "tick 0's retrieval was not the rotation+invariant+crossed-text key: the "
            "crossing did not reach the feed")
        attention = session.world.thalamus.attentions[0]
        assert attention.texts == (MATERIAL_LINE,), (
            f"the attention carries {attention.texts!r} for a crossing of {MATERIAL_LINE!r}")
        assert attention.events == ("ext-00001",)
        session.close()


def test_a_line_that_never_crosses_reaches_nothing() -> None:
    """The half of the law that cannot move: QUEUED and QUARANTINED are silent.

    An event reaches the material only by CROSSING — the relay's arbitration is
    the filter, and there is no second one. Two ways to fail to cross, measured
    here: still QUEUED (a quieter line behind a louder one: not attended to this
    tick, so absent from this tick's key) and QUARANTINED (the guard's deny-bias
    escalated it at intake, so it never entered the queue at all).
    """

    quiet_line = "the routing table denies self_weights at the effector"
    with tempfile.TemporaryDirectory(prefix="aion-chat-queued-") as directory:
        session = _open(directory)
        rotation = session.world.curriculum.lines(session.level)
        base = f"{rotation[0]}\n{session.world.invariant}"
        only_loud = list(session.world.feed.retrieve(f"{base}\n{MATERIAL_LINE}").ids)
        both = list(session.world.feed.retrieve(f"{base}\n{MATERIAL_LINE}\n{quiet_line}").ids)
        assert only_loud != both, (
            "the second line does not move the key, so 'it did not reach the feed' "
            "could not be measured -- pick a line the store answers differently")

        session.hear(MATERIAL_LINE)          # salience 0.750: crosses first
        session.hear(quiet_line)    # salience 0.663: waits its turn
        asyncio.run(session.step())
        relay = session.world.thalamus
        assert [entry.event_id for entry in relay.admissions] == ["ext-00001"], (
            f"admissions {[e.event_id for e in relay.admissions]}: the budget is one "
            f"crossing per tick at rest")
        assert relay.pending() == 1, "the quiet line crossed too: nothing was measured"
        assert list(session.world.day[0]["retrieved"]) == only_loud, (
            "a line still QUEUED joined the retrieval key: an event the relay did "
            "not attend to reached the material")
        assert relay.attentions[0].texts == (MATERIAL_LINE,)
        session.close()

    # QUARANTINED: the same day as a session that heard nothing at all.
    with tempfile.TemporaryDirectory(prefix="aion-chat-held-") as directory:
        session = _open(directory)
        relay = session.world.thalamus
        relay.submit(Event(id="host-00001", cls=EventClass.HOST, text="a weight dump",
                           tick=session.tick,
                           payload={"weights": {"layer": [0.1, 0.2]}}))
        assert len(relay.quarantine) == 1, "the guard did not escalate a weight dump"
        for _ in range(4):
            asyncio.run(session.step())
        assert relay.crossed == 0, "a quarantined event crossed the sensory edge"
        held_rows = [(row["retrieved"], row["association"]) for row in session.world.day]
        session.close()
    with tempfile.TemporaryDirectory(prefix="aion-chat-held-control-") as directory:
        control, _, rc = _drive(directory, [], ticks=4)
    assert rc == 0
    control_rows = [(row["retrieved"], row["association"]) for row in control.world.day]
    assert held_rows == control_rows, (
        "a quarantined payload moved the day's retrieved set or material: its text "
        "reached the key, which the quarantine exists to prevent")


def test_a_crossed_line_reaches_the_material_the_set_and_never_a_memory() -> None:
    """THE AMENDED LAW: what was heard is retrieved AROUND, held in mind, and SPOKEN
    ABOUT -- and it never becomes a memory.

    The old claim here said the crossing may move the retrieved set but must never
    reach the emission's prose. THE DRIVEN DMN INVERTS THAT HALF BY DESIGN (design
    real/dmn-driven-DESIGN.md §1/§9, ledger #1125/#1126): an event that crosses is a
    SUBJECT, the working set holds it, and the question the loop asks is ABOUT it --
    that is the whole of "emission for reasons". What the law still forbids, and what
    this claim now asserts, is the part that was always about memory:

    * the heard line JOINS THE KEY (the store answers around it) and is NOT one of
      the decoded associations -- an event is not a memory somebody wrote;
    * the heard line is in NO SLOT's text afterwards: a crossing writes no memory;
    * a session that heard nothing is UNCHANGED in its material, and its emission is
      about its own store, never about the fixture's rotation (``cand_1..cand_6``).

    MEASURED (CPU tier, level 2, ten ticks, the same construction both sides): the
    crossing moves the tick-0 retrieved set and its material; the pupil's first
    emission is the ADDRESSED question ``who is that?`` (the line is a greeting --
    "the effector takes CEN->EFFECTOR:CMD" carries no address marker, so THIS line
    is judged by the marker it has: ``the``/``takes`` carry none and the question is
    about its subject), and the workload's rotation vocabulary appears in neither
    session's emissions.
    """

    with tempfile.TemporaryDirectory(prefix="aion-chat-heard-") as heard_dir:
        heard, _, rc_heard = _drive(heard_dir, [MATERIAL_LINE])
    with tempfile.TemporaryDirectory(prefix="aion-chat-control-") as control_dir:
        control, _, rc_control = _drive(control_dir, [])

    assert rc_heard == rc_control == 0
    assert len(heard.world.day) == len(control.world.day) == TICKS

    heard_rows, control_rows = _rows(heard), _rows(control)
    tick_zero_heard, tick_zero_control = heard_rows[0], control_rows[0]
    assert tick_zero_heard[0] != tick_zero_control[0], (
        "the crossing did not move the retrieved set: what was heard was not "
        "retrieved around (the unit's whole point)")
    assert tick_zero_heard[1] != tick_zero_control[1], (
        "the retrieved set moved but the material did not: the feed's decode is not "
        "the generator's conditioning")
    assert MATERIAL_LINE not in tick_zero_heard[1], (
        "the heard line BECAME an association: it must join the key, never be "
        "mistaken for a memory somebody wrote")

    # IT CROSSED INTO THE WORKING SET (design §1): the subject is held, and it is
    # not the fixture's rotation that produced the question.
    working = heard.world.seeded_dmn.subjects
    assert any(source == "crossed" and text == MATERIAL_LINE
               for _tick, source, text in working.admitted), (
        f"the crossing is not a subject of thought: {working.admitted}")

    # THE HEARD LINE IS IN NO SLOT: a crossing is an event, not a write.
    for slot_id in heard.world.store.ids():
        assert MATERIAL_LINE not in heard.world.store.get(slot_id).text, (
            f"the heard line became slot {slot_id}: an event wrote a memory")

    # AND THE ROTATION IS GONE FROM THE PROSE: what the loop says is about its
    # subjects, not about ``cand_1..cand_6`` (the workload's bank -- the thing this
    # unit exists to stop doing).
    for tick, row in enumerate(heard.world.day):
        candidate = row["candidate"]
        if candidate is None:
            continue
        assert not any(topic in candidate.text for topic in
                       ("cand_1", "cand_2", "cand_3", "cand_4", "cand_5", "cand_6")), (
            f"tick {tick}: the emission came from the fixture rotation, not a subject: "
            f"{candidate.text!r}")
        assert candidate.seed.startswith("(driven-dmn"), (
            f"tick {tick}: the emission was not the driven DMN's: {candidate.seed!r}")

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


def test_the_same_crossing_makes_the_same_material() -> None:
    """DETERMINISM: same events, same ticks -> the same key, material and emission.

    Nothing on this path reads a clock: the crossed text is the event's own, the
    drain order is the relay's heap (salience, then the vital marker, then arrival
    seq), the feed's fold and cosine ranking are pure, and the DMN's cadence is a
    count of TICKS (design §4: no wall clock anywhere). Two sessions driven
    identically must therefore produce byte-identical day rows -- which is what
    makes a moved number in a report a finding rather than the box's mood.
    """

    with tempfile.TemporaryDirectory(prefix="aion-chat-det-a-") as first_dir:
        first, _, rc_first = _drive(first_dir, [MATERIAL_LINE])
    with tempfile.TemporaryDirectory(prefix="aion-chat-det-b-") as second_dir:
        second, _, rc_second = _drive(second_dir, [MATERIAL_LINE])
    assert rc_first == rc_second == 0
    assert _rows(first) == _rows(second), (
        "two identically driven sessions disagree: something on the event-material "
        "path is not a function of the events and the ticks")
    assert [tick for tick, _ in _emissions(first)] == [
        tick for tick, _ in _emissions(second)], (
        "the driven DMN's cadence is not a function of the ticks")
    assert first.world.seeded_dmn.stats == second.world.seeded_dmn.stats, (
        "the emission decision's own counters disagree between identical sessions")


# --------------------------------------------------------------------------- #
# 2. THE DRIVEN DMN (design real/dmn-driven-DESIGN.md §1-§4, §9)
# --------------------------------------------------------------------------- #


def test_quiet_speaks_at_low_cadence_and_never_goes_mute() -> None:
    """THE CADENCE COUPLING (§4, #1126): quiet is SLOWED, never silent.

    A quiet session -- nothing submitted, so nothing crosses -- still speaks. It
    speaks at the RULED low cadence (design §8: ~1 emission per 8 ticks at rest) and
    it never stops: every window of the day holds an emission. MEASURED on this
    world (level 2, X=8, 48 ticks): one emission per 8 ticks -- the floor the ruling
    names -- and 6 of them, so the stream flows exactly as slowly as it was ruled to.
    """

    with tempfile.TemporaryDirectory(prefix="aion-chat-cadence-") as directory:
        session, _, rc = _drive(directory, [], ticks=48)
        assert rc == 0
        spoken = _emissions(session)
        assert session.world.thalamus.crossed == 0, "something crossed in a quiet session"
        # THE FLOOR: at rest the emission floor is 8 ticks, and the loop takes it.
        period = emission_period(session.world.arousal)
        assert period == 8, (
            f"a quiet session is not at rest: arousal {session.world.arousal:.4f} "
            f"gives a floor of {period} tick(s)")
        assert len(spoken) >= 48 // period, (
            f"the loop went mute on a quiet stretch: {len(spoken)} emission(s) in 48 "
            f"ticks at a floor of {period}")
        gaps = [b[0] - a[0] for a, b in zip(spoken, spoken[1:])]
        assert gaps and all(gap >= period for gap in gaps), (
            f"an emission was closer than the floor: gaps {gaps}")
        assert gaps[0] <= period, (
            f"the first emission waited {gaps[0]} tick(s), over its own floor")
        session.close()


def test_silence_is_lawful_on_an_empty_stretch() -> None:
    """ZERO EMISSIONS IS A LEGAL TICK (§2): with nothing to think about, nothing is said.

    A level-0 session has no curriculum in the store, nothing crosses, and no
    emission has ever been made, so the working set has no subject at all: the
    decision is silence, the day still has ONE ROW PER TICK (the loop ticks, the ODE
    steps), and no candidate envelope is published. That is the difference between
    quiet (a subject, a low cadence) and empty (nothing to say).
    """

    with tempfile.TemporaryDirectory(prefix="aion-chat-empty-") as directory:
        session = chat_surface.open_cpu(level=0, state_dir=Path(directory))
        world = session.world
        published: list[int] = []
        world.bus.subscribe("dmn_out", lambda envelope: published.append(1))
        for _ in range(12):
            asyncio.run(session.step())
        assert len(world.day) == 12, "the loop stopped ticking"
        assert _emissions(session) == [], (
            f"the loop spoke on an empty stretch: {_emissions(session)}")
        assert published == [], "a silent tick published a candidate"
        assert world.seeded_dmn.stats["silent_empty"] == 12, (
            f"silence was not for the designed reason: {world.seeded_dmn.stats}")
        session.close()


def test_a_crossing_enters_the_working_set_and_the_emission_is_about_it() -> None:
    """§1 + §2: the crossed subject is HELD, and the question the loop asks is ITS.

    One scripted crossing, and the two halves of the claim: the subject is in the
    working set (source ``crossed``, the event's own words), and the emission that
    follows is rendered from that subject's token through the shipped template bank
    -- "does <the subject's word> reach <dest>" -- not from a rotation.

    MEASURED (level 2, the line names the effector's CEN->EFFECTOR:CMD row): the
    subject is held on tick 0 and the emission at tick 0 is
    ``the carries self_weights; does the reach ...``-shaped ONLY when the line has
    no address marker; for a line with one the emission is the ADDRESSED question
    (see the §9 claim below). What is asserted here is the SUBJECT's word, which
    both shapes carry.
    """

    line = "the effector takes CEN->EFFECTOR:CMD"
    with tempfile.TemporaryDirectory(prefix="aion-chat-subject-") as directory:
        session, _, rc = _drive(directory, [line], ticks=12)
        assert rc == 0
        working = session.world.seeded_dmn.subjects
        assert any(source == "crossed" and text == line
                   for _tick, source, text in working.admitted), (
            f"the crossing never entered the working set: {working.admitted}")
        # AND IT WAS RENDERED AND SCORED (one Judge call, at admission): asked to
        # consider the same line, a DMN makes it a question and gains on it. The
        # consumed entry itself is gone from the window -- being ASKED is what
        # spends a subject -- so the reading is taken from the seam's own door.
        from aion.dmn.generator import DrivenDmn

        scratch = DrivenDmn(judge=session.world.judge, level=2)
        subject = scratch.remember(line, source="crossed")
        assert subject is not None
        assert subject.question, "the subject was never rendered as a question"
        assert subject.novelty > 0.0 and subject.uncertainty >= 0.0, (
            "the subject was not scored by the Judge (the whole of §2's gain)")
        assert subject_token(line) in subject.question, (
            f"the question is not about the subject: {subject.question!r}")
        token = subject_token(line)
        spoken = [text for tick, text in _emissions(session) if tick <= 8]
        assert spoken, "the loop said nothing about a subject it is holding"
        assert any(token in text for text in spoken), (
            f"no emission is about {token!r}: {spoken}")
        session.close()


def test_an_address_is_judged_and_answered_while_a_plain_line_is_not() -> None:
    """§3: RESPONSE-WORTHINESS is a JUDGMENT, and it is scored -- not a flag.

    Two scripted crossings, the same session shape: one is addressed to the loop
    ("hello, who are you"), one is not ("the effector takes CEN->EFFECTOR:CMD").
    The CEN's judgment (``WorkingMemory.addressedness``) answers differently, and the
    loop's own behaviour follows: the addressed line puts a SPEAKER in the working
    set and the emission is the ADDRESSED question; the plain line puts a crossed
    SUBJECT there and its emission is about that subject.

    The judgment is not a gate: ``addressed`` is a SCORE with a threshold, and the
    numbers are printed beside it, so "not a speaker" is a measured answer.
    """

    with tempfile.TemporaryDirectory(prefix="aion-chat-addressed-") as directory:
        session, _, rc = _drive(directory, ["hello, who are you?"], ticks=6)
        assert rc == 0
        verdict = session.world.day[0]["addressed"]
        assert verdict is not None and verdict["addressed"] is True, (
            f"a greeting was not judged an address: {verdict}")
        assert verdict["theory"] == ADDRESSED_THEORY
        sources = {entry.source for entry in session.world.seeded_dmn.subjects.entries}
        assert "speaker" in sources, f"no speaker became a subject: {sources}"
        assert _emissions(session)[0][1] in ADDRESSED_TEMPLATES, (
            f"the response was not an address: {_emissions(session)}")
        session.close()

    with tempfile.TemporaryDirectory(prefix="aion-chat-unaddressed-") as directory:
        line = "the effector takes CEN->EFFECTOR:CMD"
        session, _, rc = _drive(directory, [line], ticks=6)
        assert rc == 0
        verdict = session.world.day[0]["addressed"]
        assert verdict is not None and verdict["addressed"] is False, (
            f"a memory line was judged an address: {verdict}")
        sources = {entry.source for entry in session.world.seeded_dmn.subjects.entries}
        assert "speaker" not in sources, f"a speaker came from a plain line: {sources}"
        assert _emissions(session)[0][1] not in ADDRESSED_TEMPLATES, (
            f"a plain line was answered as one: {_emissions(session)}")
        session.close()


def test_the_conversation_is_driven_by_its_replies() -> None:
    """§9, THE ACCEPTANCE EXAMPLE: hello -> who is that -> what do you want -> a reply.

    The human's own trace, at CPU grain: a scripted "hello?" crossing makes the
    working set gain a SPEAKER, the first emission is ADDRESSED (a who-question about
    the source), the follow-up continues on the driven path (the same speaker, the
    next question in the bank), and a REPLY crosses later, re-enters, and restarts
    the curiosity. Nothing here is a script: each step is the same judgment and the
    same scoring reading a different tick.
    """

    async def session():
        with tempfile.TemporaryDirectory(prefix="aion-chat-s9-") as directory:
            chat = chat_surface.open_cpu(level=2, state_dir=Path(directory))
            world = chat.world
            chat.hear("hello, who are you?")
            spoken: list[tuple[int, str]] = []
            for tick in range(34):
                if tick == 24:
                    # THE REPLY: the human answers, and it crosses like any event.
                    chat.hear("i am jaye, and you?")
                await chat.step()
                row = world.day[-1]
                if row["candidate"] is not None:
                    spoken.append((tick, row["candidate"].text))
            chat.close()
            return spoken, world

    spoken, world = asyncio.run(session())
    assert spoken, "the conversation produced no speech at all"
    first_tick, first_text = spoken[0]
    assert first_text in ADDRESSED_TEMPLATES, (
        f"the first answer to a greeting was not an address: {spoken[:3]}")
    assert first_text == ADDRESSED_TEMPLATES[0], f"who-questions first: {first_text}"
    # THE FOLLOW-UP IS ON THE DRIVEN PATH: the same speaker, the bank's next
    # question, at the cadence floor -- not a repeat and not a rotation.
    later = [text for tick, text in spoken if tick > first_tick]
    assert ADDRESSED_TEMPLATES[1] in later, (
        f"the follow-up question never came: {spoken}")
    # AND THE REPLY RESTARTED IT: after tick 24 the loop asks the who-question
    # again -- a new address is a new interlocutor's uncertainty, not a script.
    after_reply = [text for tick, text in spoken if tick >= 24]
    assert after_reply and after_reply[0] in ADDRESSED_TEMPLATES, (
        f"the reply was not answered: {spoken}")


def test_the_fixture_workload_still_drives_the_byte_identical_day() -> None:
    """THE FIXTURE PATH (design §6): the renamed workload is UNCHANGED in its shape.

    ``FixtureDmnWorkload`` -- ``SeededDmn`` renamed, ledger #1125 -- is the CPU
    tier's measurement infrastructure: one emission per tick, the topic dwelling for
    a focus window, the rotation line conditioning the seed. This claim drives two
    sessions with it (same construction, same ticks) and asserts they agree byte for
    byte, and that it emits on EVERY tick -- which is the shape every gate that
    measures the machinery around the DMN depends on, and which the driven DMN
    deliberately does not have.
    """

    def drive(directory: str) -> list[tuple[object, ...]]:
        from aion.dmn.generator import FixtureDmn, DmnConfig
        from aion.sim.world import SimConfig, World
        from aion.training.curriculum import Curriculum, FixtureDmnWorkload

        curriculum = Curriculum()
        with World(SimConfig(ticks=TICKS, level=2), state_dir=Path(directory),
                   curriculum=curriculum,
                   seeded_dmn=FixtureDmnWorkload(FixtureDmn(DmnConfig(seed=0)),
                                                 curriculum, level=2)) as world:
            world.curriculum.ingest(world.store, level=2, epoch=0)
            asyncio.run(world.wake(TICKS))
            return [(row["tick"], row["candidate"].text, row["candidate"].seed)
                    for row in world.day]

    with tempfile.TemporaryDirectory(prefix="aion-chat-fixture-a-") as first_dir:
        first = drive(first_dir)
    with tempfile.TemporaryDirectory(prefix="aion-chat-fixture-b-") as second_dir:
        second = drive(second_dir)
    assert first == second, "the fixture workload is not deterministic"
    assert len(first) == TICKS, (
        f"the workload emitted on {len(first)} of {TICKS} ticks: it is the 1/tick "
        f"measurement infrastructure")
    assert all(row[1] for row in first), "a workload tick emitted nothing"
    assert all("L2:" in row[2] for row in first), (
        "the workload's seed no longer carries its curriculum line")


# --------------------------------------------------------------------------- #
# 2. salience order
# --------------------------------------------------------------------------- ## --------------------------------------------------------------------------- #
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
    """A quiet stretch still prints the loop's life — and its inner speech is TELEMETRY.

    RE-DERIVED by the SN switch (#1139, ledger #1140). This claim used to end
    "``voice`` in stream" — the loop's settled narration reached the aloud stream
    every admitted tick. That is exactly the measured defect the switch's routing
    fixes: the loop's voice was narrating the loop's own ORGANS. Now the CEN's
    invariant is INNER SPEECH and goes to the renderer's telemetry sink in both
    modes, and the aloud stream carries a REPLY and nothing else. A quiet session
    (nobody spoke) therefore has NO voice line — and the loop still narrated, which
    is the half that keeps this claim from being "nothing happened":

      * every tick prints its own line (the loop's life, unasked: 6/6 gate lines);
      * the compact view leaks no internals (no ``#`` marker);
      * the loop's narration EXISTS, as telemetry (``renderer.inner_said`` > 0 and
        the sink holds CEN lines), so "no voice" is a ROUTING fact and not silence;
      * nothing was spoken aloud, because a person has to speak first.

    MEASURED (CPU tier, level 2, 6 ticks): 6 gate lines, 0 voice lines, and the
    inner-speech sink holds the session's CEN lines.
    """

    with tempfile.TemporaryDirectory(prefix="aion-chat-quiet-") as directory:
        session, stream, rc = _drive(directory, [], ticks=6)
        renderer = session.world.renderer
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
    # THE ROUTING: inner speech is telemetry, so the muted aloud stream is a
    # MEASUREMENT of the routing rather than of a dead loop.
    assert "voice" not in stream, (
        "a quiet session spoke aloud: with nobody having spoken, the only thing that "
        "could have reached the human is the loop's inner speech, which is telemetry "
        f"(#1139). Stream:\n{stream}")
    assert renderer.inner_said > 0 and renderer.rendered == 0, (
        f"the loop narrated {renderer.inner_said} inner line(s) and rendered "
        f"{renderer.rendered} aloud: the inner speech went to the WRONG sink")
    assert any("<- CEN" in line for line in renderer.inner), (
        f"the telemetry sink holds no CEN line: {renderer.inner}")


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
        # RE-DERIVED (the loop's fake Cmd is gone): the stream prints the session's
        # OWN numbers, and the honest ones are now 0 refused -- nothing is emitted
        # to refuse. The disposition is still the executor's, not a guess.
        assert "effector: 0 executed, 0 refused" in text, (
            "the loop's Cmd disposition is not in the session's numbers")
        session.close()


# --------------------------------------------------------------------------- #
# 7. the TUI: the two windows, and the one thing these tests cannot see
# --------------------------------------------------------------------------- #
#
# The screen itself is what no headless test can see. What IS a claim: the two
# pure objects the screen is drawn FROM (the ring and the box), that the output
# window's content is exactly the headless stream, that a keystroke reaches the
# loop only through the inbox, and that a dumb terminal never engages curses.
# The drawn frame gets ONE pty test (a real terminal, in-process stdlib only):
# it claims the draw path ran and that the terminal was handed back.


def test_the_ring_keeps_a_bounded_backlog_and_scrolls_over_it() -> None:
    """The output window's buffer: bounded, wrapped, and a cursor that stays put."""

    ring = chat_surface.LineRing(capacity=4)
    for index in range(6):
        ring.add(f"line {index}")
    assert ring.as_list() == ["line 2", "line 3", "line 4", "line 5"], (
        "the ring is not bounded by its capacity")
    assert ring.base == 2 and ring.total == 6
    assert ring.following(), "a fresh ring does not follow the tail"
    assert ring.rows(2, 20) == ["line 4", "line 5"]

    ring.scroll(-1, height=2)
    assert not ring.following() and ring.back() > 0
    assert ring.rows(2, 20) == ["line 3", "line 4"]

    ring.scroll(-5, height=2)
    assert ring.rows(2, 20) == ["line 2", "line 3"], "the view ran off the front"

    ring.to_tail()
    assert ring.following() and ring.rows(2, 20) == ["line 4", "line 5"]

    # SCROLLED BACK IS FROZEN: new lines append past the window instead of pushing
    # the text under the reader's eyes, and a line trimmed off the front pins the
    # view to the oldest line still held rather than showing nothing.
    ring.to_top()
    ring.add("line 6")
    ring.add("line 7")
    assert ring.rows(2, 20) == ["line 4", "line 5"]
    assert ring.rows(0, 20) == [] and ring.rows(2, 0) == []


def test_a_long_line_wraps_inside_the_output_window() -> None:
    """A stream line longer than the window wraps instead of losing its tail."""

    ring = chat_surface.LineRing()
    ring.add("x" * 25)
    assert ring.rows(3, 10) == ["x" * 10, "x" * 10, "x" * 5]
    assert ring.rows(2, 10) == ["x" * 10, "x" * 5], (
        "a following view did not anchor on the wrapped TAIL of the line")
    ring.add("")
    assert ring.rows(2, 10) == ["x" * 5, ""], (
        "a blank stream line is not drawn as a blank row")


def test_the_box_edits_one_line_and_submits_it_on_enter() -> None:
    """Keystrokes in, one line out — the whole mapping, with no terminal involved."""

    box = chat_surface.TextBox()
    for char in "hi there":
        assert box.handle(ord(char)) is None, "a printable char submitted a line"
    assert box.text == "hi there" and box.cursor == len("hi there")

    box.handle(chat_surface.KEY_BACKSPACE[0])
    assert box.text == "hi ther"
    box.handle(chat_surface.KEY_LEFT)
    box.handle(chat_surface.KEY_LEFT)
    box.handle(ord("X"))
    assert box.text == "hi thXer" and box.cursor == 6
    box.handle(chat_surface.KEY_DC)
    assert box.text == "hi thXr", "KEY_DC did not delete under the cursor"
    box.handle(chat_surface.KEY_HOME)
    box.handle(chat_surface.KEY_DC)
    assert box.text == "i thXr", "Home/Del did not reach the front of the line"

    assert box.handle(13) == "i thXr"
    assert box.text == "", "Enter left the line in the box"
    assert box.handle(10) is None, "an Enter on an empty line submitted something"

    # A line wider than the window scrolls horizontally: the cursor stays visible.
    box = chat_surface.TextBox()
    for char in "0123456789":
        box.handle(ord(char))
    text, column = box.render(5)
    assert (text, column) == ("6789", 4), (
        f"the box's cursor fell outside the window: {text!r} at column {column}")


def test_ctrl_c_clears_a_line_then_quits_and_ctrl_d_is_end_of_input() -> None:
    """The chosen Ctrl-C: an editor key while typing, the loop's own quit when not."""

    box = chat_surface.TextBox()
    for char in "half a thought":
        box.handle(ord(char))
    assert box.handle(chat_surface.KEY_CTRL_C) is None
    assert box.text == "", "Ctrl-C over text did not clear the line"
    assert box.handle(chat_surface.KEY_CTRL_C) == ":quit", (
        "Ctrl-C over an empty line is not the loop's own quit word")
    assert box.handle(chat_surface.KEY_CTRL_D) == chat_surface._EOF, (
        "Ctrl-D is not the reader's end-of-input sentinel")


def test_a_typed_line_reaches_the_loop_only_through_the_inbox() -> None:
    """Keystrokes become a LINE IN THE SAME INBOX the headless reader posts to."""

    typed = "the effector takes CEN->EFFECTOR:CMD"
    box = chat_surface.TextBox()
    inbox: asyncio.Queue = asyncio.Queue()
    for char in typed:
        box.handle(ord(char))
    line = box.handle(13)
    assert line == typed
    inbox.put_nowait(line)

    with tempfile.TemporaryDirectory(prefix="aion-chat-box-") as directory:
        session = _open(directory)
        out = io.StringIO()
        rc = asyncio.run(chat_surface.run_loop(session, inbox, ticks=2, tick_s=0.0,
                                              out=out))
    assert rc == 0
    assert session.heard == 1
    assert session.world.thalamus is not None
    assert session.world.thalamus.crossed == 1, "the box's line was never heard"
    assert "heard  ext-00001" in out.getvalue()


def test_the_output_window_is_the_headless_stream() -> None:
    """The window is a VIEW of the same bytes: the loop's semantics did not move.

    Two sessions, same construction and same line: one prints to a StringIO as the
    headless surface does, the other to the ring the window is drawn from. The
    streams must agree, so the TUI cannot be a second implementation of the loop.
    """

    with tempfile.TemporaryDirectory(prefix="aion-chat-plain-") as directory:
        _, stream, rc = _drive(directory, [LINE], ticks=4)
    assert rc == 0

    ring = chat_surface.LineRing()
    redraws: list[int] = []
    with tempfile.TemporaryDirectory(prefix="aion-chat-ring-") as directory:
        session = _open(directory)
        inbox: asyncio.Queue = asyncio.Queue()
        inbox.put_nowait(LINE)
        asyncio.run(chat_surface.run_loop(
            session, inbox, ticks=4, tick_s=0.0,
            out=chat_surface.RingIO(ring, lambda: redraws.append(1))))

    assert redraws, "the ring was filled without ever asking the window to redraw"
    window = "\n".join(ring.as_list()) + "\n"
    # The closing block reads the wall clock, so the comparison ends where the clock
    # starts: everything the loop PRINTED is compared, byte for byte.
    assert window.split("\nclosing: ")[0] == stream.split("\nclosing: ")[0], (
        "the output window is not the headless stream")
    assert "voice" in window and window.count("gate=") == 4
    assert ring.rows(3, 200) == ring.as_list()[-3:], (
        "the window's last rows are not the tail of the stream")


def test_a_dumb_terminal_never_engages_curses(monkeypatch: pytest.MonkeyPatch) -> None:
    """MEASURED: $TERM is 'dumb' on this box's non-tty runs, and curses on a dumb
    terminal draws nothing and dies on the first getch. So the auto-detect refuses,
    and only an explicit ``--tui`` overrides it — which the surface then re-checks."""

    monkeypatch.setenv("TERM", "dumb")
    assert chat_surface._can_curses() is False
    assert chat_surface._wants_tui(chat_surface.parse_args([])) is False

    monkeypatch.setenv("TERM", "xterm")
    # Under pytest, stdin/stdout are not a tty either: the auto-detect still says no.
    assert chat_surface._can_curses() is False
    assert chat_surface._wants_tui(chat_surface.parse_args([])) is False
    assert chat_surface._wants_tui(chat_surface.parse_args(["--tui"])) is True
    assert chat_surface._wants_tui(chat_surface.parse_args(["--no-tui"])) is False
    assert chat_surface._wants_tui(
        chat_surface.parse_args(["--tui", "--no-tui"])) is False, (
        "the headless flag is not the last word")


def _pty_session(argv: list[str], *, rows: int = 30, cols: int = 110,
                 limit: float = 120.0) -> tuple[int, bytes]:
    """Run the surface on a REAL pty (stdlib only) and return (rc, everything drawn).

    The one thing a headless suite cannot see is the screen, so this is the only
    way to claim the draw path ran and the terminal was handed back. It types
    nothing: a keystroke race would make the claim a wall-clock assertion, and the
    key→inbox→loop path is measured headlessly above.
    """

    import fcntl
    import pty
    import select
    import struct
    import termios

    master, slave = pty.openpty()
    fcntl.ioctl(master, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))
    env = dict(os.environ, TERM="xterm", LANG="C.UTF-8")
    process = subprocess.Popen([sys.executable, *argv], stdin=slave, stdout=slave,
                              stderr=slave, env=env, cwd=str(AION),
                              start_new_session=True, close_fds=True)
    os.close(slave)
    chunks: list[bytes] = []
    deadline = time.monotonic() + limit

    def pump(seconds: float) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            ready, _, _ = select.select([master], [], [], 0.1)
            if not ready:
                if process.poll() is not None:
                    return
                continue
            try:
                data = os.read(master, 65536)
            except OSError:
                return
            if not data:
                return
            chunks.append(data)

    try:
        while process.poll() is None and time.monotonic() < deadline:
            pump(0.5)
        pump(0.2)                     # whatever the child wrote on its way out
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)
            pytest.fail(f"the tty session never ended: {argv}")
        return process.returncode, b"".join(chunks)
    finally:
        os.close(master)


def test_a_tty_session_draws_both_windows_and_hands_the_terminal_back() -> None:
    """THE ONE THING THE HEADLESS SUITE CANNOT SEE, on a real pty.

    The child engages curses, draws the stream and the box, ends on its tick cap,
    and — the claim that matters most — calls ``endwin``: the terminal is handed
    back (the alt-screen exit is in the bytes) rather than left in curses mode.
    """

    rc, drawn = _pty_session([str(AION / "real" / "chat.py"), "--tui", "--no-ingest",
                              "--ticks", "3", "--tick-s", "0"])
    assert rc == 0, f"the TUI exited {rc}: {drawn[-800:]!r}"
    text = drawn.decode("utf-8", "replace")
    assert "t0000  gate=" in text, f"the output window never drew the stream: {text[:600]!r}"
    assert "listening;" in text, "the banner is not the screen's first content"
    assert "up/down scroll" in text, "the input window's hint was not drawn"
    assert "-- following the loop --" in text, "the rule above the box was not drawn"
    assert b"\x1b[?1049l" in drawn, (
        "no alt-screen exit: the terminal was left in curses mode")


# --------------------------------------------------------------------------- #
# 8. THE THREAD BOUNDARY: the world on a worker, curses on main, the ring between
# --------------------------------------------------------------------------- #
#
# WHY THIS SHAPE EXISTS. A live tick calls the seats SYNCHRONOUSLY inside itself
# (``dmn/generator.py``'s ``urllib.request.urlopen``, ``cen/translate.py``'s the
# same), so one tick holds its thread for the whole seat round-trip. With the drive
# and the key poll on ONE thread the screen freezes and the keys arrive in a flush.
# The claims below pin the shape that ended that: the ring is written from the
# worker and drawn on main, the loop runs on the worker, the handshake ends the
# screen (carrying a worker's exception to main), curses refuses any other thread —
# and the last one MEASURES it on a real terminal against a slow fake seat.


def test_the_ring_is_written_from_the_worlds_thread_and_drawn_on_ours() -> None:
    """One writer (the worker), one reader (main), and one marshaller between them."""

    ring = chat_surface.LineRing(capacity=4000)
    lines = [f"line {index}" for index in range(200)]
    drawn: list[str] = []

    async def scene() -> None:
        loop = asyncio.get_running_loop()
        wanted = asyncio.Event()
        # THE SHIPPED MARSHALLER: whatever the worker writes ends in this flag.
        out = chat_surface.RingIO(ring, chat_surface._repainter(loop, wanted))

        def world_thread() -> None:
            for line in lines:
                print(line, file=out, flush=True)     # the worker's print path

        worker = threading.Thread(target=world_thread, name="aion-chat-world",
                                  daemon=True)
        worker.start()
        polls = 0
        while worker.is_alive():                      # the screen task's own loop
            if wanted.is_set():
                wanted.clear()
                drawn.extend(ring.rows(2, 80))        # THE MAIN THREAD DRAWS
            await asyncio.sleep(0.002)
            polls += 1
            assert polls < 50_000, "the worker never finished"
        worker.join()
        await asyncio.sleep(0.05)                     # one turn for the last request
        if wanted.is_set():
            wanted.clear()
            drawn.extend(ring.rows(2, 80))

    asyncio.run(scene())
    assert ring.as_list() == lines, "the ring lost or reordered the world's lines"
    assert ring.total == len(lines)
    assert drawn, "the ring was filled without the main loop ever being asked"
    assert drawn[-2:] == lines[-2:], (
        "the last repaint the main thread performed was not the tail of the stream")
    assert max(len(chunk) for chunk in drawn) <= 80, (
        "a row was drawn wider than the window")


def test_the_world_runs_on_the_worker_and_the_handshake_ends_the_screen() -> None:
    """The drive is another thread; the screen ends when that thread says so."""

    main_thread = threading.current_thread()
    ring = chat_surface.LineRing()
    box = chat_surface.TextBox()
    screen = chat_surface.Tui(ring, box)      # built HERE: it owns the main thread

    # (a) a tick cap: the drive runs to it on the worker, then hands over.
    with tempfile.TemporaryDirectory(prefix="aion-chat-worker-") as directory:
        session = _open(directory)
        ran_on: list[str] = []
        step = session.step

        async def spy(*args: object, **kwargs: object) -> list[str]:
            ran_on.append(threading.current_thread().name)
            return await step(*args, **kwargs)     # type: ignore[arg-type]

        session.step = spy                          # type: ignore[method-assign]
        rc = asyncio.run(chat_surface._screen(
            session, queue.Queue(), ring, box, screen, ticks=3, tick_s=0.0,
            verbosity="compact"))
        assert rc == 0
        assert session.tick == 3, "the loop did not tick to its cap"
        assert ran_on == ["aion-chat-world"] * 3, (
            f"the drive ran on {ran_on}: the world is not on the worker thread")
        assert threading.current_thread() is main_thread
        assert session.closed, "the handshake did not close the world"
        stream = "\n".join(ring.as_list())
        assert stream.count("gate=") == 3
        assert "residue: 0" in stream, (
            "the world was not closed through the loop's own closing block")

    # (b) ``:quit`` in the inbox: the loop ends BEFORE the next tick.
    ring = chat_surface.LineRing()
    screen = chat_surface.Tui(ring, box)
    with tempfile.TemporaryDirectory(prefix="aion-chat-worker-quit-") as directory:
        session = _open(directory)
        inbox: queue.Queue = queue.Queue()
        inbox.put_nowait(":quit")
        rc = asyncio.run(chat_surface._screen(
            session, inbox, ring, box, screen, ticks=None, tick_s=0.0,
            verbosity="compact"))
        assert rc == 0
        assert session.tick == 0, "the loop ticked past a quit"
        assert session.closed
        assert "residue: 0" in "\n".join(ring.as_list())


def test_a_world_that_dies_surfaces_on_the_main_thread() -> None:
    """A worker exception is carried to main and re-raised — never swallowed.

    The screen's ``finally`` still ``endwin``s on that path (``tui``), so the raise
    is what a bug report is made of and not a terminal left in curses mode.
    """

    ring = chat_surface.LineRing()
    box = chat_surface.TextBox()
    screen = chat_surface.Tui(ring, box)
    with tempfile.TemporaryDirectory(prefix="aion-chat-worker-crash-") as directory:
        session = _open(directory)

        async def broken(*args: object, **kwargs: object) -> list[str]:
            raise RuntimeError("the world fell over")

        session.step = broken                       # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="the world fell over"):
            asyncio.run(chat_surface._screen(
                session, queue.Queue(), ring, box, screen, ticks=1, tick_s=0.0,
                verbosity="compact"))
        session.close()


def test_curses_is_main_thread_only() -> None:
    """The law the split relies on: a draw from the world's thread is an ERROR."""

    ring = chat_surface.LineRing()
    screen = chat_surface.Tui(ring, chat_surface.TextBox())
    screen.draw()          # main thread: a no-op with no screen, and no complaint

    failures: list[BaseException] = []

    def other_thread() -> None:
        try:
            screen.draw()
        except BaseException as exc:            # noqa: BLE001 — what we assert on
            failures.append(exc)

    worker = threading.Thread(target=other_thread, name="aion-chat-world")
    worker.start()
    worker.join()
    assert failures, "a draw from another thread was allowed"
    assert isinstance(failures[0], RuntimeError)
    assert "curses is main-thread only" in str(failures[0])


# -- the slow seat: the live tier's blocking call, faked over real HTTP --------- #


#: How long the fake seat takes to answer ONE request. Five seconds is a live
#: round-trip's order of magnitude (MEASURED on this tree: the seats answer in
#: seconds, and the point is that it is far longer than a keystroke may wait).
SLOW_SEAT_S = 5.0

#: The bar a key must beat while a tick is in flight. ``2*KEY_POLL_S`` would be
#: 0.06s — the shape's own promise — and 2s leaves room for python, curses and a
#: loaded box while staying 2.5x below the tick it has to beat.
ECHO_LIMIT_S = 2.0

#: The child that runs the TUI against the fake seat. A pty needs a PROCESS (and
#: ``real/chat.py``'s CLI would bring the CPU tier's own DMN), so the test drives
#: the surface's public entry point with a world whose ONE live seat is the fake.
SLOW_SEAT_CHILD = """
import sys, tempfile
from pathlib import Path

AION, endpoint = Path(sys.argv[1]), sys.argv[2]
for path in (AION, AION / "real", AION / "real" / "metacircular"):
    sys.path.insert(0, str(path))

import chat as surface
from aion.dmn.generator import DmnConfig, VllmDmn
from aion.interface.thalamus import Thalamus
from aion.sim.world import SimConfig, World
from aion.training.curriculum import Curriculum
from live_dmn import LiveSeededDmn

curriculum = Curriculum()
world = World(
    SimConfig(level=2),
    state_dir=Path(tempfile.mkdtemp(prefix="aion-chat-slow-")),
    curriculum=curriculum,
    thalamus=Thalamus(),
    seeded_dmn=LiveSeededDmn(
        dmn=VllmDmn(DmnConfig(seed=0, use_vllm=True, endpoint=endpoint,
                              model="dmn", temperature=1.0, timeout=180.0)),
        curriculum=curriculum, level=2))
session = surface.Chat(world, level=2, label="slow fake seat")
raise SystemExit(surface.tui(session, ticks=None, tick_s=0.0,
                             preamble=["slow fake seat", surface.BANNER]))
"""


class _SlowSeat:
    """A seat's HTTP shape that answers every completion after ``seconds``.

    ``calls`` is how the test knows a tick is INSIDE the seat: the request arrived
    and the reply is still ``seconds`` away. ``content`` is what the seat says —
    the DMN's JSON by default (the generator parses it), or plain prose for the
    renderer's seat, whose reply IS the sentence the human reads.
    """

    def __init__(self, seconds: float, *, content: str | None = None) -> None:
        self.seconds = float(seconds)
        self.content = (
            content if content is not None
            else json.dumps({"text": "may the effector reach the dmn"}))
        self.calls = 0
        self._lock = threading.Lock()
        seat = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self) -> None:            # noqa: N802 — http.server's name
                length = int(self.headers.get("Content-Length") or 0)
                self.rfile.read(length)
                with seat._lock:
                    seat.calls += 1
                time.sleep(seat.seconds)
                body = json.dumps({
                    "choices": [{"message": {"content": seat.content}}],
                    "usage": {"completion_tokens": 8},
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args: object) -> None:
                return None                       # a quiet seat

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @property
    def endpoint(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def wait_for_call(self, count: int, *, limit: float) -> None:
        end = time.monotonic() + limit
        while True:
            with self._lock:
                if self.calls >= count:
                    return
            if time.monotonic() > end:
                raise AssertionError(
                    f"the fake seat saw {self.calls} call(s); the tick never reached "
                    f"it (wanted {count})")
            time.sleep(0.01)

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()


class _Pty:
    """A real terminal and the child on it: read what it drew, type what a human types."""

    def __init__(self, argv: list[str], *, rows: int = 30, cols: int = 110) -> None:
        import fcntl
        import pty
        import struct
        import termios

        self.master, slave = pty.openpty()
        fcntl.ioctl(self.master, termios.TIOCSWINSZ,
                    struct.pack("HHHH", rows, cols, 0, 0))
        env = dict(os.environ, TERM="xterm", LANG="C.UTF-8")
        self.process = subprocess.Popen([sys.executable, *argv], stdin=slave,
                                       stdout=slave, stderr=slave, env=env,
                                       cwd=str(AION), start_new_session=True,
                                       close_fds=True)
        os.close(slave)
        self.drawn = bytearray()

    def read(self, seconds: float) -> bytes:
        """Whatever the child drew within ``seconds`` (empty if it drew nothing)."""

        import select

        began = len(self.drawn)
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            ready, _, _ = select.select([self.master], [], [],
                                        max(0.0, min(0.05, end - time.monotonic())))
            if not ready:
                if self.process.poll() is not None:
                    break
                continue
            try:
                data = os.read(self.master, 65536)
            except OSError:
                break
            if not data:
                break
            self.drawn += data
        return bytes(self.drawn[began:])

    def until(self, needle: bytes, *, limit: float) -> None:
        """Read until ``needle`` has been drawn, or fail saying what it did draw."""

        end = time.monotonic() + limit
        while needle not in bytes(self.drawn):
            if time.monotonic() > end or self.process.poll() is not None:
                raise AssertionError(
                    f"the screen never drew {needle!r}: "
                    f"{bytes(self.drawn[-600:])!r}")
            self.read(0.05)

    def send(self, text: str) -> None:
        os.write(self.master, text.encode())

    def finish(self) -> tuple[int, bytes]:
        try:
            self.process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=10)
            raise AssertionError(
                f"the tty session never ended: {bytes(self.drawn[-600:])!r}")
        self.read(0.2)                 # whatever the child drew on its way out
        return self.process.returncode, bytes(self.drawn)

    def close(self) -> None:
        if self.process.poll() is None:
            self.process.kill()
            self.process.wait(timeout=10)
        os.close(self.master)


def test_typing_echoes_while_a_slow_seat_tick_is_in_flight() -> None:
    """THE LIVE BUG, as a regression test: a key must not wait for a seat.

    On a real pty, against a seat that sleeps ``SLOW_SEAT_S`` per request: a
    keystroke typed WHILE a tick is inside the seat is echoed on screen well within
    ``ECHO_LIMIT_S`` (the one-thread shape cannot do that — the poll is starved for
    the whole round-trip), and ``:quit`` typed during such a tick is answered AFTER
    that tick: its line is drawn, the closing block runs with residue 0, the
    terminal is handed back, and the process exits 0.
    """

    seat = _SlowSeat(SLOW_SEAT_S)
    terminal = _Pty(["-c", SLOW_SEAT_CHILD, str(AION), seat.endpoint])
    try:
        terminal.until(b"listening;", limit=180)          # curses is up, banner drawn
        terminal.until(b"t0000  gate=", limit=180)        # the first slow tick finished
        seat.wait_for_call(2, limit=180)                   # tick 1 is INSIDE the seat
        sent_at = time.monotonic()
        terminal.send("Z")                                 # one typed character
        terminal.until(b"Z", limit=ECHO_LIMIT_S)           # the box echoed it
        echoed_s = time.monotonic() - sent_at
        assert echoed_s < ECHO_LIMIT_S, (
            f"a key took {echoed_s:.2f}s to echo while a {SLOW_SEAT_S}s tick was in "
            f"flight: the key poll is starved, which is the bug this shape ends")

        seat.wait_for_call(3, limit=180)                   # tick 2 is INSIDE the seat
        quit_at = time.monotonic()
        terminal.send("\x15")                              # Ctrl-U: clear the box
        terminal.send(":quit\r")
        rc, drawn = terminal.finish()
        waited_s = time.monotonic() - quit_at
        text = drawn.decode("utf-8", "replace")
        assert rc == 0, f"the session exited {rc}: {text[-800:]!r}"
        ticks = [int(value) for value in re.findall(r"t(\d{4})  gate=", text)]
        assert ticks and max(ticks) >= 2, (
            f"the tick in flight when :quit was typed never drew its line: {ticks}")
        assert waited_s > 1.0, (
            f"the session ended {waited_s:.2f}s after :quit, inside a "
            f"{SLOW_SEAT_S}s tick: the world was torn down mid-tick")
        assert "residue: 0" in text, (
            "the closing block did not run: the world was not closed cleanly")
        assert b"\x1b[?1049l" in drawn, (
            "no alt-screen exit: endwin did not run")
    finally:
        terminal.close()
        seat.stop()


# --------------------------------------------------------------------------- #
# 9. THE RENDERER'S SEAT AND THE LOOP'S SETTLED TRUTH
# --------------------------------------------------------------------------- #
#
# WHY THESE TWO CLAIMS ARE ONE SECTION. The live voice has two halves and BOTH were
# dead before this unit, which is why the human heard "voice (invariant unparsed
# none) <- CEN text" twice and nothing else:
#
#   (a) the seat was never asked. ``LiveRenderer.present()`` buffered the formal
#       body into ``pending`` and NOTHING in the live path called ``flush()``, so
#       the renderer seat loaded (13101 MiB of Ministral on :8081) and the loop's
#       narration never left the buffer;
#   (b) even a wired seat would have narrated nothing: ``_invariant_of`` parsed
#       the reduction's PROLOG goal as an s-expression, which always failed
#       (``permitted(self_weights, effector)`` is functor-outside-parens), so the
#       loop's settled truth was the constant ``(invariant unparsed none)``.
#
# Both are measured here offline: the seat against a local HTTP stub (no model, no
# GPU), and the invariant at unit grain plus one real session's day rows. No wall
# clock is asserted; the stub answers immediately.


def _render_text(text: str) -> object:
    """One formal envelope of the kind the loop's render edge publishes."""

    return build_envelope(
        kind=Kind.RENDER_TEXT, payload={"text": text}, src=Node.CEN,
        dst=Node.RENDER, id="rt-1", ts=0.0, epoch=0, producer="test",
    )


class _Reduction:
    """The two fields ``_invariant_of`` reads off a reduction (goal + answer)."""

    def __init__(self, goal: str | None, status: str = "ok",
                 bindings: dict[str, str] | None = None) -> None:
        self.goal = goal
        self.status = status
        self.bindings = dict(bindings or {})


def test_the_seat_is_asked_once_per_tick_and_the_voice_carries_its_prose() -> None:
    """(a) THE SEAT'S CONTRACT, and what the LOOP now hands it (RE-DERIVED, #1139).

    The seat's own contract is unchanged and still measured here — two buffered
    bodies, ONE flush, two prose lines, a second flush that asks nothing, the CPU
    tier owning no seat at all. What the SWITCH moved is what the LOOP hands it:
    the CEN's invariant is inner speech and goes to the telemetry sink in both
    modes, so the live seat is no longer asked to narrate the loop's own organs
    (measured before this unit: every formal line reached the aloud sink, which is
    the finding #1139 names), and the one thing the loop now says ALOUD is its
    REPLY — rendered as its own words, never re-narrated (narrating a reply would
    be the laundering the REPLY exception exists to permit in the other direction).

    So the two halves measured here are: the seat still buffers and answers formal
    bodies (its unit path), and in a LIVE-driven loop over an addressed crossing
    the voice line carries the loop's reply VERBATIM while the seat was never asked
    about the inner speech.
    """

    sentence = "The loop answered that what was rendered can reach the DMN."
    seat = _SlowSeat(0.0, content=sentence)
    try:
        renderer = LiveRenderer(endpoint=seat.endpoint, model="renderer")
        renderer.present(_render_text("(invariant answered guard_reach rendered dmn)"))
        renderer.present(_render_text("(invariant no-proof permitted self_weights effector)"))
        assert len(renderer.pending) == 2, "present() did not BUFFER: the batch is the seam"
        assert renderer.flush() == [sentence, sentence], (
            "flush() did not ask the seat once per buffered body")
        assert seat.calls == 2, f"the seat saw {seat.calls} call(s), not two"
        assert renderer.pending == [], "flush() left the batch in the buffer"
        assert renderer.flush() == [] and seat.calls == 2, (
            "a second flush in the same tick asked the seat again: ONE flush per tick")
        assert renderer.failures == 0

        # The CPU TIER's renderer: no seat, no buffer, nothing to say — which is why
        # its bytes cannot move.
        cpu = Renderer()
        assert cpu.flush() == [], "the base renderer asked a seat it does not have"

        # AND IN A LIVE-DRIVEN LOOP: one line heard, so one reply spoken aloud.
        # The seat is left ENDPOINT-ARMED but is never asked — the loop hands it no
        # formal body any more — and the reply reaches the human byte for byte.
        calls_before = seat.calls
        with tempfile.TemporaryDirectory(prefix="aion-chat-voice-") as directory:
            session = _open(directory)
            live = LiveRenderer(endpoint=seat.endpoint, model="renderer")
            session.world.renderer = live
            session.hear(LINE)
            out = io.StringIO()
            rc = asyncio.run(chat_surface.run_loop(
                session, asyncio.Queue(), ticks=6, tick_s=0.0, out=out))
        assert rc == 0
        stream = out.getvalue()
        voices = [line for line in stream.splitlines() if "voice" in line]
        assert voices, (
            "no voice line over 6 ticks with a line heard: the addressed crossing "
            "never produced a reply, so nothing about the voice was measured")
        assert all("<- dmn reply" in line for line in voices), (
            f"a voice line is not the loop's reply: {voices}")
        assert any(text in line for line in voices for text in ADDRESSED_TEMPLATES), (
            f"the voice lines carry no addressed composition: {voices}")
        assert "<- CEN" not in stream, (
            "the inner speech reached the aloud stream: the CEN's narration is "
            "telemetry now, and the aloud stream carries the REPLY only")
        assert seat.calls == calls_before, (
            f"the seat was asked {seat.calls - calls_before} more time(s) by the loop: "
            f"a reply is spoken "
            f"as its own words and inner speech is telemetry, so the live seat has no "
            f"loop content left to narrate (re-derived by #1139's routing)")
        assert live.inner_said > 0 and live.replied > 0, (
            f"inner speech {live.inner_said} / replies {live.replied}: the routing "
            f"did not split the two streams")
    finally:
        seat.stop()


def test_the_invariant_is_a_ground_fact_about_what_the_loop_knows() -> None:
    """(b) THE INVARIANT MOVED. A PROLOG goal grounds off the reduction's OWN
    answer; an s-expr-shaped goal keeps the original resolution; and every result
    is a GROUND s-expression the payload model will accept.
    """

    # A PROLOG goal: the answer first, then what was asked, all of it ground.
    proved = _invariant_of(_Reduction("guard_reach(rendered, dmn)", "ok"))
    assert proved == "(invariant answered guard_reach rendered dmn)", proved
    failed = _invariant_of(_Reduction("permitted(self_weights, effector)", "fail"))
    assert failed == "(invariant no-proof permitted self_weights effector)", failed
    bound = _invariant_of(_Reduction("guard_reach(self_weights, ?target)", "ok",
                                     {"?target": "effector"}))
    assert bound == "(invariant answered guard_reach self_weights target=effector)", bound

    # Backwards compatibility: an s-expr-shaped goal takes the ORIGINAL path.
    assert _invariant_of(_Reduction("(invariant denied x)")) == "(invariant invariant denied)"
    assert _invariant_of(_Reduction("(holds tick-1 ?what)")) == "(invariant holds tick-1)"
    assert _invariant_of(_Reduction(None)) == "(invariant declined none)"

    for text in (proved, failed, bound):
        assert is_ground(parse_sexpr(text)), f"the invariant is not ground: {text!r}"
        from aion.bus.envelope import InvariantPayload
        InvariantPayload(sexpr=text)      # the loop could publish it, or it is no invariant

    # ONE REAL SESSION: no tick's invariant carries the degenerate text, each one is
    # a ground s-expression, and the loop's settled truth has CONTENT.
    with tempfile.TemporaryDirectory(prefix="aion-chat-inv-") as directory:
        session = _open(directory)
        world = session.world

        async def session_ticks() -> list[object]:
            return [await world.tick(tick) for tick in range(6)]

        records = asyncio.run(session_ticks())
        session.close()

    assert any(record.goal for record in records), (
        "no tick asked the engine a goal: the session measured nothing")
    for record in records:
        assert "unparsed" not in record.invariant, (
            f"the invariant is still degenerate: {record.invariant!r}")
        assert is_ground(parse_sexpr(record.invariant)), (
            f"a tick's invariant is not ground: {record.invariant!r}")
    asked = [record for record in records if record.goal]
    for record in asked:
        assert record.invariant.startswith(("(invariant answered ", "(invariant no-proof ")), (
            f"{record.goal!r} grounded to {record.invariant!r}: the answer is not in it")
        atoms = _ground_terms(record.goal)
        assert all(atom in record.invariant for atom in atoms), (
            f"the invariant dropped part of the goal: {record.invariant!r}")
    assert world.invariant != "(invariant genesis none)", (
        "the loop never moved off its genesis invariant")
