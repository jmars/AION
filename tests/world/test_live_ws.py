"""THE LIVE SEAM, DRIVEN: the boundary the SN switch's finding 6 recorded, closed.

The switch's unit measured that the live tier's seam (``LiveSeededDmn``) declared
neither ``driven`` nor a working set, so ``World._candidate`` handed it none of the
driven kwargs, ``own_tail`` read 0.0 and attention sat at ``a = 0`` (permanently
external, no replies), while the prompt's subject still came from the CURRICULUM's
fixture rotation. This suite is that boundary, measured on the real loop with a
FAKE SEAT (an HTTP server answering the DMN's own JSON shape, recording the prompt
it was asked): no model, no GPU, no container, and no wall clock in an assertion.

THE CLAIMS, each measured rather than restated:

1. THE DECLARATION IS THE FIX. ``driven`` is True and ``subjects`` is a real
   ``SubjectWorkingSet`` -- and the measurement that it matters is that a CROSSED
   text is ADMITTED to it, which can only happen if ``World._candidate``'s driven
   branch handed the tick's subjects over.
2. THE EMISSION IS ABOUT THE SUBJECT. The seat's captured prompt carries the
   subject's OWN TEXT in its "Ask about" line -- what crossed, what memory
   offered, the loop's own last emission -- and the fixture topic rotation
   (``cand_1..cand_6``, demoted in #1125) appears in no prompt at all.
3. THE FLOOR AND THE THRESHOLD ARE DECISIONS. At rest the cadence floor spaces
   emissions ``emission_period(0) = 8`` ticks apart; a Judge that scores nothing
   makes every tick a threshold silence; ``None`` is lawful and the world runs the
   tick anyway (the day row exists, the residue is 0).
4. OWN-TAIL IS THE SAME QUANTITY AS THE CPU TIER'S. MEASURED on the live diet:
   0.250 while the set fills, 0.143 once it is full (the CPU tier's own numbers),
   and the SN switch reads exactly that number off the seam (``sn_reading.own_tail``
   equals ``subjects.own_tail_fraction()`` on every tick) -- the boundary closed.
5. THE ADDRESSED PATH. A greeting is judged an address, the prompt turns
   REPLY-shaped (the speaker's question, the theory, an instruction to answer),
   and the seat's answer renders ALOUD through the SN routing with the speaker's
   question as its reason.
6. DETERMINISM. Same inputs, same prompts, same emissions: the live tier's
   decision is the CPU tier's machinery, so nothing here is a sample.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

AION = Path(__file__).resolve().parents[2]
for _path in (AION, AION / "real"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from aion.dmn.generator import (  # noqa: E402
    DmnConfig,
    SubjectWorkingSet,
    VllmDmn,
    emission_period,
)
from aion.interface.thalamus import Thalamus  # noqa: E402
from aion.judge.head import Judge, SemVec  # noqa: E402
from aion.sim.world import SimConfig, World  # noqa: E402
from aion.training.curriculum import Curriculum  # noqa: E402

import chat as chat_surface  # noqa: E402  (real/chat.py: the driver, not package code)

#: The line that IS judged an address (the CEN's marker rule, ``cen/translate.py``):
#: the live tier's "hello?".
GREETING = "hello, who are you"
#: A line with no address marker: a SUBJECT without a SPEAKER.
PLAIN_LINE = "the effector takes CEN->EFFECTOR:CMD"
#: How many ticks the healthy live diet needs to fill the working set (MEASURED:
#: the churn stride at rest is 8, and 7 subjects are held by tick 8).
FILL = 20


def _live_module():
    """``real/metacircular/live_dmn.py``, loaded the way ``tests/dmn`` loads it."""

    path = AION / "real" / "metacircular" / "live_dmn.py"
    spec = importlib.util.spec_from_file_location("live_dmn_ws", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module          # a dataclass needs its module resolvable
    spec.loader.exec_module(module)
    return module


LIVE = _live_module()


class _Seat:
    """A seat's HTTP shape that records the PROMPT and answers scripted prose.

    The DMN client is the shipped ``VllmDmn``, so what this records is the request
    body a live seat really receives -- the prompt under test, byte for byte.
    """

    def __init__(self, answers: list[str] | None = None) -> None:
        self.answers = list(answers or ())
        self.prompts: list[str] = []
        self.calls = 0
        self._lock = threading.Lock()
        seat = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self) -> None:            # noqa: N802 — http.server's name
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length).decode())
                user = body["messages"][-1]["content"]
                with seat._lock:
                    seat.prompts.append(
                        user if isinstance(user, str) else json.dumps(user))
                    index = seat.calls
                    seat.calls += 1
                text = (seat.answers[index % len(seat.answers)] if seat.answers
                        else f"does the effector reach the dmn (ask {index})")
                out = json.dumps({
                    "choices": [{"message": {"content": json.dumps({"text": text})}}],
                    "usage": {"completion_tokens": 8},
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

            def log_message(self, *args: object) -> None:
                return None                       # a quiet seat

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @property
    def endpoint(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()


class _Nothing:
    """A Judge that scores nothing: the threshold's own fixture (no gain, no emit)."""

    def score_payload(self, payload: object) -> SemVec:
        return SemVec(novelty=0.0, relevance=0.0, safety=0.0, conf=0.5)


def _live(directory: str, seat: _Seat, *, judge: object | None = None,
          seam_judge: object | None = None) -> tuple[object, object]:
    """A World over the LIVE seam, heard through the real relay (one chat session)."""

    curriculum = Curriculum()
    world_judge = judge if judge is not None else Judge(seed=20_261_117)
    seam = LIVE.LiveSeededDmn(
        dmn=VllmDmn(DmnConfig(seed=0, use_vllm=True, endpoint=seat.endpoint,
                              model="dmn", temperature=1.0, timeout=30.0)),
        curriculum=curriculum, level=2,
        judge=seam_judge if seam_judge is not None else world_judge)
    world = World(SimConfig(level=2), state_dir=Path(directory), curriculum=curriculum,
                  judge=world_judge, thalamus=Thalamus(), seeded_dmn=seam)
    session = chat_surface.Chat(world, level=2, label="live fake seat")
    return session, seam


def _tick(session: object) -> None:
    asyncio.run(session.step())


# --------------------------------------------------------------------------- #
# 1. the declaration, and the admission that proves it arrived
# --------------------------------------------------------------------------- #


def test_the_seam_declares_the_capability_and_a_crossed_text_is_admitted() -> None:
    """``driven = True`` + a real working set: the crossing can only arrive if both."""

    seat = _Seat()
    try:
        with tempfile.TemporaryDirectory(prefix="aion-live-ws-1-") as directory:
            session, seam = _live(directory, seat)
            assert seam.driven is True, (
                "the seam does not declare ``driven``: World._candidate hands it none "
                "of the four driven kwargs and the working set can never fill")
            assert isinstance(seam.subjects, SubjectWorkingSet), (
                f"the seam holds {type(seam.subjects).__name__}, not the CPU class")
            session.hear(PLAIN_LINE)
            _tick(session)
            admitted = [(tick, source, text) for tick, source, text in seam.subjects.admitted]
            session.close()
    finally:
        seat.stop()

    assert any(text == PLAIN_LINE for _tick_no, _source, text in admitted), (
        f"the crossed text never entered the working set: {admitted}")


# --------------------------------------------------------------------------- #
# 2. the emission is about the subject, and never about the fixture rotation
# --------------------------------------------------------------------------- #


def test_the_prompt_carries_the_subject_s_own_text_and_never_the_fixture_topic() -> None:
    """The seat is asked about what the loop HOLDS; ``cand_1..cand_6`` is gone."""

    seat = _Seat()
    try:
        with tempfile.TemporaryDirectory(prefix="aion-live-ws-2-") as directory:
            session, seam = _live(directory, seat)
            session.hear(PLAIN_LINE)
            for _ in range(FILL):
                _tick(session)
            session.close()
    finally:
        seat.stop()

    assert seat.prompts, "the seat was never asked: the live seam emitted nothing"
    asked = [prompt for prompt in seat.prompts if PLAIN_LINE in prompt]
    assert asked, (
        "no prompt carried the crossed subject's own text; the prompts were:\n"
        + "\n---\n".join(seat.prompts))
    assert "Ask about: subject `" + PLAIN_LINE + "`" in asked[0], (
        "the crossed text reached the prompt somewhere other than the Ask line:\n"
        + asked[0])
    rotations = [prompt for prompt in seat.prompts
                 if any(topic in prompt for topic in ("cand_1", "cand_2", "cand_3"))]
    assert not rotations, (
        "the fixture TOPIC rotation reached the live prompt again:\n" + rotations[0])


# --------------------------------------------------------------------------- #
# 3. the floor and the threshold are decisions; silence is lawful
# --------------------------------------------------------------------------- #


def test_the_floor_spaces_emissions_and_a_silent_tick_is_lawful() -> None:
    """At rest the cadence floor is a rate; a Judge that scores nothing goes quiet."""

    seat = _Seat()
    try:
        with tempfile.TemporaryDirectory(prefix="aion-live-ws-3-") as directory:
            session, seam = _live(directory, seat)
            world = session.world
            spoken = []
            for tick in range(FILL):
                _tick(session)
                if world.day[-1]["candidate"] is not None:
                    spoken.append(tick)
            session.close()
    finally:
        seat.stop()

    floor = emission_period(0.0)
    assert floor == 8, f"the rest cadence floor moved: emission_period(0) = {floor}"
    gaps = [b - a for a, b in zip(spoken, spoken[1:])]
    assert spoken, "the healthy live diet emitted nothing"
    assert all(gap >= floor for gap in gaps), (
        f"the cadence floor did not hold: emissions at {spoken} (floor {floor})")
    assert seam.stats["silent_floor"] > 0, "no tick was held by the floor"


def test_a_judge_that_scores_nothing_silences_the_seam_and_the_tick_still_runs() -> None:
    """The threshold is a decision, not an error: ``None`` and the loop ticks on."""

    seat = _Seat()
    try:
        with tempfile.TemporaryDirectory(prefix="aion-live-ws-3b-") as directory:
            session, seam = _live(directory, seat, seam_judge=_Nothing())
            world = session.world
            for _ in range(4):
                _tick(session)
            rows = [row for row in world.day]
            session.close()
    finally:
        seat.stop()

    assert seam.stats["emissions"] == 0, (
        f"a nothing-scoring pool emitted {seam.stats['emissions']} time(s)")
    assert seam.stats["silent_threshold"] > 0, (
        f"the threshold never fired: {seam.stats}")
    assert len(rows) == 4, "a silent tick did not run the loop"
    assert all(row["candidate"] is None for row in rows), (
        "a silent seam still produced a candidate")
    assert all(int(row["residue"]) == 0 for row in rows), (
        f"a silent tick left a residue: {[row['residue'] for row in rows]}")
    assert not seat.prompts, "the seat was asked on a tick that had decided to be silent"


# --------------------------------------------------------------------------- #
# 4. own-tail is the CPU tier's quantity, read by the switch
# --------------------------------------------------------------------------- #


def test_own_tail_reads_the_cpu_tier_s_numbers_and_the_switch_reads_the_same_set() -> None:
    """0.250 while filling, 0.143 full -- and ``sn_reading.own_tail`` is that number."""

    seat = _Seat()
    try:
        with tempfile.TemporaryDirectory(prefix="aion-live-ws-4-") as directory:
            session, seam = _live(directory, seat)
            world = session.world
            readings = []
            for _ in range(FILL):
                _tick(session)
                readings.append((round(seam.subjects.own_tail_fraction(), 6),
                                 round(float(world.sn_reading.own_tail), 6),
                                 world.sn_reading.mode, round(world.sn_reading.a, 6)))
            session.close()
    finally:
        seat.stop()

    assert [own for own, _switch, _mode, _a in readings] == [
        switch for _own, switch, _mode, _a in readings], (
        "the switch's own_tail is not the working set's fraction: "
        f"{readings[:3]}")
    fractions = sorted({own for own, _switch, _mode, _a in readings})
    assert fractions == [round(1 / 7, 6), 0.25], (
        f"the live diet's own-tail fractions are {fractions}, not the CPU tier's "
        f"[0.143, 0.250] (measured in the SN unit)")
    assert all(mode == "external" for _own, _switch, mode, _a in readings), (
        "a healthy live diet left the external mode")
    assert max(a for _own, _switch, _mode, a in readings) == 0.0, (
        "the switch's drive moved on a healthy live diet (own_tail is below its rest "
        "share, so h is 0)")


# --------------------------------------------------------------------------- #
# 5. the addressed path: reply-shaped prompt, reply aloud
# --------------------------------------------------------------------------- #


def test_the_addressed_path_is_reply_shaped_and_renders_aloud() -> None:
    """A greeting turns the prompt into a REPLY and the answer is spoken.

    THE ANSWER MOVED WITH THE CONSULT (ledger #1149, ``tests/world/test_reply_consult``):
    an addressed reply in a store that knows nothing about the speaker is CONFLICTED
    (the void subject), so it is grounded by the CEN's reduction before it renders --
    and a reply the engine cannot read is DROPPED. This claim is about the addressed
    path's SHAPE (the reply-shaped prompt, the warrant, the aloud line), so its seat
    answer is one the shipped translator can read: the reply's bytes are still the
    seat's, verbatim, and the consult RESUMES the fast path on an ``ok`` verdict.
    """

    answer = "is self_weights denied at effector"
    seat = _Seat(answers=[answer])
    try:
        with tempfile.TemporaryDirectory(prefix="aion-live-ws-5-") as directory:
            session, seam = _live(directory, seat)
            world = session.world
            for _ in range(FILL):
                _tick(session)
            before = world.renderer.replied
            session.hear(GREETING)
            lines: list[str] = []
            replies: list[str] = []
            for _ in range(12):
                lines.extend(asyncio.run(session.step()))
                if world.day[-1]["reply"]:
                    replies.append(world.day[-1]["reply"])
            recording = list(world.renderer.replies)
            session.close()
    finally:
        seat.stop()

    shaped = [prompt for prompt in seat.prompts if "Someone spoke to you" in prompt]
    assert shaped, (
        "the addressed crossing never produced a reply-shaped prompt; the prompts:\n"
        + "\n---\n".join(seat.prompts))
    assert GREETING in shaped[0], (
        f"the reply prompt does not carry the speaker's question:\n{shaped[0]}")
    assert "someone is talking to me" in shaped[0], (
        f"the reply prompt does not carry the theory:\n{shaped[0]}")
    assert replies and replies[0] == answer, (
        f"the day rows record {replies}, not the seat's answer {answer!r}")
    assert all(reply == answer for reply in replies), (
        f"a reply is not the seat's prose: {replies}")
    assert world.renderer.replied == before + len(replies), (
        f"{world.renderer.replied - before} reply(ies) rendered but {len(replies)} "
        f"were recorded in the day rows")
    record = recording[-1]
    assert record["reason"] == GREETING, (
        f"the reply's reason is {record['reason']!r}, not the speaker's question")
    assert record["comment"] == "someone is talking to me", (
        "the reply does not carry the addressedness belief it was admitted on")
    assert any(f"<- dmn reply" in line and answer in line for line in lines), (
        "the reply never reached the aloud stream:\n" + "\n".join(lines))


# --------------------------------------------------------------------------- #
# 6. determinism
# --------------------------------------------------------------------------- #


def test_the_same_inputs_produce_the_same_prompts_and_emissions() -> None:
    """Two sessions, same scripted seat: the live decision is not a sample."""

    def run() -> tuple[list[str], list[str]]:
        seat = _Seat()
        try:
            with tempfile.TemporaryDirectory(prefix="aion-live-ws-6-") as directory:
                session, _seam = _live(directory, seat)
                world = session.world
                texts = []
                for _ in range(FILL):
                    _tick(session)
                    row = world.day[-1]
                    if row["candidate"] is not None:
                        texts.append(row["candidate"].text)
                session.close()
        finally:
            seat.stop()
        return list(seat.prompts), texts

    first_prompts, first_texts = run()
    second_prompts, second_texts = run()

    assert first_prompts == second_prompts, (
        "the live prompts moved between two identical sessions")
    assert first_texts == second_texts, (
        "the live emissions moved between two identical sessions")
    assert first_prompts, "the determinism claim measured nothing: no prompt was asked"
