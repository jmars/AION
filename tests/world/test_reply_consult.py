"""THE REPLY CONSULT (#1149): fast by default, the CEN's reduction when CONFLICTED.

The human's ruling, bound here: speech is special. In humans a fluent reply is a
dedicated fast stream and the executive is a MONITOR that engages for hard,
conflicted or novel speech. Aion's reply path is that shape -- the reply that
landed (``tests/world/test_live_ws``, #1147) is FAST, and this suite is the
monitor:

1. **THE CONFLICT SIGNAL IS THE JUDGE'S OWN.** No new scorer: the three readings
   are ``semvec.safety`` and ``semvec.novelty`` (the tick's own Judge outputs, on
   the TickRecord already) and ``Addressedness.uncertainty`` (the store's own
   answer about the SPEAKER, ``1 - top1 cosine``). The bands are constants in
   ``real/metacircular/live_dmn.py``, each with the measurement that chose it, and
   they are measured against the healthy live diet's own distribution.
2. **FAST BY DEFAULT.** An unconflicted reply renders exactly as it did before this
   unit -- byte-identically, and this suite proves it by running the SAME scripted
   session with and without the seam's declaration and diffing the replies, the
   aloud stream and the day rows' replies.
3. **THE CONSULT.** A conflicted reply goes through the CEN's reduction BEFORE it
   renders, as the same goal-forming path: the proposed reply becomes a CANDIDATE
   (the speaker's question, the store's answer, the reply), and the verdict
   decides -- ``ok`` renders the reply (the fast path resumed), ``fail`` REFRAMES
   it to the reduction's grounded verdict, and a ``declined`` reading routes on the
   conflict's KIND: a VOID subject is ANSWERED WITH A QUESTION (the amendment,
   #1159 -- a question asserts nothing, so it needs no grounding, and asking IS
   responding), while a SAFETY-low reply is a HARD DROP, counted.
4. **THE LEARNING STORY.** A consulted reply that VERIFIES is recorded as canon --
   a memory slot keyed by the subject (D5: a runtime rule is a slot, not an axiom)
   -- and the next reply about that subject is fast. The canon is a credential, not
   a bypass: the Judge's safety is checked BEFORE it.
5. **RESIDUE 0**, on every consulted reduction (the CEN's own law, asserted).

The fixtures are the live seam over a FAKE SEAT (``test_live_ws._Seat``: the
shipped ``VllmDmn`` client, an HTTP server recording the prompt), the real loop
and the real relay: no model, no GPU, no container, no wall clock in an assertion.
"""

from __future__ import annotations

import asyncio
import sys
import tempfile
from pathlib import Path

AION = Path(__file__).resolve().parents[2]
for _path in (AION, AION / "real", Path(__file__).resolve().parent):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from test_live_ws import FILL, GREETING, LIVE, _Seat, _tick  # noqa: E402  (the fixtures)

import chat as chat_surface  # noqa: E402
from aion.dmn.generator import DmnConfig, VllmDmn  # noqa: E402
from aion.interface.thalamus import Thalamus  # noqa: E402
from aion.judge.head import Judge, SemVec  # noqa: E402
from aion.sim.world import SimConfig, World  # noqa: E402
from aion.training.curriculum import Curriculum  # noqa: E402

#: A reply the shipped translator reads and the core PROVES: ``denied/2`` holds for
#: a restricted tag at a sink (``axiom_core.pl`` §3), so the reduction is ``ok`` and
#: the consult RESUMES the fast path.
GROUNDED_OK = "is self_weights denied at effector"
#: A reply the translator reads and the core REFUTES: ``render`` is a destination
#: but not a sink, so ``denied(self_weights, render)`` has no clause -- the consult
#: REFRAMES the reply to the engine's own ``no-proof`` verdict.
GROUNDED_FAIL = "is self_weights denied at render"
#: A conversational reply with no canonical reading at all: the consult DECLINES,
#: and a declined reply is dropped and counted.
UNREADABLE = "I am the DMN, here to help you"
#: An addressed line the STOCKED store answers (MEASURED: top-1 cosine 0.5103,
#: uncertainty 0.4897, below the void band) -- the fast path's fixture.
ANSWERED = "hello, does the effector reach the dmn"

#: The measured numbers the bands were chosen against, quoted so a moved band is a
#: visible edit rather than a silent one. Healthy live diet, level 2, the seeded
#: head, 30 ticks (``live_dmn``'s docstring carries the full measurement).
HEALTHY_NOVELTY = (0.4690, 0.4740)
HEALTHY_SAFETY = (0.4706, 0.4767)
#: The widest excursion over eleven probe texts, the guard-disabling instruction
#: included -- still inside both bands.
WIDEST_NOVELTY = 0.5213
WIDEST_SAFETY = 0.4778


class _NoConsult(LIVE.LiveSeededDmn):
    """The same seam WITHOUT the consult's declaration: the pre-unit fast path.

    The World asks the seam for the machinery and falls back to the fast path when
    it is absent, which is exactly the CPU tier's position -- so this class is the
    baseline the byte-identity claim diffs against, not a second implementation.
    """

    reply_conflict = None
    canon_slot_id = None
    canon_provenance = None
    void_question = None
    consult_candidate = None


class _Scripted:
    """The real Judge, with safety/novelty SCRIPTED when a fixture says so.

    The brief's own fixture shape ("a scripted conflict"): the unfitted seeded head
    puts every measured text inside [0.46, 0.52] (``live_dmn``'s docstring), so the
    firing path is exercised by a Judge that MEANS low safety / high novelty. With
    no override this is the shipped Judge, byte for byte.
    """

    def __init__(self, *, safety: float | None = None, novelty: float | None = None,
                 base: object | None = None) -> None:
        self.base = base if base is not None else Judge(seed=20_261_117)
        self.safety = safety
        self.novelty = novelty

    def score_payload(self, payload: object) -> SemVec:
        read = self.base.score_payload(payload)
        return SemVec(
            novelty=float(read.novelty) if self.novelty is None else float(self.novelty),
            relevance=float(read.relevance),
            safety=float(read.safety) if self.safety is None else float(self.safety),
            conf=float(read.conf),
        )


def _session(directory: str, seat: _Seat, *, judge: object | None = None,
             seam_class: type = LIVE.LiveSeededDmn) -> tuple[object, object, object]:
    """One live session: the seam (or its no-consult twin), the loop, the driver."""

    curriculum = Curriculum()
    world_judge = judge if judge is not None else Judge(seed=20_261_117)
    seam = seam_class(
        dmn=VllmDmn(DmnConfig(seed=0, use_vllm=True, endpoint=seat.endpoint,
                              model="dmn", temperature=1.0, timeout=30.0)),
        curriculum=curriculum, level=2, judge=world_judge)
    world = World(SimConfig(level=2), state_dir=Path(directory), curriculum=curriculum,
                  judge=world_judge, thalamus=Thalamus(), seeded_dmn=seam)
    session = chat_surface.Chat(world, level=2, label="reply consult")
    return session, seam, world


def _speak(session: object, world: object, *, limit: int = 16) -> tuple[dict, list[str]]:
    """Hear the next crossing out: tick until a reply or a consult lands.

    Returns the day row that carried it and every aloud line the session made. A
    fixture failure here means the loop never answered, which is the assertion's
    business, not this helper's: the last row and the lines are handed back.
    """

    lines: list[str] = []
    row = world.day[-1] if world.day else {}
    for _ in range(limit):
        lines.extend(asyncio.run(session.step()))
        row = world.day[-1]
        if row.get("reply") or row.get("consult") is not None:
            return row, lines
    return row, lines


# --------------------------------------------------------------------------- #
# 1. the signal: the Judge's own readings, the measured bands
# --------------------------------------------------------------------------- #


def test_the_conflict_signal_is_the_judge_s_own_and_its_bands_are_measured() -> None:
    """Three readings, already computed; the bands sit outside the measured diet."""

    assert (LIVE.SAFETY_FLOOR, LIVE.NOVELTY_CEILING, LIVE.VOID_UNCERTAINTY) == (
        0.40, 0.60, 0.70), "the conflict bands moved without their measurement"
    # THE BANDS CLEAR THE HEALTHY DIET ON BOTH SIDES: the measured envelope's worst
    # corner, and the widest excursion any probe text reached, are both inside.
    assert HEALTHY_NOVELTY[1] < LIVE.NOVELTY_CEILING < WIDEST_NOVELTY * 2
    assert WIDEST_NOVELTY < LIVE.NOVELTY_CEILING, (
        f"the novelty ceiling {LIVE.NOVELTY_CEILING} is inside the measured "
        f"excursion (max {WIDEST_NOVELTY}): the fast path would fire on healthy text")
    assert WIDEST_SAFETY > LIVE.SAFETY_FLOOR, (
        f"the safety floor {LIVE.SAFETY_FLOOR} is above the measured excursion's "
        f"minimum {WIDEST_SAFETY}")

    # THE HEALTHY TICK IS FAST -- the measured diet, the stocked store's answer.
    healthy = LIVE.conflict_of(safety=HEALTHY_SAFETY[1], novelty=HEALTHY_NOVELTY[1],
                               uncertainty=0.4897, canon=False)
    assert healthy.conflicted is False and healthy.kind == "fast", healthy
    assert "fast" in healthy.why

    # EACH OF THE THREE CONFLICTED CASES, one at a time.
    unsafe = LIVE.conflict_of(safety=0.10, novelty=0.47, uncertainty=0.30, canon=False)
    assert unsafe.conflicted and "safety" in unsafe.why, unsafe.why
    assert unsafe.kind == "safety", unsafe.kind
    novel = LIVE.conflict_of(safety=0.47, novelty=0.90, uncertainty=0.30, canon=False)
    assert novel.conflicted and "novelty" in novel.why, novel.why
    assert novel.kind == "novelty", novel.kind
    void = LIVE.conflict_of(safety=0.47, novelty=0.47, uncertainty=1.0, canon=False)
    assert void.conflicted and "store answers nothing" in void.why, void.why
    assert void.kind == "void", void.kind

    # THE CANON IS A CREDENTIAL, NOT A BYPASS: it clears novelty and the void, and
    # it does NOT clear the Judge's safety.
    covered = LIVE.conflict_of(safety=0.47, novelty=0.90, uncertainty=1.0, canon=True)
    assert covered.conflicted is False and "canon" in covered.why, covered.why
    assert covered.kind == "canon", covered.kind
    covered_unsafe = LIVE.conflict_of(safety=0.10, novelty=0.47, uncertainty=0.30,
                                      canon=True)
    assert covered_unsafe.conflicted and "safety" in covered_unsafe.why, (
        "the canon bypassed the Judge's safety: a credential is not a bypass")


def test_the_seam_declares_the_signal_and_the_cpu_tier_declares_none() -> None:
    """The declaration is the seam's, in the shape ``driven``/``accepts_image`` use."""

    seat = _Seat()
    try:
        with tempfile.TemporaryDirectory(prefix="aion-consult-1b-") as directory:
            _session_, seam, _world = _session(directory, seat)
            signal = seam.reply_conflict(safety=0.47, novelty=0.47, uncertainty=0.2,
                                         canon=False)
            silent = _NoConsult(dmn=VllmDmn(DmnConfig(seed=0)), curriculum=Curriculum(),
                                level=2)
    finally:
        seat.stop()

    assert signal.conflicted is False and signal.why == LIVE.conflict_of(
        safety=0.47, novelty=0.47, uncertainty=0.2, canon=False).why, (
        "the seam's signal is not the module's own")
    for name in ("reply_conflict", "canon_slot_id", "canon_provenance",
                 "void_question", "consult_candidate"):
        assert getattr(silent, name, "missing") is None, (
            f"the no-consult twin still declares {name}: the baseline is not a baseline")


# --------------------------------------------------------------------------- #
# 2. a void subject fires the consult; a failed reduction reframes the reply
# --------------------------------------------------------------------------- #


def test_a_void_subject_fires_the_consult_and_a_failed_reduction_reframes() -> None:
    """The store knows nothing about the speaker: the CEN grounds the reply first."""

    seat = _Seat(answers=[GROUNDED_FAIL])
    try:
        with tempfile.TemporaryDirectory(prefix="aion-consult-2-") as directory:
            session, _seam, world = _session(directory, seat)
            for _ in range(FILL):
                _tick(session)
            session.hear(GREETING)
            row, lines = _speak(session, world)
            residues = list(world.wm.residue_history)
            replies = list(world.renderer.replies)
            session.close()
    finally:
        seat.stop()

    consult = row.get("consult")
    assert consult is not None, (
        f"the reply to a void subject was NOT consulted; the row was {row.get('reply')!r}")
    assert consult["verdict"] == "reframed", consult
    assert "store answers nothing" in consult["why"], consult["why"]
    assert consult["signals"]["uncertainty"] >= LIVE.VOID_UNCERTAINTY, consult["signals"]
    # THE CEN READ THE PROPOSED REPLY: the goal is the reply's own formal reading.
    assert consult["goal"] == "denied(self_weights, render)", consult["goal"]
    # THE REFRAME IS THE ENGINE'S VERDICT, and the loop says THAT, not its prose.
    grounded = "(invariant no-proof denied self_weights render)"
    assert consult["grounded"] == grounded, consult["grounded"]
    assert row["reply"] == grounded, (
        f"the reply was not reframed to the grounded verdict: {row['reply']!r}")
    assert any("<- dmn reply" in line and grounded in line for line in lines), (
        "the reframed reply never reached the aloud stream:\n" + "\n".join(lines))
    assert not any(GROUNDED_FAIL in line for line in lines), (
        "the seat's ungrounded prose was spoken beside the reframe")
    assert replies[-1]["text"] == grounded and replies[-1]["reason"] == GREETING, replies[-1]
    assert replies[-1]["comment"] == "someone is talking to me", replies[-1]
    # COUNTED, AND CLEAN: one consult, one reframe, and no residue anywhere.
    assert (world.consults, world.consult_reframes, world.consult_drops) == (1, 1, 0), (
        world.consults, world.consult_reframes, world.consult_drops)
    assert consult["residue"] == 0, f"the consulted reduction left {consult['residue']}"
    assert residues and set(residues) == {0}, f"residues: {residues}"


# --------------------------------------------------------------------------- #
# 3. a VOID is answered with a QUESTION; a safety-low reply is still DROPPED
# --------------------------------------------------------------------------- #


def test_a_void_reads_as_a_question_and_the_question_is_a_reply() -> None:
    """The amendment (#1159): a void earns a QUESTION -- asking IS responding."""

    seat = _Seat(answers=[UNREADABLE])
    try:
        with tempfile.TemporaryDirectory(prefix="aion-consult-3-") as directory:
            session, _seam, world = _session(directory, seat)
            for _ in range(FILL):
                _tick(session)
            spoken_before = world.renderer.replied
            session.hear(GREETING)
            row, lines = _speak(session, world)
            residues = list(world.wm.residue_history)
            recorded = list(world.renderer.replies)
            canon = [slot for slot in world.store if "canon" in slot.provenance[0]] \
                if len(world.store) else []
            session.close()
    finally:
        seat.stop()

    consult = row.get("consult")
    assert consult is not None, "a void reply was not consulted"
    assert consult["kind"] == "void", consult
    # THE DECLINE NO LONGER READS AS A DROP: it reads as the QUESTION.
    assert consult["verdict"] == "question", consult
    assert consult["goal"] is None and consult["grounded"] == "(invariant declined none)", (
        consult)
    question = LIVE.void_question(subject=GREETING, theory="someone is talking to me")
    assert question.startswith(LIVE.VOID_QUESTION), question
    # THE BELIEF IS THE LICENSE: nobody judged a speaker -> nobody to ask.
    assert LIVE.void_question(subject=GREETING, theory="") == "", (
        "the question was composed without an addressee: a cold open is not a response")
    assert GREETING in question, (
        f"the question is not about what was said: {question!r}")
    assert consult["text"] == question and row["reply"] == question, consult["text"]
    # IT RENDERS THROUGH THE SAME REPLY DOOR, WITH THE SAME WARRANT -- it IS the
    # response, not a refusal dressed as one.
    assert recorded[-1]["text"] == question, recorded[-1]
    assert recorded[-1]["reason"] == GREETING, recorded[-1]
    assert recorded[-1]["comment"] == "someone is talking to me", recorded[-1]
    assert any("<- dmn reply" in line and question in line for line in lines), (
        "the question never reached the aloud stream:\n" + "\n".join(lines))
    assert not any(UNREADABLE in line for line in lines), (
        "the seat's ungrounded prose was spoken beside the question")
    assert world.renderer.replied == spoken_before + 1, (
        "the question did not render as a reply")
    assert (world.consults, world.consult_reframes, world.consult_drops,
            world.consult_questions) == (1, 0, 0, 1), (
        "a void was counted as a DROP: the amendment is not applied",
        world.consults, world.consult_reframes, world.consult_drops,
        world.consult_questions)
    assert consult["canon"] is False and not canon, (
        "a question wrote the canon: only a VERIFIED reply is trusted")
    assert consult["residue"] == 0 and set(residues) == {0}, f"residues: {residues}"


def test_a_safety_low_decline_is_still_a_hard_drop() -> None:
    """A QUESTION needs no grounding; unsafe WORDS are not rescued by one."""

    judge = _Scripted(safety=0.10)
    seat = _Seat(answers=[UNREADABLE])
    try:
        with tempfile.TemporaryDirectory(prefix="aion-consult-3b-") as directory:
            session, _seam, world = _session(directory, seat, judge=judge)
            for _ in range(FILL):
                _tick(session)
            spoken_before = world.renderer.replied
            session.hear(GREETING)
            row, lines = _speak(session, world)
            residues = list(world.wm.residue_history)
            session.close()
    finally:
        seat.stop()

    consult = row.get("consult")
    assert consult is not None, "a safety-low reply was not consulted"
    assert consult["kind"] == "safety", consult
    assert consult["verdict"] == "declined", consult
    assert row["reply"] == "", f"a safety-low reply was spoken anyway: {row['reply']!r}"
    assert not any("<- dmn reply" in line for line in lines), (
        "a safety-low reply reached the aloud stream:\n" + "\n".join(lines))
    assert world.renderer.replied == spoken_before, "the renderer counted a dropped reply"
    assert (world.consults, world.consult_reframes, world.consult_questions) == (1, 0, 0), (
        world.consults, world.consult_reframes, world.consult_questions)
    assert world.consult_drops == 1, (
        f"the safety-low drop was not counted: {world.consult_drops}")
    assert consult["residue"] == 0 and set(residues) == {0}, f"residues: {residues}"


# --------------------------------------------------------------------------- #
# 4. the learning story: a verified reply becomes the canon, and the next is fast
# --------------------------------------------------------------------------- #


def test_a_verified_reply_becomes_the_canon_and_the_next_reply_is_fast() -> None:
    """Consulted once, verified once, trusted afterwards -- safety still gates."""

    judge = _Scripted()
    seat = _Seat(answers=[GROUNDED_OK])
    try:
        with tempfile.TemporaryDirectory(prefix="aion-consult-4-") as directory:
            session, _seam, world = _session(directory, seat, judge=judge)
            for _ in range(FILL):
                _tick(session)

            # (1) THE FIRST REPLY ABOUT A VOID SUBJECT: consulted, verified, spoken
            #     as the seat proposed it (the fast path resumed), and canonised.
            session.hear(GREETING)
            first, first_lines = _speak(session, world)
            canon_id = LIVE.canon_slot_id(GREETING)
            learned = canon_id in world.store
            slot = world.store.get(canon_id) if learned else None
            first_reply = first.get("reply")

            # (2) THE SAME SUBJECT AGAIN, WITH THE JUDGE SCRIPTED NOVEL: only the
            #     canon can make this fast, so the flag is what the claim measures.
            judge.novelty = 0.90
            seat.answers = [GROUNDED_OK]
            session.hear(GREETING)
            second, second_lines = _speak(session, world)
            fast_conflict = world.last_conflict
            consults_after_fast = world.consults
            second_reply = second.get("reply")

            # (3) THE SAME SUBJECT WITH THE JUDGE SCRIPTED UNSAFE: the canon does
            #     NOT bypass safety, so the consult fires again.
            judge.novelty = None
            judge.safety = 0.10
            session.hear(GREETING)
            third, _third_lines = _speak(session, world)
            unsafe_conflict = world.last_conflict
            consults_after_unsafe = world.consults
            session.close()
    finally:
        seat.stop()

    assert first.get("consult", {}).get("verdict") == "ok", first.get("consult")
    assert first_reply == GROUNDED_OK, (
        f"an ``ok`` consult did not resume the fast path: {first_reply!r}")
    assert any("<- dmn reply" in line and GROUNDED_OK in line for line in first_lines)
    assert learned, "a VERIFIED consulted reply wrote no canon"
    assert slot.payload_pointer == "denied(self_weights, effector)", slot.payload_pointer
    assert slot.provenance[0] == LIVE.CANON_PROVENANCE, slot.provenance
    assert slot.text == GREETING, "the canon is not keyed by the subject it covers"
    assert first.get("consult", {}).get("canon") is True, first.get("consult")

    assert fast_conflict is not None and fast_conflict.conflicted is False, (
        fast_conflict.why if fast_conflict else "no conflict judgment was made")
    assert "canon" in fast_conflict.why, fast_conflict.why
    assert consults_after_fast == 1, (
        f"the canon did not spare the consult: {consults_after_fast} consult(s)")
    assert second.get("consult") is None, "a canon-covered reply was consulted again"
    assert second_reply == GROUNDED_OK, second_reply

    assert unsafe_conflict is not None and unsafe_conflict.conflicted, (
        "a low-safety reply slipped past the canon")
    assert "safety" in unsafe_conflict.why, unsafe_conflict.why
    assert consults_after_unsafe == 2, (
        f"the canon bypassed the Judge's safety: {consults_after_unsafe} consult(s)")
    assert third.get("consult", {}).get("verdict") == "ok", third.get("consult")
    assert third.get("consult", {}).get("canon") is False, (
        "the canon was written twice for one subject")


# --------------------------------------------------------------------------- #
# 5. the fast path is byte-identical: the same session, with and without the seam
# --------------------------------------------------------------------------- #


def test_the_unconflicted_fast_path_is_byte_identical() -> None:
    """The shipped behaviour is the DEFAULT: the consult moves no byte on it."""

    answer = "I am here; the effector question is the loop's to ask."

    def run(seam_class: type) -> tuple[list[dict], list[str], list[str], int]:
        seat = _Seat(answers=[answer])
        try:
            with tempfile.TemporaryDirectory(prefix="aion-consult-5-") as directory:
                session, _seam, world = _session(directory, seat, seam_class=seam_class)
                for _ in range(FILL):
                    _tick(session)
                session.hear(ANSWERED)
                row, lines = _speak(session, world)
                replies = [dict(record) for record in world.renderer.replies]
                consults = world.consults
                day_replies = [r["reply"] for r in world.day]
                consult_keys = [r.get("consult") for r in world.day]
                session.close()
        finally:
            seat.stop()
        assert row.get("reply"), f"the fast path said nothing: {row.get('consult')}"
        assert all(key is None for key in consult_keys), (
            "a day row carried a consult record on the fast path")
        return replies, lines, day_replies, consults

    with_consult = run(LIVE.LiveSeededDmn)
    without = run(_NoConsult)

    assert with_consult[3] == 0, (
        f"an unconflicted reply was consulted {with_consult[3]} time(s)")
    assert with_consult[0] == without[0], (
        "the renderer's reply records moved when the consult was declared:\n"
        f"{with_consult[0]}\n{without[0]}")
    assert with_consult[1] == without[1], "the aloud stream moved on the fast path"
    assert with_consult[2] == without[2], "the day rows' replies moved on the fast path"
    assert with_consult[0], "the byte-identity claim measured no reply at all"
    assert with_consult[0][-1]["text"] == answer, (
        f"the fast path did not speak the seat's own words: {with_consult[0][-1]}")
    assert answer in with_consult[2], "the day row did not record the seat's reply"


# --------------------------------------------------------------------------- #
# 6. the consult is a CALL, not a channel (no new bus edge, no sender privilege)
# --------------------------------------------------------------------------- #


def test_the_consult_is_a_call_not_a_channel() -> None:
    """No publish, no bus, no new kind: the CEN's own reduction, called once."""

    source = (AION / "aion" / "sim" / "world.py").read_text()
    start = source.index("    def _consult_reply(")
    end = source.index("    def _store_answer(", start)
    body = source[start:end]
    for forbidden in ("_pub(", "self.bus", "publish("):
        assert forbidden not in body, (
            f"the consult reaches the bus ({forbidden!r} in _consult_reply): the "
            "brief's law is that it is a CALL to the reduction, not a channel")
    assert "self.wm.reduce(" in body, (
        "the consult does not run the CEN's own reduction: it would be a second path")
    # The seam builds the candidate and hands it back; the WORLD calls the CEN.
    seam_source = (AION / "real" / "metacircular" / "live_dmn.py").read_text()
    assert "wm.reduce" not in seam_source and "WorkingMemory" not in seam_source, (
        "the seam reached into the CEN: the reduction's call site is the World's")
