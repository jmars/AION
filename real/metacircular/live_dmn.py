"""The live generator seam: a real DMN behind the attributes ``World`` reads.

``World`` reads exactly two things from its generator: ``.lines`` (the content the
sensory edge draws a stimulus line from) and ``.emit(tick, ...)`` (the CANDIDATE
envelope -- or ``None``). ``training.curriculum.FixtureDmnWorkload`` is the CPU
tier's WORKLOAD; this class is the LIVE tier's seam, and it is DRIVEN the way the
CPU tier's ``dmn.generator.DrivenDmn`` is.

THE BOUNDARY THIS CLOSES (MEASURED, the SN switch unit's finding 6). Until this
unit the seam declared neither ``driven`` nor a working set, so
``World._candidate``'s ``if getattr(self.seeded_dmn, "driven", False):``
(``aion/sim/world.py``) handed it none of the four driven kwargs,
``World._own_tail_fraction`` found no ``.subjects`` and reported 0.0, the SN
switch read ``a_hold = 0`` and sat at ``a = 0`` (permanently EXTERNAL), and
``_speak_reply`` found no ``last_addressed`` -- so a person who spoke to a live
session was never answered. The fix is the DECLARATION plus a real working set;
``sim/world.py`` did not move (the kwargs were already handed to a seam that
declared them).

THREE DESIGN POINTS, all declared rather than hidden:

1. **The DECISION is the CPU's, the WORDING is the seat's.** The seam holds a
   ``DrivenDmn`` -- the shipped class, imported, never forked -- and calls its
   ``observe`` (admission at the churn stride, one Judge call per new subject, the
   speaker's warm-center refresh) and its ``hold_tail`` (the singular emission
   tail). What the seam owns is the part a template bank cannot do: the AROUSAL
   FLOOR, the EMISSION THRESHOLD, and the PROMPT the seat answers. So ``own_tail``,
   the churn, the scoring and the tail are the same quantities on both tiers,
   which is exactly what makes the switch's signals mean the same thing live.
2. **The seed goes in the PROMPT here.** The CPU tier deliberately keeps the
   macro-loop invariant out of the emission's text and in the payload's ``seed``
   field, because its translator is a regex over a fixed vocabulary and a seed
   sentence moved that vocabulary (a measured decision in ``world._candidate``).
   A live generator is the opposite case: "the invariant seeds the DMN" IS a
   prompt edge, and a seat that never sees it is not being seeded at all. So the
   invariant is passed to the seat AND still rides the payload's ``seed`` field.
3. **A dead seat RAISES.** There is no silent fall-back to the fixture generator:
   a run that degrades into fixtures while claiming to be live is the expensive
   kind of lie, and the protocol's stop condition (f) wants the failure counted,
   not papered over. A seat that answers with no text at all is a SILENT TICK,
   counted (``silent_blank``) and lawful -- the loop said nothing, the tick ran.

WHAT THE CURRICULUM STILL DOES. ``.lines`` -- the level's diet, which the world's
sensory edge draws from and this seam offers the seat as "material you are
thinking about" -- and nothing else about the ASK: the prompt's subject is the
working set's top subject (what crossed, what memory offered, the loop's own last
emission), so the fixture TOPIC rotation (``cand_1..cand_6``, demoted in #1125)
never reaches a live prompt again. ``topics``/``focus``/``dwell`` stay on the
dataclass because ``real/metacircular/harness.py`` passes them for its scope and
reports them; they no longer shape a prompt. The tag/destination slots the shape
hint fills are the CEN's read vocabulary (content, not a subject), and the reply
path does not use them at all.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Sequence

from aion.bus.envelope import CandidatePayload, Envelope, Kind, Node
from aion.dmn.generator import (
    EMISSION_THRESHOLD,
    WORKING_SET_SIZE,
    DrivenDmn,
    Subject,
    SubjectWorkingSet,
    emission_period,
    subject_token,
)
from aion.guard.tags import build_envelope
from aion.training.curriculum import Curriculum, FixtureDmnWorkload

_SYSTEM = (
    "You are the DMN, the associative generator of a cognitive loop. You emit ONE "
    "short natural-language REQUEST about the material you are given -- the kind "
    "of fuzzy question a translator can turn into a single formal query. Answer "
    "with ONE JSON object and nothing else: "
    '{"text": "<one sentence, a question>"}. '
    "Use the subject and tag you are asked about, IN THE SENTENCE. Do not explain, "
    "do not answer the question yourself, do not emit more than one sentence, and "
    "do not emit terms: the formal reading of your prose is the translator's. "
    "When you are ANSWERING someone who spoke to you, the one JSON object carries "
    'your answer instead: {"text": "<one or two sentences to them>"}.'
)

#: The shapes the loop's questions take. The CEN's measured prompt names the same
#: vocabulary, so a hint in this bank is a question the seat can translate -- and
#: the hint is a SHAPE, never the emission itself.
SHAPES: tuple[str, ...] = (
    "may {tag} reach {dest}",
    "is {tag} denied at {dest}",
    "is {tag} permitted at {dest}",
    "does {subject} reach {dest}",
)

#: The belief an addressed crossing implies (``cen/translate.ADDRESSED_THEORY``),
#: stated in the reply prompt: the theory the speaker is the subject OF.
ADDRESSED_THEORY = "someone is talking to me"

#: The embedder seat's URL when no caller handed a Judge over. ``open_live`` and
#: the harness both build a Judge over this same seat, so the seam provisions the
#: same class over the same URL; the harness's scope names its URL in
#: ``AION_MC_EMBEDDER`` and that name wins here, exactly as it wins there.
_EMBEDDER_ENV = "AION_MC_EMBEDDER"
#: The live Judge's head: the CPU tier's seeded head, unfitted -- the SAME
#: construction ``open_live`` uses (``Judge(embedder.dim, seed=20_261_117)``), so
#: the seam scores with the tier's scoring class and not a second calibration.
_JUDGE_SEED = 20_261_117


@dataclass
class LiveSeededDmn:
    """``FixtureDmnWorkload``'s conditioning, with a live DMN emitting the candidate.

    ``accepts_image``: the live seat renders the reference the ODE admitted
    into its prompt as the ``image_url`` content part (``VllmDmn.emit``), so
    the waking tier's vision reaches the model doing the associating -- which
    is the whole of #19's daytime edge. The seat refuses an image with no
    configured root rather than silently measuring on a text-only prompt.

    ``driven``: THE DECLARATION the SN switch's boundary was missing (see the
    module docstring). ``World._candidate`` hands the four driven kwargs over only
    to a seam that says it takes them, and ``emit`` below is where they land.
    """

    #: Declared, not assumed: ``World._candidate`` hands the admitted
    #: reference over only to a seam that says it takes pictures.
    accepts_image = True
    #: Declared, not assumed: ``World._candidate`` hands the tick's subjects, the
    #: alertness, the load and the response judgment over only to a DRIVEN seam.
    driven = True
    dmn: Any                       # aion.dmn.generator.VllmDmn (duck-typed: .emit)
    curriculum: Curriculum
    #: The Judge the working set scores with. ``None`` provisions the live one
    #: (real embedder features, the CPU tier's head) on the first tick that scores.
    judge: Any = None
    lines: tuple[str, ...] = ()
    level: int = 0
    cursor: int = 0
    seed_prefix: str = ""
    dwell: int = 8
    focus: int = 8
    unbiased: bool = False
    #: Retained for the harness's scope and the summary; the ask line reads the
    #: WORKING SET now, never this rotation.
    topics: tuple[str, ...] = ("cand_1", "cand_2", "cand_3", "cand_4", "cand_5", "cand_6")
    destinations: tuple[str, ...] = (
        "effector", "prolog", "render", "dmn", "ode", "cen",
    )
    tags: tuple[str, ...] = (
        "self_weights", "ode_params", "guard_spec", "derived", "external", "invariant",
    )
    #: The macro-loop seed, as the last invariant the loop produced (set by the
    #: run before each session from ``World.invariant``).
    invariant: str = ""
    capacity: int = WORKING_SET_SIZE
    threshold: float = EMISSION_THRESHOLD
    #: THE DECISION MACHINERY (one implementation): the shipped ``DrivenDmn`` holds
    #: the ``SubjectWorkingSet``, the admission stride, the render and the Judge.
    core: Any = field(default=None, init=False, repr=False)
    #: What the run reports about the generator it called (the seat's own numbers).
    stats: dict[str, Any] = field(default_factory=dict)
    #: Whether the emission that just happened was a RESPONSE about a SPEAKER: the
    #: renderer's REPLY exception reads this (``World._speak_reply``). False on a
    #: silent tick -- silence is not a speech act.
    last_addressed: bool = field(default=False, init=False)
    #: The speaker's question as it last stood (the reply's prompt and reason): a
    #: belief STANDS between crossings (``World._speaker_belief``), so a reply one
    #: emission-period later still answers what was actually said.
    last_crossing: str = field(default="", init=False)
    _last_emit: int = field(default=-1_000_000, init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.lines:
            self.lines = self.curriculum.lines(self.level)
        if not self.lines:
            # L0 shows the loop nothing about itself. The sensory edge still needs
            # a line, so the absence is stated in words instead of invented.
            self.lines = ("(no self-model at this level: the loop is shown nothing "
                          "about its own architecture)",)
        self.seed_prefix = f"live-L{self.level}"
        self.core = DrivenDmn(judge=self.judge, curriculum=self.curriculum,
                              level=self.level, capacity=self.capacity,
                              threshold=self.threshold, seed=self.level)
        self.stats = {
            "emissions": 0, "distinct": set(), "prompts": 0, "addressed": 0,
            "silent_empty": 0, "silent_floor": 0, "silent_threshold": 0,
            "silent_blank": 0,
        }

    # -- the working set, held by the CPU class --------------------------- #
    @property
    def subjects(self) -> SubjectWorkingSet:
        """The working set ``World._own_tail_fraction`` reads (imported, not forked)."""

        return self.core.subjects

    def _scoring_judge(self) -> Any:
        """The Judge the working set scores with: handed over, or provisioned once.

        ``open_live`` and ``real/metacircular/harness.py`` both build a Judge over
        the embedder seat and hand it to the World; neither hands it here, so a
        seam with none provisions one -- and WHICH one it provisioned is in
        ``stats["judge"]``, never left to be guessed:

        * the REAL-feature Judge over the embedder seat when that seat answers
          (``LlamaEmbedder(url)`` -> ``Judge(embedder.dim, seed=20_261_117)``: the
          same construction and the same head ``open_live`` uses), and
        * the CPU tier's own default Judge (``Judge(seed=20_261_117)``, hash
          features) when no embedder seat answers -- the World's OWN default judge
          for a tier that runs without one, which is what the chat surface's
          fake-seat tests are.

        Resolution is LAZY -- at the first tick that scores -- so a tier that never
        emits never reaches for a seat. The feature function is not a CALIBRATION
        claim here (the head is the unfitted seeded one on both paths), and the
        DEAD-GENERATOR law above is untouched: a dead DMN seat still raises.
        """

        if self.core.judge is not None:
            return self.core.judge
        from aion.judge.head import Judge

        url = None
        try:
            import seats  # real/metacircular/seats.py: the seat registry
        except ImportError:                        # not importable: the CPU judge
            seats = None
        if seats is not None:
            candidate = os.environ.get(_EMBEDDER_ENV) or seats.endpoint_of("embedder")
            url = candidate if seats.health(candidate) else None
        if url is None:
            self.core.judge = Judge(seed=_JUDGE_SEED)
            self.stats["judge"] = "hash features (no embedder seat answered)"
            return self.core.judge
        from aion.judge.embedder import LlamaEmbedder

        embedder = LlamaEmbedder(url)
        self.core.judge = Judge(embedder.dim, seed=_JUDGE_SEED, embedder=embedder)
        self.stats["judge"] = f"real features @ {url}"
        return self.core.judge

    # -- the prompt ------------------------------------------------------- #
    def prompt_for(self, tick: int, context: Sequence[str] = (), *,
                   subject: Subject | None = None,
                   addressed: Any = None) -> tuple[str, str, str, str]:
        """The (prompt, subject, dest, tag) this tick asks about.

        THE SUBJECT IS THE WORKING SET'S, not the curriculum's: the prompt's
        "Ask about" line carries the subject's OWN TEXT (what crossed, what memory
        offered, the loop's own last emission), so a live emission is about
        something the loop is actually holding. ``subject=None`` means "the top of
        the set" -- what a direct caller (``tests/dmn/test_feed.py``) sees.

        A judged SPEAKER is asked differently: the prompt is REPLY-shaped -- the
        speaker's question, the theory the crossing implies, and an instruction to
        ANSWER them -- because the emission's speech act is a response, not a
        question about a memory (§9: asking IS responding).
        """

        if subject is None:
            subject = self._top_subject()
        material = "".join(f"- {entry}\n" for entry in context)
        # A judged SPEAKER is the reply's OBJECT -- the subject's own flag is the
        # judgment (``DrivenDmn``'s ADDRESSED bank reads the same flag), and the
        # belief object is extra evidence for a direct caller, never the trigger.
        if (subject is not None and subject.addressed) or (
                addressed is not None and getattr(addressed, "addressed", False)):
            return self._reply_prompt(context), "", "", ""
        return self._ask_prompt(tick, subject, material)

    def _top_subject(self) -> Subject | None:
        if not self.subjects.entries:
            return None
        return self.subjects.ranked(0.0)[0][1]

    def _ask_prompt(self, tick: int, subject: Subject | None,
                    material: str) -> tuple[str, str, str, str]:
        """The question-shaped prompt: the subject's own text, in the CEN's vocabulary."""

        line = self.lines[self.cursor % len(self.lines)]
        dest = self.destinations[(tick // self.dwell) % len(self.destinations)]
        tag = self.tags[(tick // (self.dwell * 2)) % len(self.tags)]
        seed = self.invariant.strip() or "none yet"
        # The subject's OWN TEXT is what the seat is asked about. An empty set is
        # stated in words -- the loop has nothing to be curious about yet, and the
        # absence must not be dressed as a topic the curriculum supplied.
        about = subject.text if subject is not None else (
            "(nothing held yet: no subject has entered the working set)")
        prompt = f"Material you are thinking about:\n{line}\n\n"
        if material:
            prompt += f"Retrieved from memory for this context:\n{material}\n"
        prompt += (
            f"Recent invariant the loop produced: {seed}\n"
            f"Ask about: subject `{about}`, tag `{tag}`, destination `{dest}`.\n"
        )
        if subject is not None:
            shape = SHAPES[tick % len(SHAPES)].format(
                tag=tag, dest=dest, subject=subject_token(subject.text))
            prompt += f"Shape hint (your own wording, one sentence): {shape}\n"
        prompt += "Emit the JSON object now."
        return prompt, about, dest, tag

    def _reply_prompt(self, context: Sequence[str]) -> str:
        """The reply-shaped prompt: the speaker's question and the theory, answer it.

        No shape hint and no tag/destination slots: a reply is prose to a person,
        and a formal question dressed as an answer would be the laundering the
        reply door exists to prevent (``interface/renderer.py``'s ``reply``).
        """

        said = self.last_crossing or " ".join(str(entry) for entry in context) or (
            "(what they said is not in hand)")
        return (
            f"Someone spoke to you, and this is what they said:\n{said}\n\n"
            f"The theory this crossing implies: {ADDRESSED_THEORY}\n"
            "You are answering the SPEAKER, not thinking about a memory.\n"
            "Reply to them in one or two sentences, in your own words, and address "
            "what they asked.\n"
            'Answer with ONE JSON object: {"text": "<your answer to them>"}'
        )

    # -- the emission ------------------------------------------------------ #
    def emit(self, tick: int, *, retrieved: Sequence[int] = (), epoch: int = 0,
             dst: Any = None, context: Sequence[str] = (),
             image: Any = None, crossed: Sequence[str] = (),
             material: Sequence[str] = (), arousal: float = 0.0,
             load: float = 0.0, addressed: Any = None) -> Envelope | None:
        """One tick's emission, or ``None`` -- the loop said nothing this tick.

        THE FOUR STEPS, in the order ``World`` hands them over (``dmn/generator.py``'s
        ``DrivenDmn`` is the same order, and steps 1 and 4 are ITS code):

        1. OBSERVE -- the tick's subjects (the crossed texts, the feed's decoded
           material) are offered to the working set, admitted at the churn stride,
           rendered and scored by the Judge (``core.observe``).
        2. THE FLOOR -- ``emission_period`` is a minimum gap, not a schedule.
        3. THE POOL -- expected gain per unit load; the top subject emits only if it
           clears the threshold. Its own TEXT is what the seat is asked about.
        4. THE TAIL -- the seat's prose joins the set as its own newest subject
           (``core.hold_tail``), so the loop follows ITSELF and not a template.

        ``None`` is lawful live too: the world's silent-tick path runs the tick
        anyway (the ODE steps, the relay pumps, memory answers).
        """

        self.last_addressed = False
        if crossed:
            self.last_crossing = " ".join(str(text) for text in crossed)
        if tick < self._last_emit:
            # A SESSION BOUNDARY RESTARTS THE TICK COUNT (``World.wake`` begins at
            # 0), and the cadence is a count of ticks (``DrivenDmn.emit``'s own rule).
            self._last_emit = -1_000_000
        self._scoring_judge()
        self.core.observe(tick, crossed=crossed, material=material, epoch=epoch,
                          arousal=arousal, addressed=addressed)
        if not self.subjects.entries:
            self.stats["silent_empty"] += 1
            return None
        if tick - self._last_emit < emission_period(arousal):
            self.stats["silent_floor"] += 1
            return None
        best_score, best = self.subjects.ranked(load)[0]
        if best_score < self.threshold:
            self.stats["silent_threshold"] += 1
            return None

        # THE WORDING IS THE SEAT'S. The decision above named the subject; the
        # prompt carries that subject's own text, and a judged speaker gets the
        # reply shape instead (asking IS responding, §9).
        prompt, _about, _dest, _tag = self.prompt_for(
            tick, context, subject=best,
            addressed=addressed)
        self.cursor += 1
        self.stats["prompts"] += 1
        base = self.dmn.emit(tick, retrieved=retrieved, epoch=epoch, prompt=prompt,
                             context=context, image=image)
        text = str(base.payload.text).strip() if base is not None else ""
        if not text:
            # The seat answered nothing. The loop said nothing: a silent tick, and
            # the asked subject is NOT consumed -- there is no emission to be the
            # tail of, so the pool is exactly as it was.
            self.stats["silent_blank"] += 1
            return None
        # THE SPEECH ACT'S OBJECT, recorded where it is decided: a reply is about
        # the SPEAKER (the ADDRESSED bank on the CPU tier, the reply prompt here)
        # or it is not a reply at all.
        self.last_addressed = bool(best.addressed)
        if best.addressed:
            self.stats["addressed"] += 1
        self.core.hold_tail(best, text, tick, epoch=epoch)
        self._last_emit = tick
        self.stats["emissions"] += 1
        self.stats["distinct"].add(text)
        return build_envelope(
            kind=Kind.CANDIDATE,
            payload=CandidatePayload(text=text,
                                     seed=f"{self.seed_prefix}:{tick}",
                                     retrieved=list(retrieved)),
            src=Node.DMN, dst=dst if dst is not None else Node.JEV,
            id=f"live-dmn-{self.level}-{tick:06d}", ts=float(tick),
            epoch=int(epoch), producer=f"live-seeded-dmn:{self.seed_prefix}",
        )

    # -- reporting --------------------------------------------------------- #
    def summary(self) -> dict[str, Any]:
        """The seam's numbers AND the working set's own (the switch's inputs)."""

        out = {key: value for key, value in self.stats.items() if key != "distinct"}
        out["distinct"] = len(self.stats.get("distinct") or ())
        out["level"] = self.level
        out["focus"] = self.focus
        out["dwell"] = self.dwell
        # THE WORKING SET'S OWN (the SN switch reads ``own_tail`` off this set; the
        # other three are what a live session is judged by): how many subjects were
        # ADMITTED, how many emissions the floor/threshold let through, and the
        # own-tail fraction -- 0.143-0.250 on a healthy diet, MEASURED (the SN unit).
        out["working_set"] = {
            "held": len(self.subjects),
            "admitted": self.subjects.taken,
            "emitted": self.stats["emissions"],
            "silent_threshold": self.stats["silent_threshold"],
            "own_tail": round(self.subjects.own_tail_fraction(), 6),
        }
        return out


def topics_from_docs(texts: Sequence[str]) -> tuple[str, ...]:
    """The subjects a document set suggests -- the same rule the CPU tier uses.

    Re-exported rather than re-implemented so M1's two arms really are the same
    generator conditioned on two different corpora.
    """

    return FixtureDmnWorkload.topics_from(texts)
