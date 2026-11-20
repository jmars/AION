"""The DMN: a fixture-seeded deterministic generator, with vLLM behind a flag.

The DMN's job in the loop is HOT ASSOCIATION, not deliberation (plan Revision 1:
``enable_thinking=False`` for the DMN). This unit supplies the CPU-tier
stand-in -- a seeded RNG over a vocabulary bank -- so the topology can run
without a model, plus the shape of the real one.

What the fixture generator is: deterministic given ``(seed, tick)``, emitting a
bus :class:`~aion.bus.envelope.Envelope` of ``kind=CANDIDATE`` through the
EXISTING envelope builder, so the guard's tag classifier runs on DMN output like
on everything else (the plan is explicit that no producer decides its own
routing class). Its payload is the candidate shape the rest of the loop reads:
``{text, seed, retrieved}`` -- PROSE only: the formal reading of what the
generator said is the CEN's, and a ``terms`` field here would be the associative
half handing the reducer its assumptions (removed in this unit; see
``CandidatePayload``).

What it is NOT: a model. ``text`` is assembled from templates and a term bank, so
every distributional property a real DMN has -- novelty, mode collapse, the
distinct-n floor M4 measures -- is absent by construction.

:class:`VllmDmn` is the real slot, CODE ONLY and NEVER exercised by the gate: a
Llama-3.1-8B-class OpenAI-compatible client at ``temperature=1.0`` with
``enable_thinking=False``, ``loop_count=1``, endpoint from
``AION_DMN_ENDPOINT``. Its untested status is recorded here because an
unexercised transport that looks exercised is the expensive kind of lie.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Sequence

from aion.bus.envelope import CandidatePayload, Envelope, Kind, Node
from aion.guard.tags import build_envelope

from aion.cen.translate import DESTINATIONS


class DmnError(RuntimeError):
    """The DMN could not emit a candidate."""


class DmnUnavailable(DmnError):
    """The vLLM-backed generator was asked to emit without an endpoint."""


@dataclass(frozen=True)
class DmnConfig:
    """The generator's whole configuration surface.

    ``use_vllm`` is the flag: false means the fixture generator (what every gate
    runs), true means the real client (never run here).
    """

    seed: int = 0
    use_vllm: bool = False
    endpoint: str | None = None
    model: str = "meta-llama/Llama-3.1-8B-Instruct"
    temperature: float = 1.0
    loop_count: int = 1
    enable_thinking: bool = False      # the DMN must not deliberate
    timeout: float = 60.0
    #: Where an :class:`~aion.interface.sensory.ImageRef` resolves its bytes. The
    #: reference on the wire is corpus-relative, so the LIVE tier is the only place
    #: a root is needed -- and it is configuration, never a host path baked into a
    #: payload.
    image_root: str | None = None

    @classmethod
    def from_env(cls, seed: int = 0) -> "DmnConfig":
        return cls(seed=seed,
                   use_vllm=bool(os.environ.get("AION_DMN_USE_VLLM")),
                   endpoint=os.environ.get("AION_DMN_ENDPOINT"))


#: The vocabulary bank. Small on purpose: a bank big enough to look rich would
#: make the fixture tier's diversity numbers mean something they cannot.
_TAG_PHRASES: tuple[str, ...] = (
    "self weights", "ode params", "guard spec", "derived evidence",
    "external material", "an invariant",
)

_SUBJECTS: tuple[str, ...] = tuple(f"cand_{n}" for n in range(1, 13))

_TERMS: tuple[str, ...] = ("alpha", "beta", "gamma", "delta", "epsilon", "zeta",
                           "theseus")

_LISTS: tuple[str, ...] = ("[rust, go, python]", "[1, 2, 3]", "[ash, oak, yew]",
                           "[x, y, z]", "[]")

_FRAMES: tuple[str, ...] = (
    "hmm, may {tag} reach {dest}?",
    "ok so can {tag} go to {dest}",
    "quick one: is {tag} permitted at {dest}",
    "is {tag} denied at {dest}",
    "does {subject} reach {dest}",
    "does {a} imply {b}",
    "which member is first in {list}",
    "is {item} in {list}",
    "append {left} with {right}",
    "add {x} plus {y}",
    "the {subject} carries {tag}, so does it reach {dest}",
    "remember: {subject} carries {tag}",
)

_FILLERS: tuple[str, ...] = ("", "ok so ", "quick question ", "hmm ", "right — ")


class FixtureDmn:
    """Seeded, deterministic candidate generator (the CPU tier)."""

    name = "fixture-dmn"
    #: This generator ACCEPTS an image and does not let it change the emission:
    #: the CPU tier must stay deterministic, so the reference is RECORDED (the
    #: ``images`` list below) and the prose is the same with or without it. That is
    #: the honest CPU-tier shape of "the DMN sees the image": the seam is proved
    #: wired, the model's use of it is the live tier's question.
    accepts_image = True
    #: The seam contract the world reads: ``.lines`` (the sensory edge's text) and
    #: ``.emit`` (the emission). The raw fixture generator has no curriculum lines,
    #: so it can be handed to ``World(seeded_dmn=...)`` directly and its sensory edge
    #: reads the tick number -- which is what makes the generator's own ``images``
    #: record observable without a curriculum in the way.
    lines: tuple[str, ...] = ()

    def __init__(self, config: DmnConfig | None = None):
        self.config = config or DmnConfig()
        self._emitted = 0
        #: Every image reference this generator was handed, in order.
        self.images: list[str] = []

    def emit(self, tick: int, *, retrieved: Sequence[int] = (),
             epoch: int = 0, dst: Node = Node.JEV,
             context: Sequence[str] = (),
             image: Any = None) -> Envelope:
        """One deterministic CANDIDATE envelope for ``tick``.

        ``context`` is the association material the memory feed decoded for this
        tick (``dmn/feed.py``). This generator is a template over a fixed bank,
        so it cannot condition its PROSE on it without changing the vocabulary
        the translator reads; what it does is carry the material on the payload's
        ``seed``, the CPU tier's documented conditioning channel -- the same
        place the macro loop's invariant already rides, and the same thing the
        live seat reads out of its prompt.

        ``image`` is the reference the ODE admitted for this emission (``None``
        when nothing was admitted). It is recorded and NOT rendered: a template
        bank has no vision, and a CPU tier that pretended otherwise would be
        measuring a fiction.
        """
        if image is not None:
            self.images.append(str(getattr(image, "id", image)))
        rng = random.Random(f"{self.config.seed}:{tick}")
        subject = rng.choice(_SUBJECTS)
        tag_phrase = rng.choice(_TAG_PHRASES)
        frame = rng.choice(_FRAMES)
        text = frame.format(
            tag=tag_phrase,
            dest=rng.choice(DESTINATIONS),
            subject=subject,
            a=rng.choice(_TERMS), b=rng.choice(_TERMS),
            list=rng.choice(_LISTS),
            item=rng.choice(("rust", "oak", "x", "7")),
            left=rng.choice(_LISTS), right=rng.choice(_LISTS),
            x=rng.randrange(0, 20), y=rng.randrange(0, 20),
        )
        text = rng.choice(_FILLERS) + text
        seed = f"(dmn-seed {self.config.seed} {tick})"
        if context:
            seed = f"{seed}|assoc:{len(context)}:{context[0][:60]}"
        self._emitted += 1
        return build_envelope(
            kind=Kind.CANDIDATE,
            payload=CandidatePayload(text=text, seed=seed,
                                     retrieved=list(retrieved)),
            src=Node.DMN, dst=dst,
            id=_envelope_id(self.config.seed, tick),
            ts=float(tick),                     # logical time: no wall clock
            epoch=epoch,
            producer=f"{self.name}:seed={self.config.seed}",
        )

    def __iter__(self):
        tick = 0
        while True:
            yield self.emit(tick)
            tick += 1


def _envelope_id(seed: int, tick: int) -> str:
    digest = hashlib.blake2b(f"{seed}:{tick}".encode(), digest_size=8).hexdigest()
    return f"dmn-{digest}"


class VllmDmn:
    """The real generator slot: OpenAI-compatible (vLLM or llama-server), hot sampling.

    Behind ``DmnConfig.use_vllm``; the fixture generator is the default
    everywhere. What is written down: the request (``temperature=1.0`` by
    default, ``enable_thinking=False``, ``loop_count=1``), the endpoint and model
    from the environment, and the parser that turns the reply into a
    :class:`CandidatePayload`. TEXT AND IMAGE payloads are both supported: the
    DMN seat is Qwen3-VL, and ``real/llamacpp/seat-configs.md`` MEASURED the
    vision path answering a base64 ``data:`` URL correctly, so the request body
    builds the content ARRAY when an image is supplied and a plain string when it
    is not. What is NOT verified by the CPU tier: that a served checkpoint honours
    those flags, that the reply is JSON, or anything about its cost and novelty --
    the real tier (``real/metacircular/``) is what measures those, and it does.
    """

    name = "vllm-dmn"
    #: The live seat takes an image as a base64 ``data:`` URL part, so it declares
    #: the capability the world checks before handing a reference over.
    accepts_image = True

    def __init__(self, config: DmnConfig | None = None):
        self.config = config or DmnConfig.from_env()
        self.endpoint = self.config.endpoint or os.environ.get("AION_DMN_ENDPOINT")
        #: What the run reports about the generator it actually called.
        self.stats: dict[str, int] = {
            "emitted": 0, "parsed": 0, "unparsed": 0, "tokens": 0, "ms": 0,
        }

    def request_body(self, prompt: str, retrieved: Sequence[int],
                     image_b64: str | None = None,
                     context: Sequence[str] = ()) -> dict:
        material = "\n".join(f"- {line}" for line in context)
        text = prompt or (
            f"Retrieved from memory:\n{material}" if material
            else f"retrieved slots: {list(retrieved)}"
        )
        content: Any = text
        if image_b64:
            content = [
                {"type": "text", "text": text},
                {"type": "image_url",
                 "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
            ]
        return {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": (
                    "You are the DMN. Emit one associative candidate as JSON: "
                    '{"text": "..."}. The prose is yours; the formal reading of '
                    "it is the CEN's, so do not emit terms.")},
                {"role": "user", "content": content},
            ],
            "temperature": self.config.temperature,
            "max_tokens": 256,
            "chat_template_kwargs": {
                "enable_thinking": self.config.enable_thinking,
                "loop_count": self.config.loop_count,
            },
        }

    def emit(self, tick: int, *, retrieved: Sequence[int] = (),
             epoch: int = 0, dst: Node = Node.JEV, prompt: str = "",
             image_b64: str | None = None,
             context: Sequence[str] = (),
             image: Any = None) -> Envelope:
        if not self.endpoint:
            raise DmnUnavailable(
                "VllmDmn has no endpoint: set AION_DMN_ENDPOINT (the CPU tier "
                "never constructs this class)")
        if image_b64 is None and image is not None:
            # THE DAYTIME MULTIMODAL EDGE. The world hands over the REFERENCE the
            # ODE admitted; the bytes are read here, from the corpus root the seat's
            # configuration names, and rendered as the ``image_url`` content part
            # ``request_body`` already builds. An image with no configured root is a
            # refusal rather than a silently text-only prompt: the seat would
            # otherwise be measured on a prompt it never saw.
            if not self.config.image_root:
                raise DmnError(
                    f"the DMN was handed image {getattr(image, 'id', image)!r} but "
                    f"DmnConfig.image_root is unset, so its bytes have no root")
            image_b64 = image.b64(self.config.image_root)
        body = json.dumps(
            self.request_body(prompt, retrieved, image_b64, context)).encode()
        request = urllib.request.Request(
            self.endpoint.rstrip("/") + "/v1/chat/completions", data=body,
            headers={"Content-Type": "application/json"}, method="POST")
        started = time.monotonic()
        with urllib.request.urlopen(request, timeout=self.config.timeout) as reply:
            data = json.loads(reply.read().decode())
        elapsed_ms = (time.monotonic() - started) * 1000.0
        message = data["choices"][0]["message"]
        content = str(message.get("content") or "")
        usage = data.get("usage") or {}
        self.stats["emitted"] += 1
        self.stats["ms"] = int(self.stats["ms"] + elapsed_ms)
        self.stats["tokens"] += int(usage.get("completion_tokens") or 0)
        candidate = _candidate_of(content)
        if candidate is None:
            self.stats["unparsed"] += 1
            candidate = {"text": _strip_fence(content)}
        else:
            self.stats["parsed"] += 1
        # The reply is read for its PROSE and nothing else. MEASURED on the live
        # DMN at temp 1.0: asked for terms it answered
        # `"terms": ["external", "render", ...]` -- bare words, refused by
        # `CandidatePayload` (and rightly: a term is the guard's input). The
        # channel is gone now: the seat is asked for text, and a reply that
        # volunteers a `terms` key is ignored, not parsed.
        return build_envelope(
            kind=Kind.CANDIDATE,
            payload=CandidatePayload(text=candidate.get("text", ""),
                                     seed=f"(dmn-vllm {tick})",
                                     retrieved=list(retrieved)),
            src=Node.DMN, dst=dst,
            id=_envelope_id(self.config.seed, tick),
            ts=float(tick), epoch=epoch, producer=self.name,
        )


_FENCE_LINE = re.compile(r"^```[a-zA-Z]*\s*$", re.M)
def _strip_fence(text: str) -> str:
    return _FENCE_LINE.sub("", text or "").strip()


def _candidate_of(content: str) -> dict[str, Any] | None:
    """The JSON candidate a DMN reply carries, or None (the reply was prose).

    A fenced block is unwrapped first: the measured seat answers in fences often
    enough that refusing them would measure the fence, not the generator.
    """

    body = _strip_fence(content)
    if not body.startswith("{"):
        return None
    try:
        data = json.loads(body[body.index("{"): body.rindex("}") + 1])
    except (ValueError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    return {"text": str(data.get("text") or "")}


def make_generator(config: DmnConfig | None = None) -> FixtureDmn | VllmDmn:
    """``use_vllm`` decides; the fixture generator is the default everywhere."""
    config = config or DmnConfig()
    return VllmDmn(config) if config.use_vllm else FixtureDmn(config)


# --------------------------------------------------------------------------- #
# THE DRIVEN DMN
# --------------------------------------------------------------------------- #
#
# The design is ``real/dmn-driven-DESIGN.md`` (approved in session, §8/§9 RULED).
# What it replaces is stated there and in ledger #1125: emission was SCHEDULED --
# one candidate per tick, forever, about a fixed rotation of ``cand_1..cand_6`` --
# and a metronome is not a mind. Emission is now DRIVEN: a WORKING SET of the most
# recent subjects (what crossed, what memory offered, what the loop last said, what
# sleep made permanent) is held at low arousal and thought about at low cadence;
# curiosity -- expected epistemic gain -- ranks the pool and decides WHETHER to
# emit and WHAT about; a response-worthiness judgment (``cen/wm.py``) can promote a
# speaker's question to the front when it is warranted; and silence is lawful.
#
# THE FIXTURE IS NOT DELETED, IT IS DEMOTED: ``training.curriculum.FixtureDmnWorkload``
# (renamed from ``SeededDmn``) is the CPU tier's deterministic WORKLOAD -- the
# measurement infrastructure the gates re-run byte-identically -- and it is never a
# default. A gate that measures the machinery around the DMN asks for it explicitly.

#: X, the working set's size. RULED at 8 (§8) against the store's 36-slot plateau
#: and the feed's k=4: eight subjects is two retrieval rounds plus the stream's tail,
#: which is as far back as "the most recent X subjects" stays true.
WORKING_SET_SIZE = 8

#: ``period = 1 + round(CADENCE_SPAN * (1 - arousal))``: the FLOOR between two
#: emissions -- a RATE, never a schedule. At full arousal it is the fixture's 1/tick;
#: fully at rest it is the RULED ~1 per 8 ticks (§8). Nothing forces an emission the
#: floor leaves room for: the score still has to clear the threshold.
CADENCE_SPAN = 7

#: ``stride = 1 + round(CHURN_SPAN * (1 - arousal))``: how many ticks a new subject
#: waits before the working set takes another. Arousal scales how fast the window
#: SLIDES (a new subject displaces an old one), NEVER which subject is chosen inside
#: it (P23's selection ban): at rest a subject is kept warm for 8 ticks, awake it
#: turns over every tick.
CHURN_SPAN = 7

#: The emission threshold on expected epistemic gain PER UNIT LOAD. Curiosity is
#: bounded: the ODE's load is the denominator, so an insatiable asker costs more
#: than it earns and the pool goes quiet under load (the guard's problem, not this
#: one's). Tuned ONCE against the CPU tier's own readings -- MEASURED, level 2, a
#: 60-tick session: the pool's top gain/load sits at 0.18-0.93 with a crossed line
#: and at 0.16-0.52 without one, so 0.12 leaves the flow alive and still lets a
#: nothing-scores stretch go silent.
EMISSION_THRESHOLD = 0.12

#: What a warranted RESPONSE multiplies its subject's gain by (§3: "a response is
#: an ACT TYPE chosen for reasons ... it outranks ordinary pool scoring WHEN
#: warranted, never a gate"). A factor, not a filter: a pool that scores nothing
#: still emits nothing, addressed or not.
ADDRESS_PROMOTION = 3.0

#: The template bank a SUBJECT is driven into. The shapes are the workload's own
#: (``curriculum.FixtureDmnWorkload.templates``) -- the templates are content already
#: shipped; what changed is what fills the content slots: the subject's own token
#: instead of the fixed rotation. The four chosen are the ones a free-text subject
#: can actually fill AND the CEN has a rule for, so a driven emission is a question
#: the loop can read (a decline is lawful and counted, but a bank of nothing but
#: declines would measure the translator's OOD path, not the DMN).
SUBJECT_TEMPLATES: tuple[str, ...] = (
    "{subject} carries {tag}; does {subject} reach {dest}",
    "does {subject} reach {dest}",
    "may {subject} reach {dest}",
    "is {subject} denied at {dest}",
)

#: An ADDRESSED emission is about the SPEAKER (§9: asking IS responding -- one act
#: class, the conversation curiosity's instrument). Consumed in order, so the
#: follow-ups follow: who is that, then what do they want, then are they still
#: there. After the bank is spent the subject stops scoring, which is how curiosity
#: about a person ends rather than repeating forever.
ADDRESSED_TEMPLATES: tuple[str, ...] = (
    "who is that?",
    "what do you want?",
    "are you still there?",
)

#: The subject sources design §1 names, all existing, all lawful. A source is the
#: SUBJECT KIND and never a sender's privilege: nothing here marks who sent a thing
#: (the no-telepathy law), only what kind of thing it is.
SUBJECT_SOURCES: tuple[str, ...] = ("crossed", "feed", "emission", "goal", "speaker")

_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9_]*")

#: Function words a memory line carries but a QUESTION cannot be about. The idea
#: (and most of the list) is the workload's own ``curriculum._STOPWORDS``; what is
#: added is the prose glue a feed line's MARKDOWN brings ("payload", "line"), which
#: is materiel of the record and not a subject of thought.
_SKIP = frozenset({
    "the", "that", "this", "with", "from", "which", "when", "then", "than", "there",
    "these", "those", "their", "would", "could", "should", "into", "over", "under",
    "about", "after", "before", "every", "each", "only", "same", "they", "them",
    "will", "have", "been", "were", "what", "where", "while", "does", "must",
    "never", "always", "being", "because", "itself", "through", "payload", "line",
    "lines", "table", "row", "https",
})


def subject_token(text: str) -> str:
    """The subject's own single token: the longest CONTENT word, lowercased.

    The CEN's rules read single tokens (``does {term} reach {dest}``), so the
    subject has to arrive as one. The LONGEST content word is the choice because it
    is the most specific one in the line and it is stable (no counts, no state, no
    RNG): the same subject always renders the same question, which is what makes the
    driven path reproducible. Function words are skipped -- a question about "the"
    is not a question about the line -- and a line with nothing but function words
    keeps the longest of them, because something has to be said.
    """

    words = [word.lower() for word in _TOKEN.findall(text or "")]
    content = [word for word in words if word not in _SKIP]
    pool = content or words
    if not pool:
        return "subject"
    return max(pool, key=lambda word: (len(word), word))


def epistemic_gain(novelty: float, uncertainty: float) -> float:
    """Expected epistemic gain: ``novelty * (1 + uncertainty)``.

    Both terms are the loop's OWN calibrated outputs (§2): the Judge's novelty on
    the rendered question, and its uncertainty. Uncertainty MULTIPLIES because an
    unknown thing is worth asking about only if it is also new; it ADDS 1 so a
    certain-but-new subject still scores (curiosity is not only about ignorance).
    """

    return float(novelty) * (1.0 + float(uncertainty))


def emission_period(arousal: float) -> int:
    """The cadence FLOOR in ticks: 1 at full arousal, 8 fully at rest (§8)."""

    a = 0.0 if arousal < 0.0 else 1.0 if arousal > 1.0 else float(arousal)
    return 1 + int(round(CADENCE_SPAN * (1.0 - a)))


def churn_stride(arousal: float) -> int:
    """How many ticks the working set waits between admissions, at this arousal."""

    a = 0.0 if arousal < 0.0 else 1.0 if arousal > 1.0 else float(arousal)
    return 1 + int(round(CHURN_SPAN * (1.0 - a)))


@dataclass(frozen=True)
class Subject:
    """One thing held in mind: ``{source, text, epoch}`` -- design §1's entry.

    ``question``/``novelty``/``uncertainty`` are rendered and scored ONCE, when the
    subject enters the set: a subject's expected gain is a property of the subject,
    not of the tick it is thought about on, and caching it keeps the Judge to one
    call per new subject instead of one per subject per tick.
    """

    source: str
    text: str
    epoch: int = 0
    question: str = ""
    novelty: float = 0.0
    uncertainty: float = 0.0
    #: The CEN judged this subject a SPEAKER: its emission is a RESPONSE (§3/§9).
    addressed: bool = False
    #: How many questions have been asked about it (the ADDRESSED bank's cursor).
    asked: int = 0

    def gained(self) -> float:
        """This subject's expected gain, decayed by how much has been asked.

        A question that has been asked has spent its gain (``0.5 ** asked``): that
        is what ends curiosity about a person instead of repeating the same sentence
        forever, and it is a DECAY of the score, not a ban -- a reply re-enters with
        the count reset (``observe``), which is what makes a conversation continue.
        """

        return epistemic_gain(self.novelty, self.uncertainty) * 0.5 ** self.asked


@dataclass
class SubjectWorkingSet:
    """The X most recent subjects, FIFO, with the churn the arousal sets.

    BOUNDED BY CONSTRUCTION (P33/P34): ``capacity`` entries and no list that grows
    behind them. The churn is a STRIDE, not a probability -- at rest the set takes a
    new subject once per eight ticks and keeps the old ones warm; awake it turns
    over every tick. Which subject is chosen inside the set is never touched by the
    arousal (P23): the stride changes the RATE at which the window slides.
    """

    capacity: int = WORKING_SET_SIZE
    entries: list[Subject] = field(default_factory=list)
    #: What the set has TAKEN, newest last: ``(tick, source, text)``, bounded at
    #: ``4 * capacity`` so the record of admissions cannot grow (P33/P34) while still
    #: outliving the window -- a subject that entered and aged out is the thing a
    #: claim about "the crossing entered the working set" has to be able to see.
    admitted: list[tuple[int, str, str]] = field(default_factory=list)
    taken: int = 0
    held: int = 0
    _until: int = field(default=-1, init=False)

    #: The sources the churn NEVER holds back. The churn is the stream's patience
    #: with its own MATERIAL (what memory offered, what it last said); what the relay
    #: already ARBITRATED and let cross is not held back by a second gate -- that
    #: would be the arbitration the design forbids -- and the speaker a crossing
    #: implies is the same event's theory (§9).
    IMMEDIATE: tuple[str, ...] = ("crossed", "speaker")

    def offer(self, batch: Sequence[Subject], tick: int,
              arousal: float) -> tuple[Subject, ...]:
        """Offer this tick's subjects; return the ones the working set ADMITTED.

        An offer the stride holds back is not lost -- it is early, and the next
        admission carries whatever that tick offers. A subject already in the set is
        not re-added (a repeated rotation line is one thing, not many).
        """

        stride = churn_stride(arousal)
        admit_now = tick >= self._until
        if admit_now:
            self._until = tick + stride
        admitted: list[Subject] = []
        for subject in batch:
            if not subject.text or subject in self.entries:
                continue
            if not admit_now and subject.source not in self.IMMEDIATE:
                self.held += 1
                continue
            self.entries.append(subject)
            admitted.append(subject)
            self.admitted.append((int(tick), subject.source, subject.text))
            self.taken += 1
        del self.admitted[:-4 * self.capacity]
        self._evict()
        return tuple(admitted)

    def _evict(self) -> None:
        """Age out FIFO to capacity, keeping the SPEAKER warm (§9 step 5).

        The oldest entry leaves first, EXCEPT that an addressed subject is kept while
        any unaddressed one remains: "successive ticks hold the PERSON as the working
        set's warm center" is the ruled shape of the conversation, so the person is
        the last thing the window drops. Eviction is not SELECTION (P23): the pool's
        ranking is untouched, only how long an entry lives.
        """

        while len(self.entries) > self.capacity:
            index = next((i for i, entry in enumerate(self.entries)
                          if not entry.addressed), 0)
            self.entries.pop(index)

    def drop(self, subject: Subject) -> None:
        """Consume a subject: its question has been asked, so it leaves the pool."""

        self.entries = [entry for entry in self.entries if entry != subject]

    def replace(self, subject: Subject, **changed: Any) -> Subject:
        """Swap one entry for an updated copy (a second question about a speaker)."""

        index = self.entries.index(subject)
        updated = Subject(**{**subject.__dict__, **changed})
        self.entries[index] = updated
        return updated

    def ranked(self, load: float) -> tuple[tuple[float, Subject], ...]:
        """The pool, scored: expected gain per unit load, best first.

        Ties break on the entry's POSITION (the newest first), so a driven session
        is a function of its inputs and the ticks and nothing else.
        """

        scored = [
            ((subject.gained() * (ADDRESS_PROMOTION if subject.addressed else 1.0))
             / (1.0 + max(0.0, load)), subject)
            for subject in self.entries
        ]
        scored.sort(key=lambda pair: -pair[0])          # stable: newest-first ties
        return tuple(scored)

    def __len__(self) -> int:
        return len(self.entries)

    def as_lines(self) -> list[str]:
        return [
            f"  working set: {len(self)}/{self.capacity} subject(s), "
            f"{self.taken} taken, {self.held} held by the churn (stride); "
            f"sources {sorted({entry.source for entry in self.entries})}"
        ]

    def own_tail_fraction(self) -> float:
        """How much of the loop's DIET is its own emissions — the SN switch's a_hold.

        The measured quantity the design names (``real/dpdr-sn-DESIGN.md`` §0:
        "the working set's own-tail fraction — how much of the loop's diet is its
        own emissions"). The tail is SINGULAR by design (``DrivenDmn.emit``: the
        set is for subjects, not for the loop's own echoes), so this is 1/capacity
        at best and 1/2 when nothing else is held — measured 0.143 on a rich diet
        and 0.500 on a diet of nothing but the loop and the person it met. An
        empty set is 0.0: nothing held is no diet at all, and reading it as
        "maximally self-referential" would make a silent loop look captured.
        """

        if not self.entries:
            return 0.0
        own = sum(1 for entry in self.entries if entry.source == "emission")
        return own / len(self.entries)


@dataclass
class DrivenDmn:
    """THE DMN: emission for reasons (design §1-§4, §9) -- and the default seam.

    It keeps the seam contract the world reads (``.lines`` for the sensory edge,
    ``.emit`` for the emission) so nothing else in the tick had to move; what the
    contract MEANS changed: ``emit`` may answer ``None``, and ``None`` is a tick the
    loop said nothing on. That is the whole of #1125: the emission is a decision.

    The four steps, in the order the tick hands them over:

    1. OBSERVE -- the tick's subjects (the crossed texts, the feed's decoded
       material) are offered to the working set, which admits them at the churn
       stride. Each admitted subject is rendered as a QUESTION through
       :data:`SUBJECT_TEMPLATES` (or the ADDRESSED bank, for a judged speaker) and
       scored once by the Judge.
    2. THE FLOOR -- :func:`emission_period` is a minimum gap, not a schedule.
    3. THE POOL -- :meth:`SubjectWorkingSet.ranked` scores expected gain per unit
       load; the top subject emits only if it clears :data:`EMISSION_THRESHOLD`.
    4. THE TAIL -- the emission JOINS THE SET as its own newest subject (the stream
       of thought, §1's third source), so the loop follows itself.
    """

    #: The Judge (the JEV): the novelty/uncertainty this DMN scores with. Optional
    #: so a test can drive the seam without one (every gain is then novelty-free and
    #: the pool goes quiet -- which is the honest behaviour, not a special case).
    judge: Any = None
    curriculum: Any = None
    level: int = 0
    lines: tuple[str, ...] = ()
    capacity: int = WORKING_SET_SIZE
    threshold: float = EMISSION_THRESHOLD
    seed: int = 0
    #: The seam's capability declarations, read by ``World._candidate``.
    accepts_image = True
    driven = True
    subjects: SubjectWorkingSet = None            # type: ignore[assignment]
    stats: dict[str, Any] = field(default_factory=dict)
    #: Every image reference handed over, in order (the CPU tier records, never
    #: renders: a template bank has no vision, exactly as the workload says).
    images: list[str] = field(default_factory=list)
    _last_emit: int = field(default=-1_000_000, init=False)
    #: Whether the emission that just happened was a RESPONSE about a SPEAKER (it
    #: came out of the ADDRESSED bank): the renderer's REPLY exception reads this,
    #: because an emission about a memory is not a reply and must not be spoken as
    #: one. False on a silent tick -- silence is not a speech act.
    last_addressed: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        if self.subjects is None:
            self.subjects = SubjectWorkingSet(capacity=self.capacity)
        if not self.lines and self.curriculum is not None:
            self.lines = self.curriculum.lines(self.level)
        self.stats = {
            "observes": 0, "silent_floor": 0, "silent_threshold": 0,
            "silent_empty": 0, "emitted": 0, "addressed": 0,
        }

    # -- 1. observe ------------------------------------------------------- #
    def observe(self, tick: int, *, crossed: Sequence[str] = (),
                material: Sequence[str] = (), epoch: int = 0,
                arousal: float = 0.0,
                addressed: Any = None) -> tuple[Subject, ...]:
        """Offer this tick's subjects; render and score the ones the churn admits."""

        self.stats["observes"] += 1
        batch: list[Subject] = []
        for text in crossed:
            batch.append(self._prepare(Subject(source="crossed", text=str(text),
                                               epoch=epoch), tick))
        for line in material:
            batch.append(self._prepare(Subject(source="feed", text=str(line),
                                               epoch=epoch), tick))
        if addressed is not None and getattr(addressed, "addressed", False):
            # THE SPEAKER, not the string (§9): the theory the crossing implies is
            # the subject, and its uncertainty is the CEN's own -- 1.0 when the store
            # can say nothing about who is talking, which is what makes the question
            # about the SOURCE the highest-scoring thing the loop could ask.
            speaker = self._prepare(
                Subject(source="speaker", text=str(addressed.theory), epoch=epoch,
                        addressed=True, novelty=float(addressed.novelty),
                        uncertainty=float(addressed.uncertainty)),
                tick)
            # THE PERSON IS THE SET'S WARM CENTER (§9 step 5). A speaker already in
            # the set is not duplicated; it is REFRESHED -- asked back to zero, the
            # epoch of this address, and the CEN's fresh uncertainty about them --
            # because they spoke AGAIN, and curiosity about an interlocutor restarts
            # when the interlocutor does. Nothing here is a script: the reset is the
            # same judgment as the first crossing's, on a new one.
            existing = [entry for entry in self.subjects.entries
                        if entry.source == "speaker" and entry.text == speaker.text]
            if existing:
                self.subjects.replace(existing[0], asked=0, epoch=epoch,
                                      novelty=speaker.novelty,
                                      uncertainty=speaker.uncertainty)
            else:
                batch.append(speaker)
        admitted = self.subjects.offer(batch, tick, arousal)
        for subject in admitted:
            if subject.addressed:
                self.stats["addressed"] += 1
        return admitted

    def _prepare(self, subject: Subject, tick: int) -> Subject:
        """Render the subject's question and score it ONCE (one Judge call)."""

        question = self.render(subject, tick)
        novelty = subject.novelty
        uncertainty = subject.uncertainty
        if self.judge is not None:
            semvec = self.judge.score_payload(question)
            novelty = float(semvec.novelty)
            uncertainty = _uncertainty_of(semvec)
        return Subject(**{**subject.__dict__, "question": question,
                          "novelty": novelty, "uncertainty": uncertainty})

    def render(self, subject: Subject, tick: int) -> str:
        """The QUESTION a subject makes, through the shipped template bank.

        An addressed subject asks the ADDRESSED bank's next question -- asking IS
        responding (§9 step 4) -- and the bank's cursor is the subject's own
        ``asked`` count, so the follow-ups follow in order and stop when spent. Any
        other subject is driven INTO the shipped bank: its token fills the content
        slot the rotation used to fill, and the tag/destination slots come from the
        tick (the vocabulary the CEN's rules read, which is content, not the
        subject).
        """

        if subject.addressed:
            bank = ADDRESSED_TEMPLATES
            return bank[min(subject.asked, len(bank) - 1)]
        token = subject_token(subject.text)
        template = SUBJECT_TEMPLATES[tick % len(SUBJECT_TEMPLATES)]
        return template.format(
            subject=token,
            tag=_TAGS[tick % len(_TAGS)],
            dest=_DESTS[(tick // 2) % len(_DESTS)],
        )

    # -- 2-4. emit -------------------------------------------------------- #
    def emit(self, tick: int, *, retrieved: Sequence[int] = (), epoch: int = 0,
             dst: Any = None, context: Sequence[str] = (), image: Any = None,
             crossed: Sequence[str] = (), material: Sequence[str] = (),
             arousal: float = 0.0, load: float = 0.0,
             addressed: Any = None) -> Envelope | None:
        """One tick's emission, or ``None`` -- the loop said nothing this tick.

        ``None`` is not an error and not a stub: it is THE DECISION (design §2), and
        the world runs the tick anyway (the ODE still steps, the relay still pumps,
        memory still answers). Silence is lawful; it is just recorded.
        """

        from ..bus.envelope import CandidatePayload, Kind, Node

        if tick < self._last_emit:
            # A SESSION BOUNDARY RESTARTS THE TICK COUNT (``World.wake`` begins at
            # 0), and the cadence is a count of ticks: a resumed count is a resumed
            # cadence, not a floor measured from the last session's tick.
            self._last_emit = -1_000_000
        self.last_addressed = False
        self.observe(tick, crossed=crossed, material=material, epoch=epoch,
                     arousal=arousal, addressed=addressed)
        if not self.subjects.entries:
            self.stats["silent_empty"] += 1
            return None
        period = emission_period(arousal)
        if tick - self._last_emit < period:
            self.stats["silent_floor"] += 1
            return None
        ranked = self.subjects.ranked(load)
        best_score, best = ranked[0]
        if best_score < self.threshold:
            self.stats["silent_threshold"] += 1
            return None

        # The question is rendered HERE, at the moment it is said, from the subject's
        # own state: the cached ``question`` scored the subject's GAIN, the bank's
        # cursor says which of its questions this is.
        text = self.render(best, tick)
        # THE SPEECH ACT'S OBJECT, recorded where it is decided: a reply is about the
        # SPEAKER (the ADDRESSED bank) or it is not a reply at all.
        self.last_addressed = bool(best.addressed)
        if image is not None:
            self.images.append(str(getattr(image, "id", image)))
        seed = f"(driven-dmn {self.seed} {tick}: {best.source})"
        self.hold_tail(best, text, tick, epoch=epoch)
        self._last_emit = tick
        self.stats["emitted"] += 1
        return build_envelope(
            kind=Kind.CANDIDATE,
            payload=CandidatePayload(text=text, seed=seed, retrieved=list(retrieved)),
            src=Node.DMN, dst=dst if dst is not None else Node.JEV,
            id=f"dmn-{self.level}-{tick:06d}",
            ts=float(tick), epoch=int(epoch), producer=f"driven-dmn:{self.seed}",
        )

    def hold_tail(self, best: Subject, text: str, tick: int, *,
                  epoch: int = 0) -> Subject:
        """The emission's AFTERMATH: consume the asked subject, install the TAIL.

        THE TAIL (§1's third source, and SINGULAR: "the loop's own LAST emission").
        It is a scored subject like any other -- a subject that is never scored is
        dead weight in the pool, and MEASURED it crowded the set until nothing
        cleared the threshold and a drain series went silent for good. It carries
        the gain of what it answered, DECAYED once (``asked=1``: this subject has
        just been said), so the loop can return to it and the return weakens.
        The previous tail is replaced, not accumulated: the set is for subjects, not
        for the loop's own echoes.

        ONE implementation, two tiers: the CPU tier hands over the template's text
        and the LIVE tier (``real/metacircular/live_dmn.LiveSeededDmn``) hands over
        the seat's prose -- the tail is "the loop's own last emission" either way,
        and the rule that it is singular and scored belongs to neither tier alone.
        """

        tail = self._prepare(
            Subject(source="emission", text=text, epoch=epoch, asked=1,
                    novelty=best.novelty, uncertainty=best.uncertainty), tick)
        if best.addressed:
            # A speaker is NOT consumed: the person is the working set's warm center
            # (§9 step 5) and the next question about them is the next in the bank.
            self.subjects.replace(best, asked=best.asked + 1)
        else:
            self.subjects.drop(best)
        self.subjects.entries = [entry for entry in self.subjects.entries
                                 if entry.source != "emission"]
        self.subjects.entries.append(tail)
        while len(self.subjects.entries) > self.subjects.capacity:
            self.subjects.entries.pop(0)
        return tail

    def summary(self) -> dict[str, Any]:
        """The working set's own numbers — the same shape the live seam reports.

        One seam contract, both tiers: ``:status`` prints this dict's
        ``working_set`` entry, and a CPU session and a live session report the
        same fields (the live seam wraps this class, so its summary carries
        these plus the seat's own).
        """

        return {
            "working_set": {
                "held": len(self.subjects.entries),
                "observes": int(self.stats.get("observes", 0)),
                "admitted": len(self.subjects.admitted),
                "emitted": int(self.stats.get("emitted", 0)),
                "addressed": int(self.stats.get("addressed", 0)),
                "silent_threshold": int(self.stats.get("silent_threshold", 0)),
                "silent_empty": int(self.stats.get("silent_empty", 0)),
                "own_tail": self.subjects.own_tail_fraction(),
            },
        }

    def remember(self, text: str, *, source: str = "goal", epoch: int = 0,
                 tick: int = 0, arousal: float = 1.0) -> Subject | None:
        """Put a subject in mind directly -- what sleep made permanent (design §1).

        Called at the sleep boundary, where there is no tick's worth of subjects to
        offer: a promoted rule's goal is offered as ONE subject at full arousal, so
        the churn admits it at once and the next session can be curious about it.
        """

        if not text:
            return None
        prepared = self._prepare(Subject(source=source, text=str(text), epoch=epoch),
                                 int(tick))
        admitted = self.subjects.offer((prepared,), int(tick), float(arousal))
        return admitted[0] if admitted else None

    # -- reporting -------------------------------------------------------- #
    def as_lines(self) -> list[str]:
        s = self.stats
        return self.subjects.as_lines() + [
            f"  driven DMN: {s['emitted']} emission(s), {s['addressed']} addressed; "
            f"silent {s['silent_floor']} (cadence floor) + {s['silent_threshold']} "
            f"(nothing scored) + {s['silent_empty']} (empty pool); threshold "
            f"{self.threshold:.2f}, X={self.subjects.capacity}; own-tail "
            f"{self.subjects.own_tail_fraction():.3f} (the SN switch's a_hold)"
        ]


#: The vocabulary the driven templates fill their non-subject slots from -- the
#: SAME words the workload's bank uses (the CEN's rules only read these).
_TAGS: tuple[str, ...] = (
    "self_weights", "ode_params", "guard_spec", "derived", "external", "invariant",
)
_DESTS: tuple[str, ...] = ("dmn", "prolog", "render", "cen", "effector", "ode")


def _uncertainty_of(semvec: Any) -> float:
    """The Judge's calibrated uncertainty: the widest interval it reports.

    A Venn-Abers multiprobability interval's WIDTH is the calibrated uncertainty --
    the honest reading of "the Judge's uncertainty on it" (§2). A head with no
    intervals (the raw read) falls back to ``1 - conf``, which is the same statement
    in the cruder units the fallback has.
    """

    intervals = tuple(getattr(semvec, "intervals", ()) or ())
    if intervals:
        return max(float(high) - float(low) for low, high in intervals)
    return max(0.0, 1.0 - float(getattr(semvec, "conf", 1.0)))
