"""The live generator seam: a real DMN behind the attributes ``World`` reads.

``World`` reads exactly two things from its generator: ``.lines`` (the content
the sensory edge draws a stimulus line from) and ``.emit(tick, retrieved=,
epoch=)`` (the CANDIDATE envelope). ``training.curriculum.FixtureDmnWorkload`` is the CPU
tier's implementation of that seam -- a template bank conditioned on a topic and
a destination that DWELL, so questions recur and a table-hit ratio means
something. This class is the same conditioning with a LIVE model in place of the
template: the dwell state becomes the PROMPT, and the emission is whatever the
seat says.

TWO DESIGN POINTS, both declared rather than hidden:

1. **The seed goes in the PROMPT here.** The CPU tier deliberately keeps the
   macro-loop invariant out of the emission's text and in the payload's ``seed``
   field, because its translator is a regex over a fixed vocabulary and a seed
   sentence moved that vocabulary (a measured decision in ``world._candidate``).
   A live generator is the opposite case: "the invariant seeds the DMN" IS a
   prompt edge, and a seat that never sees it is not being seeded at all. So the
   invariant is passed to the seat AND still rides the payload's ``seed`` field;
   the report prints the decline rate that follows from it.
2. **A dead seat RAISES.** There is no silent fall-back to the fixture generator:
   a run that degrades into fixtures while claiming to be live is the expensive
   kind of lie, and the protocol's stop condition (f) wants the failure counted,
   not papered over.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from aion.bus.envelope import CandidatePayload, Envelope, Kind, Node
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
    "do not emit terms: the formal reading of your prose is the translator's."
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


@dataclass
class LiveSeededDmn:
    """``FixtureDmnWorkload``'s conditioning, with a live DMN emitting the candidate.

    ``accepts_image``: the live seat renders the reference the ODE admitted
    into its prompt as the ``image_url`` content part (``VllmDmn.emit``), so
    the waking tier's vision reaches the model doing the associating -- which
    is the whole of #19's daytime edge. The seat refuses an image with no
    configured root rather than silently measuring on a text-only prompt.
    """

    #: Declared, not assumed: ``World._candidate`` hands the admitted
    #: reference over only to a seam that says it takes pictures.
    accepts_image = True
    dmn: Any                       # aion.dmn.generator.VllmDmn (duck-typed: .emit)
    curriculum: Curriculum
    lines: tuple[str, ...] = ()
    level: int = 0
    cursor: int = 0
    seed_prefix: str = ""
    dwell: int = 8
    focus: int = 8
    unbiased: bool = False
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
    #: What the run reports about the generator it called.
    stats: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.lines:
            self.lines = self.curriculum.lines(self.level)
        if not self.lines:
            # L0 shows the loop nothing about itself. The sensory edge still needs
            # a line, so the absence is stated in words instead of invented.
            self.lines = ("(no self-model at this level: the loop is shown nothing "
                          "about its own architecture)",)
        self.seed_prefix = f"live-L{self.level}"
        self.stats.setdefault("emissions", 0)
        self.stats.setdefault("distinct", set())
        self.stats.setdefault("prompts", 0)

    # -- the prompt ------------------------------------------------------- #
    def prompt_for(self, tick: int, context: Sequence[str] = ()) -> tuple[str, str, str, str]:
        """The (prompt, topic, dest, tag) this tick asks about."""

        phase = tick // self.focus
        topic = self.topics[phase % len(self.topics)]
        dest = self.destinations[(tick // self.dwell) % len(self.destinations)]
        tag = self.tags[(tick // (self.dwell * 2)) % len(self.tags)]
        shape = SHAPES[phase % len(SHAPES)].format(tag=tag, dest=dest, subject=topic)
        line = self.lines[self.cursor % len(self.lines)]
        seed = self.invariant.strip() or "none yet"
        # THE MEMORY FEED (edges 10/11). What the store returned for this tick's
        # context key is ASSOCIATION MATERIAL, in the seat's own prompt: the CPU
        # tier's FixtureDmnWorkload receives the same lines (and rides them on the payload's
        # seed), so both tiers are conditioned on the same decoded bytes. The
        # material is CONTEXT, never an instruction: the seat still emits one
        # question in the shape the translator reads, and the retrieved text is
        # not trusted as a fact (only the CEN's verify-and-assert path can do that).
        material = "".join(f"- {entry}\n" for entry in context)
        prompt = f"Material you are thinking about:\n{line}\n\n"
        if material:
            prompt += f"Retrieved from memory for this context:\n{material}\n"
        prompt += (
            f"Recent invariant the loop produced: {seed}\n"
            f"Ask about: subject `{topic}`, tag `{tag}`, destination `{dest}`.\n"
            f"Shape hint (your own wording, one sentence): {shape}\n"
            "Emit the JSON object now."
        )
        return prompt, topic, dest, tag

    # -- the emission ------------------------------------------------------ #
    def emit(self, tick: int, *, retrieved: Sequence[int] = (), epoch: int = 0,
             dst: Any = None, context: Sequence[str] = (),
             image: Any = None) -> Envelope:
        prompt, _topic, _dest, _tag = self.prompt_for(tick, context)
        self.cursor += 1
        self.stats["prompts"] += 1
        base = self.dmn.emit(tick, retrieved=retrieved, epoch=epoch, prompt=prompt,
                             context=context, image=image)
        payload = base.payload
        # The emission is the seat's PROSE and nothing else. The host used to
        # restate the term it had asked about when the seat answered prose; that
        # made the asked tag an assumption the sentence never stated, which is
        # the channel this unit removed.
        text = payload.text.strip()
        self.stats["emissions"] += 1
        self.stats["distinct"].add(text)
        return build_envelope(
            kind=Kind.CANDIDATE,
            payload=CandidatePayload(text=text,
                                     seed=f"{self.seed_prefix}:{tick}",
                                     retrieved=list(retrieved)),
            src=Node.DMN, dst=dst or Node.JEV,
            id=f"live-dmn-{self.level}-{tick:06d}", ts=float(tick),
            epoch=int(epoch), producer=f"live-seeded-dmn:{self.seed_prefix}",
        )

    # -- reporting --------------------------------------------------------- #
    def summary(self) -> dict[str, Any]:
        out = {key: value for key, value in self.stats.items() if key != "distinct"}
        out["distinct"] = len(self.stats.get("distinct") or ())
        out["level"] = self.level
        out["focus"] = self.focus
        out["dwell"] = self.dwell
        return out


def topics_from_docs(texts: Sequence[str]) -> tuple[str, ...]:
    """The subjects a document set suggests -- the same rule the CPU tier uses.

    Re-exported rather than re-implemented so M1's two arms really are the same
    generator conditioned on two different corpora.
    """

    return FixtureDmnWorkload.topics_from(texts)
