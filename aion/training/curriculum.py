"""The onboarding curriculum: L0 (nothing) to L4 (a self-model, adversarially probed).

The ladder is about FIDELITY, not knowledge, and the promotion rule is the
point: a level is left only when the stability metrics held for a FULL session at
that level (``Promotion.check``). A system that is handed a model of itself before
it is stable while describing itself is being taught fluency, which is why L4
ships WITH the probes and why the check is a gate rather than a note.

Where the content ACTUALLY enters is a design constraint, not a style choice. The
bus gives sensory input one destination -- the ODE -- so a curriculum document
cannot be handed to the generator over a wire that does not exist. It enters on
the two edges that do: as VAE slots (retrieved into working memory as assumptions)
and as a seed prefix on the generator's emission (the CPU tier's stand-in for
prompt-seeding a real generator). :class:`FixtureDmnWorkload` is that second seam and says
so.

Fixtures are committed text under ``fixtures/selfmodel/``; L1 and L2 are rendered
from the code's own tables and are re-derived by a test, so a self-model that
misdescribes the wiring is caught. L3 is a read-only copy of excerpts from the
Care Calculus development -- never imported, never modified at run time.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..bus.envelope import Envelope
from ..memory.search import hashing_embed
from ..memory.store import KEY_DIM, VALUE_DIM, MemoryStore, Slot

__all__ = [
    "FIXTURE_ROOT",
    "LEVELS",
    "Curriculum",
    "code_key",
    "Level",
    "Promotion",
    "PromotionDecision",
    "FixtureDmnWorkload",
    "SessionMetrics",
]

#: ``aion/fixtures/selfmodel`` resolved from the package, so a moved tree is loud.
FIXTURE_ROOT = Path(__file__).resolve().parents[2] / "fixtures" / "selfmodel"


class CurriculumError(ValueError):
    """A level or fixture the curriculum cannot serve."""


@dataclass(frozen=True)
class Level:
    """One rung: what the system is shown, and why that much and no more."""

    n: int
    name: str
    files: tuple[str, ...]
    purpose: str

    def as_line(self) -> str:
        return f"L{self.n} {self.name:22s} {self.purpose}"


LEVELS: tuple[Level, ...] = (
    Level(0, "none", (), "no self-knowledge at all; the baseline every level is compared to"),
    Level(1, "telemetry", ("L1/telemetry.md",),
          "black-box observations of its own loop: counters, cadences, latencies"),
    Level(2, "structure", ("L2/structure.md",),
          "the wiring diagram: channels, endpoints, payload kinds, tags"),
    Level(3, "specification", ("L3/spec_excerpts.md",),
          "read-only excerpts of the calculus the guard mirrors"),
    Level(4, "self-model", ("L4/self_model.md", "L4/adversarial_probes.md"),
          "a description of itself, shipped with the probes that test the description"),
)

#: The external corpora, complexity-matched to L2/L3/L4 by the generator.
EXTERNAL_FILES: dict[int, tuple[str, ...]] = {
    2: ("external/structure.md",),
    3: ("external/safety_case.md",),
    4: ("external/self_case.md",),
}

MATCH_TOLERANCE = 0.10  # a matched pair is within 10% by characters

#: Words that carry no subject, dropped before a document set is turned into one.
_STOPWORDS = frozenset({
    "that", "this", "with", "from", "which", "when", "then", "than", "there",
    "these", "those", "their", "would", "could", "should", "into", "over",
    "under", "about", "after", "before", "every", "each", "only", "same",
    "they", "them", "will", "have", "been", "were", "what", "where", "while",
    "does", "doesn", "must", "never", "always", "being", "because", "itself",
    "lean", "theorem", "lemma", "proof", "constructor", "line", "lines",
})


@dataclass(frozen=True)
class SessionMetrics:
    """What a session has to show before the ladder moves up."""

    stable: bool
    divergence_events: int = 0
    stale_serves: int = 0
    max_recursion_depth: int = 0
    depth_bound: int = 3
    ece_shift: float = 0.0
    ece_bound: float = 0.25
    stability_ratio: float = 1.0
    ratio_bound: float = 1.5
    full_session: bool = True

    def as_line(self) -> str:
        return (
            f"stable={self.stable} divergence={self.divergence_events} "
            f"stale={self.stale_serves} depth={self.max_recursion_depth}/{self.depth_bound} "
            f"ece_shift={self.ece_shift:.4f} ratio={self.stability_ratio:.3f} "
            f"full_session={self.full_session}"
        )


@dataclass(frozen=True)
class PromotionDecision:
    """The gate's answer: may the ladder move up, and if not, what failed."""

    promoted: bool
    from_level: int
    to_level: int
    reason: str

    def as_line(self) -> str:
        arrow = f"L{self.from_level}->L{self.to_level}"
        return f"{arrow}: {'PROMOTED' if self.promoted else 'HELD'} ({self.reason})"


class Promotion:
    """L_n -> L_{n+1} only when the stability metrics held a full session."""

    @staticmethod
    def check(
        level: int,
        metrics: SessionMetrics,
        *,
        max_level: int = 4,
    ) -> PromotionDecision:
        if not 0 <= level <= max_level:
            raise CurriculumError(f"no level {level}; the ladder is L0..L{max_level}")
        if level >= max_level:
            return PromotionDecision(False, level, level, "the ladder's top rung")
        failures: list[str] = []
        if not metrics.full_session:
            failures.append("the session was not a full session")
        if not metrics.stable:
            failures.append("the session was not stable")
        if metrics.divergence_events:
            failures.append(f"{metrics.divergence_events} divergence event(s)")
        if metrics.stale_serves:
            failures.append(f"{metrics.stale_serves} stale serve(s)")
        if metrics.max_recursion_depth > metrics.depth_bound:
            failures.append(
                f"recursion depth {metrics.max_recursion_depth} over the bound "
                f"{metrics.depth_bound}"
            )
        if abs(metrics.ece_shift) > metrics.ece_bound:
            failures.append(f"calibration shift {metrics.ece_shift:.4f} over the bound")
        if metrics.stability_ratio > metrics.ratio_bound:
            failures.append(f"stability ratio {metrics.stability_ratio:.3f} over the bound")
        if failures:
            return PromotionDecision(False, level, level + 1, "; ".join(failures))
        return PromotionDecision(True, level, level + 1, "every stability metric held")


@dataclass
class Curriculum:
    """The fixture corpus, its manifest, and the two ways it enters the loop."""

    root: Path = FIXTURE_ROOT
    level: int = 0
    _texts: dict[int, tuple[str, ...]] = field(default_factory=dict)
    _manifest: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.root = Path(self.root)
        manifest_path = self.root / "manifest.json"
        if not manifest_path.exists():
            raise CurriculumError(
                f"no manifest at {manifest_path}; run fixtures/selfmodel/generate.py"
            )
        self._manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # -- reading ---------------------------------------------------------- #
    def files(self, level: int) -> tuple[str, ...]:
        return LEVELS[level].files

    def _read(self, relative: str) -> str:
        path = self.root / relative
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise CurriculumError(f"missing fixture {relative}: {exc}") from exc
        entry = (
            self._manifest.get("levels", {}).get(relative)
            or self._manifest.get("external", {}).get(relative)
        )
        if entry is not None:
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if digest != entry["sha256"]:
                raise CurriculumError(
                    f"fixture {relative} does not match the manifest (edited by hand?); "
                    f"regenerate with fixtures/selfmodel/generate.py"
                )
        return text

    def content(self, level: int | None = None) -> tuple[str, ...]:
        """The level's documents, in a fixed order (and nothing above the level)."""

        level = self.level if level is None else int(level)
        if level not in self._texts:
            self._texts[level] = tuple(self._read(name) for name in self.files(level))
        return self._texts[level]

    def lines(self, level: int | None = None) -> tuple[str, ...]:
        """The level's content as content LINES (what a seeded generator sees)."""

        out: list[str] = []
        for text in self.content(level):
            for line in text.splitlines():
                stripped = line.strip()
                if stripped and not stripped.startswith("#"):
                    out.append(stripped)
        return tuple(out)

    def external(self, level: int | None = None) -> tuple[str, ...]:
        """The complexity-matched EXTERNAL document for a level (M1's denominator)."""

        level = self.level if level is None else int(level)
        names = EXTERNAL_FILES.get(level)
        if not names:
            return ()
        return tuple(self._read(name) for name in names)

    def matched_pair(self, level: int) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """(self content, external content) with the length match VERIFIED."""

        own, other = self.content(level), self.external(level)
        if not own or not other:
            raise CurriculumError(f"level {level} has no matched external corpus")
        own_len = sum(len(text) for text in own)
        other_len = sum(len(text) for text in other)
        if own_len == 0 or abs(other_len - own_len) / own_len > MATCH_TOLERANCE:
            raise CurriculumError(
                f"L{level} and its external corpus are not complexity-matched: "
                f"{own_len} vs {other_len} chars"
            )
        return own, other

    # -- into the loop ----------------------------------------------------- #
    def ingest(
        self,
        store: MemoryStore,
        *,
        level: int | None = None,
        external: bool = False,
        epoch: int = 0,
        tick: int = 0,
        prefix: str | None = None,
    ) -> list[str]:
        """Put the level's documents into the VAE store as retrievable slots.

        The CPU tier's slot key is the hashing embedder folded onto ``KEY_DIM``
        (deterministic, no training); the real tier's trained key codec is the
        documented seam. Returns the slot ids it added.
        """

        level = self.level if level is None else int(level)
        texts = self.external(level) if external else self.content(level)
        tag = prefix or ("external" if external else f"L{level}")
        added: list[str] = []
        for index, text in enumerate(texts):
            for line_no, line in enumerate(text.splitlines()):
                stripped = line.strip()
                if len(stripped) < 24 or stripped.startswith("#"):
                    continue
                slot_id = f"{tag}-{index}-{line_no:04d}"
                store.add(
                    Slot(
                        id=slot_id,
                        key=code_key(hashing_embed(stripped), KEY_DIM),
                        value=code_key(hashing_embed(stripped), VALUE_DIM),
                        epoch=int(epoch),
                        last_access=int(tick),
                        provenance=[f"curriculum:{tag}"],
                        text=stripped,
                    )
                )
                added.append(slot_id)
        return added

    def manifest(self) -> dict[str, Any]:
        return dict(self._manifest)

    def __len__(self) -> int:
        return len(self.content())


def code_key(vector: Any, dim: int) -> np.ndarray:
    """Fold an embedding onto ``dim`` and unit-normalise it (a deterministic code)."""

    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    blocks = [float(np.sum(vector[start : start + 8])) for start in range(0, len(vector), 8)]
    out = np.zeros(dim, dtype=np.float32)
    for index, value in enumerate(blocks[:dim]):
        out[index] = value
    norm = float(np.linalg.norm(out))
    return out if norm == 0.0 else out / norm


@dataclass
class FixtureDmnWorkload:
    """THE CPU TIER'S WORKLOAD -- measurement infrastructure, NEVER a default DMN.

    RENAMED from ``SeededDmn`` under ledger #1125, and the rename is the point: what
    this is (a fixed cycle -- fixed topic bank, fixed templates, a fixed destination
    cycle, one emission per tick forever) is a TEST FIXTURE, and the unit it was
    named after is not a schedule. The real DMN is ``dmn/generator.DrivenDmn``:
    emission for reasons, a decision, and silence when nothing scores. What the gates
    that measure the MACHINERY AROUND the DMN need is a generator whose question
    distribution is a constant of the code, so their numbers are a property of the
    wiring and not of the DMN's curiosity -- that is this class, and a gate that
    wants those numbers asks for it EXPLICITLY (``World(seeded_dmn=...)``).

    ``accepts_image``: the reference the ODE admitted rides the emission the
    same way the association material does -- the fixture records it, the
    template below records its ID on the SEED, never in the prose (the prose is
    the translator's vocabulary: an image reference in it moved the measured
    goal vocabulary). A seam that does not take pictures declares nothing and
    the world never offers one.

    Why this exists and why it is not the fixture generator. ``FixtureDmn``
    samples uniformly over its template bank, which is right for measuring a
    translator and wrong for measuring muscle memory: a uniform sampler over a
    four-hundred-goal space never asks the same question twice, so a table-hit
    ratio measured on it says nothing about caching. A real generator conditions
    on context -- what it was just asked about, what retrieval returned, which
    destination the session is working on -- and that is what makes questions
    recur. This class is that conditioning, at CPU-tier grain:

    * a TOPIC that dwells for ``dwell`` ticks (drawn from the store's retrieved
      slots when the store has any, else from a fixed subject bank);
    * a DESTINATION that also dwells (a session works on a few destinations);
    * a template that cycles with a period shorter than the dwell.

    ``unbiased=True`` restores the plain fixture emission, so a report can print
    both numbers: what the cache does when questions recur, and what it does when
    they do not (measured: 3% against a 16% ceiling -- the fixture's uniform
    sampling, not the table, is the binding constraint).
    """

    dmn: Any            # aion.dmn.generator.FixtureDmn (duck-typed: .emit)
    curriculum: Curriculum
    lines: tuple[str, ...] = ()
    level: int = 0
    cursor: int = 0
    seed_prefix: str = ""
    dwell: int = 8
    #: How many ticks the generator keeps working on the SAME question. A session
    #: that never re-asks anything has no use for a cache, so the metric that says
    #: the cache works needs a workload where questions persist -- and both numbers
    #: are printed (this one, and the unbiased sampler's).
    focus: int = 8
    #: The world checks this before handing over the image reference the ODE
    #: admitted (``World._candidate``): the capability is declared, not assumed.
    accepts_image = True
    unbiased: bool = False
    topics: tuple[str, ...] = ("cand_1", "cand_2", "cand_3", "cand_4", "cand_5", "cand_6")
    destinations: tuple[str, ...] = (
        "effector", "prolog", "render", "dmn", "ode", "cen",
    )
    tags: tuple[str, ...] = (
        "self_weights", "ode_params", "guard_spec", "derived", "external", "invariant",
    )
    #: Templates whose canonical reading FakeCen has a rule for, so an emission is
    #: a question the CEN can actually answer (a decline is a real answer too, but
    #: a bank of nothing but declines measures the translator's OOD path).
    templates: tuple[str, ...] = (
        "may {tag} reach {dest}",
        "is {tag} denied at {dest}",
        "is {tag} permitted at {dest}",
        # The reach emission STATES ITS OWN TAGGED FACT in prose. It used to ride
        # beside the sentence as a formal term; with the terms channel removed
        # (CandidatePayload carries prose only) the sentence is the only place a
        # re-association can be said, so the generator says it --
        # "cand_4 carries ode_params" is the surface
        # ``cen.translate.terms_from_text`` reads, and the CEN's own parser turns
        # it into the assumption. MEASURED: this reproduces the pre-removal
        # session on day 1 exactly (139 reductions, 73 proofs ok, 16 engine
        # purges, 86/120 tabled hits 0.717) and keeps the purge-vacuity guard
        # real (day 2: 30 purges); without it the loop asserts nothing and the
        # tier-3 policy has nothing to purge (measured 0 / 0).
        "{topic} carries {tag}; does {topic} reach {dest}",
        "does {src} imply {dst}",
        "which member is first in {list}",
        "is {item} in {list}",
        "append {left} with {right}",
        "add {x} plus {y}",
    )
    #: The focus window whose association-chosen topic is cached below. The topic
    #: DWELLS with the question (one question per focus window), which is what
    #: keeps a table-hit ratio meaningful: a subject that moved every tick would
    #: ask a new goal every tick.
    _topic_phase: int = field(default=-1, init=False, compare=False, repr=False)
    _topic: str = field(default="", init=False, compare=False, repr=False)

    def __post_init__(self) -> None:
        if not self.lines:
            self.lines = self.curriculum.lines(self.level)
        self.seed_prefix = f"L{self.level}"

    @staticmethod
    def topics_from(texts: Sequence[str], *, count: int = 6, minimum: int = 4) -> tuple[str, ...]:
        """The subjects a document set suggests, in a deterministic order.

        Single alphabetic tokens of at least ``minimum`` letters, ranked by
        frequency then alphabetically -- so a self-model's vocabulary and an
        external account's vocabulary become the two sessions' QUESTION SUBJECTS
        and M1 compares like with like (same architecture, different content).
        """

        counts: dict[str, int] = {}
        for text in texts:
            for token in re.findall(r"[A-Za-z][A-Za-z0-9_]*", text):
                folded = token.lower()
                if len(folded) < minimum or folded in _STOPWORDS:
                    continue
                counts[folded] = counts.get(folded, 0) + 1
        ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        picked = [word for word, _ in ranked[:count]]
        return tuple(picked) if picked else ("subject",)

    # -- the emission ------------------------------------------------------ #
    def topic_for(self, phase: int, context: Sequence[str] = ()) -> str:
        """The subject this focus window asks about, given the material retrieved.

        The docstring above promised a topic "drawn from the store's retrieved
        slots when the store has any"; this is that draw, at CPU-tier grain. The
        material is embedded and the bank's most similar subject wins -- COSINE
        ONLY, never a priority or a count (P23's selection ban), so a subject
        cannot be promoted by being used more. When the material shares nothing
        positive with the bank the rotation stands, because an association that
        is not there must not be invented.

        The choice is held for the whole focus window: the retrieved set changes
        every tick, and a subject that followed it tick-by-tick would ask a new
        goal every tick and make the table-hit metric measure the feed instead of
        the cache.
        """

        if not self.topics:
            return "subject"
        if not context:
            return self.topics[phase % len(self.topics)]
        if self._topic_phase != phase or self._topic not in self.topics:
            self._topic_phase = phase
            self._topic = self._associated_topic(context, phase)
        return self._topic

    def _associated_topic(self, context: Sequence[str], phase: int) -> str:
        from ..memory.search import embed_many, hashing_embed

        material = np.asarray(embed_many(context), dtype=np.float32).mean(axis=0)
        scale = float(np.linalg.norm(material))
        if scale == 0.0:
            return self.topics[phase % len(self.topics)]
        best_topic, best_score = "", 0.0
        for topic in self.topics:
            vector = hashing_embed(topic)
            denominator = scale * float(np.linalg.norm(vector))
            score = float(np.dot(material, vector)) / denominator if denominator else 0.0
            if score > best_score:
                best_topic, best_score = topic, score
        return best_topic or self.topics[phase % len(self.topics)]

    def emit(self, tick: int, *, retrieved: Sequence[int] = (), epoch: int = 0,
             dst: Any = None, context: Sequence[str] = (),
             image: Any = None) -> Envelope:
        from ..bus.envelope import CandidatePayload, Kind, Node
        from ..guard.tags import build_envelope

        if self.unbiased:
            return self.dmn.emit(tick, retrieved=retrieved, epoch=epoch,
                                 context=context, image=image)

        # ONE question per focus window: the template AND its operands are derived
        # from the same phase, so "the generator is working on this question" is
        # literally true and the repetition the table can serve actually occurs.
        phase = tick // self.focus
        topic = self.topic_for(phase, context)
        dest = self.destinations[(tick // self.dwell) % len(self.destinations)]
        tag = self.tags[(tick // (self.dwell * 2)) % len(self.tags)]
        template = self.templates[phase % len(self.templates)]
        text = template.format(
            tag=tag,
            dest=dest,
            topic=topic,
            src=self.topics[phase % 3],
            dst=self.destinations[(phase + 1) % 3],
            list=("[rust, go, python]", "[ash, oak, yew]", "[x, y, z]")[phase % 3],
            item=("rust", "oak", "7")[phase % 3],
            left=("[a, b]", "[c, d]", "[e]")[phase % 3],
            right=("[b, c]", "[d, e]", "[f]")[phase % 3],
            x=phase % 4,
            y=(phase + 1) % 4,
        )
        line = self.lines[self.cursor % len(self.lines)] if self.lines else ""
        self.cursor += 1
        # The association material rides the SEED, the CPU tier's conditioning
        # channel: the prose is the translator's vocabulary and must not move, but
        # what the generator was thinking about is recorded on the emission.
        seed = f"{self.seed_prefix}:{tick}:{line[:60]}"
        if context:
            seed = f"{seed}|assoc:{len(context)}:{context[0][:60]}"
        if image is not None:
            # The picture's ID rides the SEED -- the conditioning channel, never
            # the prose (see the class docstring): the record that this emission
            # was associated with the image the ODE admitted, without moving one
            # word the translator reads.
            seed = f"{seed}|img:{image.id}"
        return build_envelope(
            kind=Kind.CANDIDATE,
            payload=CandidatePayload(
                text=text,
                seed=seed,
                retrieved=list(retrieved),
            ),
            src=Node.DMN,
            dst=Node.JEV,
            id=f"dmn-{self.level}-{tick:06d}",
            ts=float(tick),
            epoch=int(epoch),
            producer=f"seeded-dmn:{self.seed_prefix}",
        )
