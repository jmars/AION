"""The dream: the DMN's generative pass over the day, with thinking ON.

Sleep was HALF the dream -- the consolidation half. ``sleep/cycle.py`` replays the
day's unresolved terms through the CEN, verifies them, and promotes what survives
to the VAE store and the next-boot baseline (MEASURED: 18 replays -> 3 promoted,
residue 0). The DMN -- the system's generative seat -- played NO part in it.

This module is the second half, and it is the DMN deliberating in its dreams. The
plan's Rev-4 sleep-flip, made code: the waking DMN is a thinking-CAPABLE model with
thinking DISABLED (hot association, ``generator.py``'s ``enable_thinking=False``),
and during sleep the same seat is run with thinking ON, over the day's own material.
Waking generation stays associative; the deliberation happens where nothing is
waiting on it.

FOUR LAWS, each a consequence of a rule already standing in this lane:

1. **The CEN's verify-and-promote is the ONLY door from dream to memory** (plan D5).
   A dream emission is a CANDIDATE: it is reduced by the working memory exactly like
   a waking candidate -- assertions, tabled solve, retract, residue == 0 -- and only
   a GROUND goal the engine answered ``ok`` may be promoted, through the SAME
   ``SleepCycle._verifiable`` predicate the term replay uses. There is no second
   door and no second predicate. A dream that fails verification is RECORDED and
   dropped: the refusal is a measured result, and the cycle prints it.

2. **The dream adds no working set.** It writes no slot (promotion writes
   PERMANENCE -- a baseline row -- never a store slot), and the tabled subgoals it
   creates are dropped at the end of the pass unless the DAY asked the same goal
   (a dream must not evict the day's muscle memory, and must not leave its own
   behind). ``slots_before == slots_after`` and the prune inventory unchanged are
   the flatness claims the gate reads.

3. **P23 binds at the dream grain: cosine only, never importance-ranked.** The
   dream retrieves through ``dmn/feed.py`` -- the same ``MemoryFeed`` the waking
   loop uses, so the per-slot rate limit is ONE budget across waking and dreaming
   rather than a second, weaker one -- and its retrieved-set diversity is PRINTED,
   never gated (the urn's failure shape is a number to read, not a bar to tune).

4. **Reconsolidation composes: the dream is the richest context a slot gets.** What
   the dream USES it re-saves modified (access is a write), under the R4 guards --
   the blend-SNR floor refuses an unrelated dream, the rate limit caps rewriting --
   and the per-slot epoch is a ledger note, never a clock bump (bumping the clock
   would stale every table and take the measured hit rate to zero).

THE MULTIMODAL HALF. The day's rows already carry images: since the world-wiring
unit (#19) a sensory payload carries an ``ImageRef``, the ODE's admission decides
whether it is latched into the DMN's next emission, and the day records the
reference (id, corpus-relative path, digest). A ``DreamMaterial`` carries that same
reference, so a dream replays TEXT AND IMAGES with no new wire: ``fixtures/vision/``
is the CPU corpus, and the live twin renders the bytes into its prompt through the
same ``image_url`` content part the waking seat already uses.

THE TWIN. ``DreamConfig.model`` names the seat's thinking checkpoint --
``Qwen/Qwen3-VL-8B-Thinking`` -- and ``enable_thinking=True`` is RECORDED, not
performed, by the CPU tier: the fixture's template is deterministic, so the flag is
a property of the twin being modelled, never a behaviour of the fixture. The GGUF
for the live swap was MEASURED available (unsloth/Qwen3-VL-8B-Thinking-GGUF:
``Qwen3-VL-8B-Thinking-Q4_K_M.gguf`` 4.68 GiB + ``mmproj-F16.gguf`` 1.08 GiB;
the official Qwen repo carries the same Q4_K_M at 4.68 GiB), so the swap is a real
option and not a hope. ``LiveDreamDmn`` is that swap's seam: CODE ONLY, never
exercised by any gate -- an unexercised transport that looks exercised is the
expensive kind of lie.
"""

from __future__ import annotations

import hashlib
import os
import random
import re
from dataclasses import dataclass
from typing import Any, Optional, Sequence

from aion.bus.envelope import CandidatePayload, Envelope, Kind, Node
from aion.guard.tags import build_envelope

from aion.cen.translate import DESTINATIONS, TAGS

from .generator import DmnConfig, VllmDmn

__all__ = [
    "DREAM_MODEL",
    "DreamConfig",
    "DreamDmn",
    "DreamMaterial",
    "DreamReport",
    "FixtureDreamDmn",
    "LiveDreamDmn",
    "make_dreamer",
    "replay_corpus",
]

#: The thinking twin the live tier serves. A separate CHECKPOINT from the waking
#: seat (Qwen3-VL-8B-Instruct), which is what makes the swap honest: the model that
#: deliberates in the dream is not the model that associated in the day.
DREAM_MODEL = "Qwen/Qwen3-VL-8B-Thinking"

#: The frames the CPU dreamer re-associates a memory into. Every one has a rule in
#: ``cen.translate``'s canonical table, so a dream is a question the CEN can
#: actually read -- a bank of nothing but declines would measure the translator's
#: out-of-distribution path rather than the dream.
#:
#: NOT a "the X carries T, so does it reach D" frame, and the reason is MEASURED:
#: the translator's reach rule matches the second clause FIRST, so that frame
#: becomes ``guard_reach(it, D)`` -- a question about a pronoun, which the engine
#: answers happily because nothing taints "it". The dream's tag proposal used to
#: travel BESIDE the prose as the payload's term; that channel is gone, so a tag
#: reaches this reduction only through a frame that names the tag in the sentence
#: (the three middle frames do; the reach and implication frames name a subject
#: and assert no tag).
_DREAM_FRAMES: tuple[str, ...] = (
    "does {subject} reach {dest}",
    "may {tag} reach {dest}",
    "is {tag} denied at {dest}",
    "is {tag} permitted at {dest}",
    "does {subject} imply {other}",
)

#: The atoms the implication frame may name -- the core's own axiomatic graph, so a
#: dream about implication is sometimes answered and sometimes not (both are real).
_ATOMS: tuple[str, ...] = ("alpha", "beta", "gamma", "delta", "epsilon", "zeta", "theseus")

_ATOM = re.compile(r"^[a-z][a-z0-9_]*$")
#: Pronouns are atoms to the reader and nothing to the engine: a dream whose subject
#: is "it" is a question the core can only fail, so the scan skips them and falls
#: through to the digest-derived atom.
_PRONOUNS = frozenset({"it", "that", "this", "which", "there", "they", "we", "you"})
_REACH_RE = re.compile(r"\bdoes\s+([a-z][a-z0-9_]*)\s+reach\b")
_CARRIES_RE = re.compile(r"\b([a-z][a-z0-9_]*)\s+carries\s+[a-z_]+\b")
_TAGGED_RE = re.compile(r"\(\s*tagged\s+([a-z][a-z0-9_]*)\s+[a-z_]+\s*\)")


# --------------------------------------------------------------------------- #
# The configuration and the material
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class DreamConfig:
    """The dreamer's whole configuration surface.

    ``enable_thinking`` is the twin's defining property and the plan's sleep-flip:
    the waking seat runs with it OFF (hot association), the dream seat with it ON
    (deliberation where nothing waits). ``use_live`` selects the real transport;
    false -- the default everywhere -- is the deterministic fixture.
    """

    model: str = DREAM_MODEL
    enable_thinking: bool = True
    temperature: float = 0.9
    seed: int = 0
    #: How many of the day's memories one dream pass replays. The corpus is a
    #: deterministic STRIDE across the day (``replay_corpus``), so a short budget
    #: still spans the session instead of spending itself on the first ticks.
    replay_limit: int = 8
    #: The dream's retrieval width (the feed's k), cosine only.
    k: int = 4
    use_live: bool = False
    endpoint: str | None = None
    timeout: float = 120.0
    #: Where a live twin resolves an image reference's bytes (corpus-relative, so
    #: no host path is ever baked into a payload). The fixture never reads bytes.
    image_root: str | None = None

    @classmethod
    def from_env(cls, seed: int = 0) -> "DreamConfig":
        return cls(seed=seed,
                   use_live=bool(os.environ.get("AION_DREAM_USE_LIVE")),
                   endpoint=os.environ.get("AION_DREAM_ENDPOINT"))


@dataclass(frozen=True)
class DreamMaterial:
    """One memory the dream replays: what the day recorded, as the dreamer sees it.

    ``text`` is the day's emission, ``association`` the memory feed's decoded
    material for that tick, ``image`` the reference the ODE admitted (the day's own
    ``ImageRef.as_dict()``, or None), and ``goal`` the formal reading the CEN got,
    when it got one. Nothing here is invented: the dream replays the day.
    """

    tick: int
    text: str
    association: tuple[str, ...] = ()
    image: dict[str, Any] | None = None
    goal: str | None = None

    @property
    def image_id(self) -> Optional[str]:
        return str(self.image["id"]) if self.image else None

    def context(self) -> str:
        """The retrieval key this memory is re-associated with (text + material)."""
        return "\n".join([self.text, *self.association]) if self.text else "\n".join(self.association)

    def line(self) -> str:
        """The material as one prompt line (the live twin's replay line)."""
        if self.image_id:
            return f"{self.text} (image: {self.image_id})"
        return self.text

    def subject(self) -> str:
        """The subject this memory is ABOUT, deterministically.

        The dream re-associates a memory by asking about ITS subject: the day's own
        goal's subject when the CEN read one, else the subject the emission names,
        else a tagged term the retrieved material carries, else a digest-derived
        atom. Deterministic in the material -- no clock, no RNG.
        """

        if self.goal:
            inside = self.goal[self.goal.find("(") + 1:]
            first = inside.split(",")[0].strip()
            if _ATOM.match(first):
                return first
        lowered = self.text.lower()
        # CARRIES before REACH: a frame like "the cand_5 carries derived evidence, so
        # does it reach effector" names its subject in the first clause, and the
        # reach clause's subject is a pronoun.
        for pattern in (_CARRIES_RE, _REACH_RE):
            match = pattern.search(lowered)
            if match and _ATOM.match(match.group(1)) and match.group(1) not in _PRONOUNS:
                return match.group(1)
        for line in self.association:
            match = _TAGGED_RE.search(line)
            if match:
                return match.group(1)
        digest = hashlib.blake2b(self.text.encode("utf-8"), digest_size=2).hexdigest()
        return f"cand_{int(digest, 16) % 12 + 1}"


def replay_corpus(day: Sequence[dict[str, Any]], *, limit: int) -> tuple[DreamMaterial, ...]:
    """The day's material, as the dream replays it: a deterministic stride.

    Every waking row carries an emission (``candidate``), the memory feed's decoded
    association material, and -- when the tick's stimulus carried one and the gate
    admitted it -- an image reference. A stride rather than a prefix because the
    brief's claim is that the dream replays THE DAY, and a budget that only ever
    saw the day's first eight ticks would be replaying its morning.
    """

    rows: list[dict[str, Any]] = []
    for row in day:
        candidate = row.get("candidate")
        text = str(getattr(candidate, "text", "") or "")
        association = tuple(str(line) for line in (row.get("association") or ()))
        image = row.get("image") or None
        goal = row.get("goal") or None
        if not (text or association or image):
            continue
        rows.append({"tick": int(row.get("tick") or 0), "text": text,
                     "association": association, "image": image, "goal": goal})
    if not rows or limit <= 0:
        return ()
    if len(rows) <= limit:
        picked = rows
    else:
        step = len(rows) / float(limit)
        picked = [rows[int(index * step)] for index in range(limit)]
    return tuple(DreamMaterial(**row) for row in picked)


# --------------------------------------------------------------------------- #
# The dreamer seam
# --------------------------------------------------------------------------- #


class DreamDmn:
    """The CPU tier's dreamer: a deterministic re-association of a memory.

    What it is NOT: a model. ``text`` is a template over the day's material, so
    every distributional property a real dreaming model has -- genuine novelty,
    the collapse M4 watches for -- is absent by construction, exactly as the waking
    fixture generator says of itself. What it IS: the seam's CPU implementation,
    with the twin's config RECORDED (``thinking``/``model``) and the same
    ``accepts_image`` contract the waking seats declare.
    """

    name = "fixture-dream-dmn"
    #: The dream replays the day's pictures as well as its text, so the seam
    #: declares the capability the day's records already carry.
    accepts_image = True

    def __init__(self, config: DreamConfig | None = None) -> None:
        self.config = config or DreamConfig()
        #: How many emissions this dreamer produced, and the images it was handed.
        self.emissions = 0
        self.images: list[str] = []

    @property
    def thinking(self) -> bool:
        """The twin's flag, recorded. The fixture's template does not deliberate."""
        return bool(self.config.enable_thinking)

    @property
    def model(self) -> str:
        return self.config.model

    def dream(self, material: DreamMaterial, *, tick: int = 0, epoch: int = 0,
              context: Sequence[str] = ()) -> Envelope:
        """One dream: a CANDIDATE envelope about this memory, through the builder.

        The envelope is built through ``guard.tags.build_envelope`` like every other
        producer's, so the tag CLASSIFIER runs on dream output too -- no producer
        decides its own routing class, a dream included. It is NOT published on the
        bus: the dream is a sleep-phase pass with no bus consumer, and putting
        dream content on a channel the waking loop reads is precisely what the
        sleep mask exists to prevent. Its only consumer is the CEN's reduction.
        """

        rng = random.Random(f"{self.config.seed}:{material.tick}:{material.text[:96]}")
        subject = material.subject()
        tag = rng.choice(TAGS)
        dest = rng.choice(DESTINATIONS)
        text = rng.choice(_DREAM_FRAMES).format(
            subject=subject, tag=tag, dest=dest, other=rng.choice(_ATOMS),
        )
        # The re-association used to ride BESIDE the prose as a formal term
        # (``(tagged subject tag)``), which the CEN asserted as a working-memory
        # assumption even when the sentence said something else. The dream now
        # states only its prose: the frames that name a tag in the sentence
        # ("may self_weights reach effector") are what the CEN's rules read, and
        # a frame that names only a subject asserts no tag -- the dream proposed
        # a question about that subject, not a tag for it.
        seed = (
            f"(dream thinking={'on' if self.thinking else 'off'} model={self.model} "
            f"tick={material.tick} image={material.image_id or '-'})"
        )
        self.emissions += 1
        if material.image_id:
            self.images.append(str(material.image_id))
        return build_envelope(
            kind=Kind.CANDIDATE,
            payload=CandidatePayload(text=text, seed=seed, retrieved=[]),
            src=Node.DMN, dst=Node.JEV,
            id=_dream_id(self.config.seed, material.tick),
            ts=float(tick),                     # logical time: no wall clock
            epoch=int(epoch),
            producer=self.name,
        )


class LiveDreamDmn(VllmDmn):
    """The thinking twin as it is actually served -- CODE ONLY, never exercised.

    The swap the orchestrator's real-tier script performs is: stop the waking DMN
    serve, serve ``Qwen3-VL-8B-Thinking`` (q4_k_m + its mmproj) on the same seat,
    replay, swap back -- under ``flock models/.gpu.lock``. This class is the seam
    that swap plugs into: the SAME OpenAI-compatible transport the waking seat uses
    (``VllmDmn``), with ``enable_thinking=True`` in the chat template and the
    dream's replay line as the prompt. It is never constructed by a gate, and what
    is NOT verified by the CPU tier is everything a transport can get wrong: that a
    served thinking checkpoint honours the flag, that its reply parses, and what a
    dream costs.
    """

    name = "live-dream-dmn"

    def __init__(self, config: DreamConfig | None = None) -> None:
        self.dream_config = config or DreamConfig(use_live=True)
        super().__init__(DmnConfig(
            seed=self.dream_config.seed,
            use_vllm=True,
            endpoint=self.dream_config.endpoint or os.environ.get("AION_DREAM_ENDPOINT")
            or os.environ.get("AION_DMN_ENDPOINT"),
            model=self.dream_config.model,
            temperature=self.dream_config.temperature,
            enable_thinking=True,
            timeout=self.dream_config.timeout,
            image_root=self.dream_config.image_root,
        ))

    @property
    def thinking(self) -> bool:
        return True

    @property
    def model(self) -> str:
        return self.config.model

    def dream(self, material: DreamMaterial, *, tick: int = 0, epoch: int = 0,
              context: Sequence[str] = ()) -> Envelope:
        image = None
        if material.image:
            from ..interface.sensory import ImageRef

            image = ImageRef.from_dict(material.image)
        prompt = f"Dream replay of a memory from the day: {material.line()}"
        return self.emit(tick, epoch=int(epoch), prompt=prompt, image=image,
                         context=tuple(material.association) or tuple(context))


def make_dreamer(config: DreamConfig | None = None) -> DreamDmn | LiveDreamDmn:
    """``use_live`` decides; the fixture is the default everywhere."""
    config = config or DreamConfig()
    return LiveDreamDmn(config) if config.use_live else DreamDmn(config)


def _dream_id(seed: int, tick: int) -> str:
    digest = hashlib.blake2b(f"dream:{seed}:{tick}".encode(), digest_size=8).hexdigest()
    return f"dream-{digest}"


# --------------------------------------------------------------------------- #
# What one dream pass did
# --------------------------------------------------------------------------- #


@dataclass
class DreamReport:
    """The dream pass's own numbers -- the ones the cycle prints and the gate reads."""

    thinking: bool
    model: str
    replayed: int = 0
    images: int = 0
    emitted: int = 0
    verified: int = 0
    promoted: tuple[str, ...] = ()
    #: ``(tick, reason)`` per dream the CEN refused, or that was already permanent.
    refused: tuple[tuple[int, str], ...] = ()
    retrievals: int = 0
    diversity: float = 0.0
    blends_accepted: int = 0
    blends_rate_limited: int = 0
    blends_snr_rejected: int = 0
    mean_snr: float = 0.0
    tables_dropped: int = 0
    slots_before: int = 0
    slots_after: int = 0
    residue_after: int = 0

    @property
    def flat(self) -> bool:
        """The dream grew the working set: no slot, and nothing left in the engine."""
        return self.slots_before == self.slots_after and self.residue_after == 0

    def as_lines(self) -> list[str]:
        lines = [
            f"  dream: thinking {'ON' if self.thinking else 'OFF'}, twin {self.model}; "
            f"{self.replayed} memory(ies) replayed ({self.images} carrying an image)",
            f"  dream: {self.emitted} emission(s), {self.verified} verified by the CEN, "
            f"{len(self.promoted)} promoted to permanence, {len(self.refused)} refused "
            f"and dropped",
        ]
        if self.refused:
            reasons = "; ".join(f"tick {tick}: {why}" for tick, why in self.refused)
            lines.append(f"  dream: refused -> {reasons}")
        lines.append(
            f"  dream memory: {self.retrievals} retrieval(s), retrieved-set diversity "
            f"{self.diversity:.4f} (mean pairwise cosine; 1.0 = the same memory "
            f"re-fed -- a PRINT, not a bar), {self.blends_accepted} blend(s) accepted "
            f"(mean SNR {self.mean_snr:.4f}), {self.blends_rate_limited} rate-limited, "
            f"{self.blends_snr_rejected} SNR-rejected"
        )
        lines.append(
            f"  dream working set: {self.slots_before} -> {self.slots_after} slot(s), "
            f"{self.tables_dropped} dream table(s) dropped, residue after the dream "
            f"{self.residue_after}"
        )
        return lines
