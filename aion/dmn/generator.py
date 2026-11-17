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
``{text, terms, seed, retrieved}``.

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
import urllib.request
from dataclasses import dataclass
from typing import Sequence

from aion.bus.envelope import CandidatePayload, Envelope, Kind, Node
from aion.guard.tags import build_envelope

from aion.cen.translate import DESTINATIONS, TAGS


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

    def __init__(self, config: DmnConfig | None = None):
        self.config = config or DmnConfig()
        self._emitted = 0

    def emit(self, tick: int, *, retrieved: Sequence[int] = (),
             epoch: int = 0, dst: Node = Node.JEV) -> Envelope:
        """One deterministic CANDIDATE envelope for ``tick``."""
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
        terms = [f"(tagged {subject} {_tag_of(tag_phrase)})"] if tag_phrase else []
        self._emitted += 1
        return build_envelope(
            kind=Kind.CANDIDATE,
            payload=CandidatePayload(text=text, terms=terms,
                                     seed=f"(dmn-seed {self.config.seed} {tick})",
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


def _tag_of(phrase: str) -> str:
    """Map a generated prose phrase back onto the guard's tag vocabulary."""
    folded = phrase.replace(" ", "_")
    if folded in TAGS:
        return folded
    return {"an_invariant": "invariant", "derived_evidence": "derived",
            "external_material": "external"}.get(folded, "derived")


def _envelope_id(seed: int, tick: int) -> str:
    digest = hashlib.blake2b(f"{seed}:{tick}".encode(), digest_size=8).hexdigest()
    return f"dmn-{digest}"


class VllmDmn:
    """The real generator slot: OpenAI-compatible vLLM, hot sampling. UNEXERCISED.

    No test in this unit constructs one against a live endpoint. What is written
    down: the request (``temperature=1.0``, ``enable_thinking=False``,
    ``loop_count=1``), the endpoint and model from the environment, and the
    parser that turns the reply into a :class:`CandidatePayload`. What is NOT
    verified: that a served checkpoint honours those flags, that the reply is
    JSON, or anything about its cost and novelty.
    """

    name = "vllm-dmn"

    def __init__(self, config: DmnConfig | None = None):
        self.config = config or DmnConfig.from_env()
        self.endpoint = self.config.endpoint or os.environ.get("AION_DMN_ENDPOINT")

    def request_body(self, prompt: str, retrieved: Sequence[int]) -> dict:
        return {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": (
                    "You are the DMN. Emit one associative candidate as JSON: "
                    '{"text": "...", "terms": ["(tagged subject tag)", ...]}.')},
                {"role": "user", "content": prompt or
                 f"retrieved slots: {list(retrieved)}"},
            ],
            "temperature": self.config.temperature,
            "max_tokens": 256,
            "chat_template_kwargs": {
                "enable_thinking": self.config.enable_thinking,
                "loop_count": self.config.loop_count,
            },
        }

    def emit(self, tick: int, *, retrieved: Sequence[int] = (),
             epoch: int = 0, dst: Node = Node.JEV, prompt: str = "") -> Envelope:
        if not self.endpoint:
            raise DmnUnavailable(
                "VllmDmn has no endpoint: set AION_DMN_ENDPOINT (this unit makes "
                "no network call)")
        body = json.dumps(self.request_body(prompt, retrieved)).encode()
        request = urllib.request.Request(
            self.endpoint.rstrip("/") + "/v1/chat/completions", data=body,
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(request, timeout=self.config.timeout) as reply:
            data = json.loads(reply.read().decode())
        content = data["choices"][0]["message"]["content"]
        candidate = json.loads(content) if content.strip().startswith("{") else \
            {"text": content, "terms": []}
        return build_envelope(
            kind=Kind.CANDIDATE,
            payload=CandidatePayload(text=candidate.get("text", ""),
                                     terms=list(candidate.get("terms") or ()),
                                     seed=f"(dmn-vllm {tick})",
                                     retrieved=list(retrieved)),
            src=Node.DMN, dst=dst,
            id=_envelope_id(self.config.seed, tick),
            ts=float(tick), epoch=epoch, producer=self.name,
        )


def make_generator(config: DmnConfig | None = None) -> FixtureDmn | VllmDmn:
    """``use_vllm`` decides; the fixture generator is the default everywhere."""
    config = config or DmnConfig()
    return VllmDmn(config) if config.use_vllm else FixtureDmn(config)
