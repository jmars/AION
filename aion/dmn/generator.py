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
import re
import time
import urllib.request
from dataclasses import dataclass
from typing import Any, Sequence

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
        terms = [f"(tagged {subject} {_tag_of(tag_phrase)})"] if tag_phrase else []
        seed = f"(dmn-seed {self.config.seed} {tick})"
        if context:
            seed = f"{seed}|assoc:{len(context)}:{context[0][:60]}"
        self._emitted += 1
        return build_envelope(
            kind=Kind.CANDIDATE,
            payload=CandidatePayload(text=text, terms=terms,
                                     seed=seed,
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
            "bad_terms": 0,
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
                    '{"text": "...", "terms": ["(tagged subject tag)", ...]}.')},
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
            candidate = {"text": _strip_fence(content), "terms": []}
        else:
            self.stats["parsed"] += 1
        # A model is not trusted to emit the BUS's syntax. MEASURED on the live
        # DMN at temp 1.0: it answered `"terms": ["external", "render", ...]` --
        # bare words, which `CandidatePayload` refuses (and rightly: the term is
        # the guard's input). The host drops what is not a `(tagged subj tag)`
        # s-expression and COUNTS the drop, instead of letting one malformed
        # reply abort a session.
        kept = [term for term in candidate.get("terms") or () if _TERM_RE.match(term.strip())]
        self.stats["bad_terms"] = self.stats.get("bad_terms", 0) + (
            len(candidate.get("terms") or ()) - len(kept))
        candidate["terms"] = kept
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


_FENCE_LINE = re.compile(r"^```[a-zA-Z]*\s*$", re.M)
#: The one term shape the bus accepts from a candidate: ``(tagged subject tag)``
#: over the guard's vocabulary. Mirrors ``cen.translate.parse_term``.
_TERM_RE = re.compile(r"^\(\s*tagged\s+[a-z][A-Za-z0-9_]*\s+[a-z_]+\s*\)$")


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
    return {"text": str(data.get("text") or ""),
            "terms": [str(term) for term in (data.get("terms") or ())]}


def make_generator(config: DmnConfig | None = None) -> FixtureDmn | VllmDmn:
    """``use_vllm`` decides; the fixture generator is the default everywhere."""
    config = config or DmnConfig()
    return VllmDmn(config) if config.use_vllm else FixtureDmn(config)
