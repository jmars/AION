"""The sensory encoder: human/object input becomes ONE thing, an ODE stimulus.

Two rules decide this file, and both are structural rather than stylistic:

1. **Sensory input reaches the core loop ONLY through the ODE.** There is no
   channel from ``SENSORY`` to ``DMN`` or ``CEN`` (``aion.bus.channels``), and
   this module has no method that would build such an envelope. The encoder's
   product is a :class:`Stimulus` -- a vector plus the structured payload carried
   alongside it for provenance -- and the only envelope it can emit is
   ``SENSORY -> ODE`` on the ``sensory`` channel.
2. **The embedder is a SEAM, not an implementation.** The CPU tier embeds with
   ``aion.memory.search.hashing_embed`` folded onto ``STIMULUS_DIM``; the real
   tier replaces the ``embed`` callable with the DMN's input encoder. Nothing
   else in this file knows how many dimensions the real encoder has, so the swap
   is one argument.

A structured payload (a dict, a list, an s-expression string) is passed THROUGH
untouched: the plan's "structured-payload passthrough" means the encoder does not
flatten an incoming object into a sentence -- the object stays available to the
ODE's consumers at the far end of the loop, and its text projection is only what
the stimulus vector is computed from.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from ..bus.envelope import Envelope, GuardTag, Kind, Node
from ..guard.tags import build_envelope
from ..memory.search import EMBED_DIM, hashing_embed

__all__ = [
    "STIMULUS_DIM",
    "SensoryError",
    "SensoryEncoder",
    "Stimulus",
    "combine",
    "encode",
    "text_of",
]

#: The ODE's stimulus width (``aion.regulator.ode.DEFAULT_STIMULUS_DIM``).
STIMULUS_DIM = 8

#: The clamps the ODE applies to a stimulus, applied here too so a malformed
#: input is caught at the interface rather than silently saturated downstream.
STIMULUS_CLAMP = 4.0


class SensoryError(ValueError):
    """The encoder was handed something it cannot encode."""


def text_of(obj: Any) -> str:
    """The text projection of any sensory object (deterministic, total).

    Strings are themselves; mappings and sequences are rendered in a stable
    order; anything else uses ``repr``. This is what the embedding is computed
    from -- never what crosses the bus.
    """

    if isinstance(obj, str):
        return obj
    if isinstance(obj, bytes):
        return obj.decode("utf-8", "replace")
    if isinstance(obj, dict):
        return " ".join(f"{key}={text_of(value)}" for key, value in sorted(obj.items(), key=lambda kv: str(kv[0])))
    if isinstance(obj, Sequence):
        return " ".join(text_of(item) for item in obj)
    return repr(obj)


def _normalise(vector: Sequence[float], step: int) -> tuple[float, ...]:
    """Fold ``EMBED_DIM`` embedding coordinates onto ``dim`` and clamp."""

    folded: list[float] = []
    for start in range(0, len(vector), step):
        block = vector[start : start + step]
        # A hashing embedding is unit-L2 over EMBED_DIM coordinates, so a block
        # sum is ~0 in the mean and ~O(1) once scaled back up; the scale factor
        # is what puts the fold in the ODE's stimulus range.
        folded.append(float(sum(block)) * 3.0)
    return tuple(
        round(min(STIMULUS_CLAMP, max(-STIMULUS_CLAMP, float(value))), 9)
        for value in folded
    )


@dataclass(frozen=True)
class Stimulus:
    """What the interface hands the ODE: one vector and the object it came from."""

    vector: tuple[float, ...]
    text: str
    passthrough: Any = None
    #: The ids of the objects this stimulus was built from: one for a single
    #: object, EVERY member of a burst (a thalamic burst is one stimulus and its
    #: provenance is not allowed to lie about how many things it carries).
    parents: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if len(self.vector) != STIMULUS_DIM:
            raise SensoryError(
                f"a stimulus is {STIMULUS_DIM}-dimensional, got {len(self.vector)}"
            )
        for value in self.vector:
            if not math.isfinite(value):
                raise SensoryError(f"non-finite stimulus component: {value!r}")

    def as_payload(self) -> dict[str, Any]:
        """The ``SensoryPayload`` body: the vector plus the passthrough object."""

        return {
            "stimulus": list(self.vector),
            "payload": self.passthrough if self.passthrough is not None else self.text,
        }


class SensoryEncoder:
    """Embed + passthrough. The only envelope it emits is ``SENSORY -> ODE``."""

    #: Destinations this station can never address (there is no channel for them).
    FORBIDDEN_DESTINATIONS: tuple[Node, ...] = (Node.DMN, Node.CEN, Node.PROLOG)

    def __init__(
        self,
        dim: int = STIMULUS_DIM,
        *,
        embed: Callable[[str], Any] | None = None,
        embed_dim: int = EMBED_DIM,
    ) -> None:
        if dim != STIMULUS_DIM:
            raise SensoryError(
                f"the ODE's stimulus width is {STIMULUS_DIM}; a different dim here "
                f"would need the regulator's u layout changed ({dim} asked)"
            )
        self.dim = int(dim)
        self._embed = embed if embed is not None else (lambda text: hashing_embed(text, embed_dim))
        self.embed_dim = int(embed_dim)
        self._step = max(1, math.ceil(self.embed_dim / self.dim))

    def encode(self, obj: Any) -> Stimulus:
        """One object -> one :class:`Stimulus` (deterministic in the object)."""

        text = text_of(obj)
        if not text:
            raise SensoryError("an empty object carries no stimulus")
        raw = list(self._embed(text))
        if not raw:
            raise SensoryError("the embedder returned no coordinates")
        # Pad or truncate to the declared embedding width before folding, so a
        # swapped embedder of a different width still yields STIMULUS_DIM values.
        if len(raw) < self.embed_dim:
            raw.extend([0.0] * (self.embed_dim - len(raw)))
        else:
            raw = raw[: self.embed_dim]
        return Stimulus(vector=_normalise(raw, self._step), text=text, passthrough=obj)

    def to_envelope(
        self,
        stimulus: Stimulus,
        *,
        id: str,
        ts: float,
        epoch: int,
        producer: str = "sensory",
        dst: Node = Node.ODE,
    ) -> Envelope:
        """The interface layer's ONE outbound edge. Anything else is refused here."""

        if dst in self.FORBIDDEN_DESTINATIONS:
            raise SensoryError(
                f"sensory input may not be addressed to {Node(dst).value}: it reaches "
                f"the core loop only through the ODE (no such channel exists)"
            )
        if dst is not Node.ODE:
            raise SensoryError(f"the sensory channel admits SENSORY -> ODE only, not {Node(dst).value}")
        return build_envelope(
            kind=Kind.SENSORY,
            payload=stimulus.as_payload(),
            src=Node.SENSORY,
            dst=dst,
            id=id,
            ts=ts,
            epoch=epoch,
            producer=producer,
            declared=GuardTag.EXTERNAL,
        )


def encode(obj: Any, *, dim: int = STIMULUS_DIM) -> Stimulus:
    """Module-level convenience: one object, one stimulus."""

    return SensoryEncoder(dim).encode(obj)


def combine(
    stimuli: Sequence[Stimulus],
    *,
    passthrough: Any = None,
    parents: tuple[str, ...] | None = None,
) -> Stimulus:
    """A BURST, as one stimulus: the component-wise mean of its members.

    The channel carries one vector per tick, so several events that arrive
    together cross as one stimulus rather than being forwarded one by one. The
    mean is a legitimate point of the same space (every component is already in
    the encoder's clamp), and the burst's provenance is explicit: ``parents``
    defaults to every member's ``text`` so nothing is silently dropped.
    """

    if not stimuli:
        raise SensoryError("a burst needs at least one stimulus")
    count = float(len(stimuli))
    vector = tuple(
        round(
            min(
                STIMULUS_CLAMP,
                max(-STIMULUS_CLAMP, sum(item.vector[index] for item in stimuli) / count),
            ),
            9,
        )
        for index in range(STIMULUS_DIM)
    )
    text = " || ".join(item.text for item in stimuli)
    if parents is None:
        parents = tuple(item.text for item in stimuli)
    return Stimulus(vector=vector, text=text, passthrough=passthrough, parents=parents)
