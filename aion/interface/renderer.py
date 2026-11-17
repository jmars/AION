"""The renderer: formal envelopes in, prose out, and nothing back in.

Three properties, each one structural rather than promised:

1. **Formal only.** The renderer accepts the payload kinds that ARE formal terms
   or numbers -- an ``INVARIANT`` s-expr, a ``CMD``, a ``PROLOG_RESULT``, a
   ``GATE_DECISION``, a ``RENDER_TEXT`` already rendered. It REFUSES a
   ``CANDIDATE`` (the DMN's associative prose) or a raw ``SENSORY`` payload: the
   renderer must not become a second path from the generator to the human.
2. **No return channel.** ``aion.bus.channels`` has no edge leaving ``RENDER``,
   so there is nothing to send a reply on -- the plan's "renderer output goes to
   the human, never back into the core loop" is a property of the channel table,
   and :func:`assert_no_return_channel` re-derives it from that table.
3. **No silent laundering.** The routing guard deliberately PERMITS a restricted
   tag to reach the renderer (``Kernel/Guarded.lean:188`` -- reception without
   reduction is legal). That makes the renderer the one place restricted content
   can still surface, so a restricted envelope is rendered behind an explicit
   ``RESTRICTED`` banner naming its tag: the human sees what class of thing they
   were shown, and no formal-looking wrap can make weights read as narrative.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..bus.channels import CHANNELS
from ..bus.envelope import (
    Envelope,
    GuardTag,
    Kind,
    Node,
    payload_of_kind,
)
from ..guard.routing_guard import RESTRICTED_TAGS

__all__ = [
    "FORMAL_KINDS",
    "Renderer",
    "RendererError",
    "assert_no_return_channel",
    "render_envelope",
]

#: The payload kinds the renderer will speak.  Prose-shaped input is absent on
#: purpose: the DMN's candidate text is the one thing it must never narrate.
FORMAL_KINDS: frozenset[Kind] = frozenset(
    {
        Kind.INVARIANT,
        Kind.CMD,
        Kind.PROLOG_RESULT,
        Kind.GATE_DECISION,
        Kind.RENDER_TEXT,
    }
)


class RendererError(ValueError):
    """An envelope the renderer refuses to narrate."""


def assert_no_return_channel() -> None:
    """Raise unless the channel table really has no edge leaving RENDER."""

    for channel in CHANNELS.values():
        for src, dst, kind in channel.admits:
            if src is Node.RENDER:
                raise AssertionError(
                    f"channel {channel.name!r} admits {src.value}->{dst.value}:{kind.value}; "
                    f"the renderer must have no outbound edge"
                )


def _formal_body(envelope: Envelope) -> tuple[str, dict[str, Any]]:
    kind = envelope.kind
    if kind not in FORMAL_KINDS:
        raise RendererError(
            f"the renderer takes formal envelopes only; {kind.value} is not one "
            f"(the DMN's prose reaches the human through the CEN's formal result, "
            f"never directly)"
        )
    payload = payload_of_kind(kind, envelope.payload)
    if kind is Kind.INVARIANT:
        return payload.sexpr, {"form": "invariant"}
    if kind is Kind.CMD:
        return payload.sexpr, {"form": "command"}
    if kind is Kind.PROLOG_RESULT:
        bindings = ", ".join(f"{key}={value}" for key, value in sorted(payload.bindings.items()))
        body = "answered" if payload.ok else "no proof"
        return f"{body} [{bindings}]", {"form": "proof", "ok": payload.ok}
    if kind is Kind.GATE_DECISION:
        return (
            f"gate g={payload.g:.3f} tau={payload.tau_ms:.1f}ms route={payload.route.value} "
            f"mask={payload.sensory_mask}",
            {"form": "decision"},
        )
    return payload.text, {"form": "text"}


@dataclass
class Renderer:
    """Renders formal envelopes to a human sink.  Never publishes anything."""

    sink: list[str] = field(default_factory=list)
    rendered: int = 0
    refused: int = 0
    restricted_seen: int = 0

    def __post_init__(self) -> None:
        assert_no_return_channel()

    def present(self, envelope: Envelope) -> str:
        """One envelope -> the line the human reads (and records it)."""

        if not isinstance(envelope, Envelope):
            self.refused += 1
            raise RendererError(f"not an envelope: {type(envelope).__name__}")
        if envelope.dst is not Node.RENDER:
            self.refused += 1
            raise RendererError(
                f"the renderer reads envelopes addressed to RENDER, got {envelope.dst.value}"
            )
        try:
            body, meta = _formal_body(envelope)
        except RendererError:
            self.refused += 1
            raise
        line = body
        if envelope.tag in RESTRICTED_TAGS:
            self.restricted_seen += 1
            line = (
                f"[RESTRICTED:{GuardTag(envelope.tag).value}] {body} "
                f"(reception without reduction; not narrated as prose)"
            )
        line = f"{line}  <- {envelope.src.value} {meta['form']}"
        self.sink.append(line)
        self.rendered += 1
        return line

    def present_all(self, envelopes: list[Envelope]) -> list[str]:
        return [self.present(envelope) for envelope in envelopes]

    def drain(self) -> list[str]:
        """Everything the human was shown since the last drain (the output path)."""

        out, self.sink = list(self.sink), []
        return out

    def summary(self) -> dict[str, int]:
        return {
            "rendered": self.rendered,
            "refused": self.refused,
            "restricted": self.restricted_seen,
        }


def render_envelope(envelope: Envelope, renderer: Renderer | None = None) -> str:
    return (renderer or Renderer()).present(envelope)
