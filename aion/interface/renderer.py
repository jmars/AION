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
    "LiveRenderer",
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


class LiveRenderer(Renderer):
    """The renderer seat, ON DEMAND: formal lines are buffered, prose is asked for later.

    Why it buffers instead of calling out inside ``present``: the plan's VRAM rule
    (MEASURED, ``real/llamacpp/seat-configs.md``) is that the renderer's ~6.0 GiB
    does NOT fit beside the DMN (7.46) and CEN (5.78) on a 15.9 GiB card, so the
    seat is up only for render events and stopped after. A per-envelope call would
    mean a load per tick; a BATCH does not. ``present`` therefore keeps every
    property the base class enforces -- formal kinds only, the ``RESTRICTED``
    banner, no return channel -- and appends the formal body to ``pending``; the
    run brings the seat up, drains the batch through :meth:`flush`, and stops it.

    A RESTRICTED envelope is rendered FORMALLY and never buffered: the banner's
    "(not narrated as prose)" is then true of the live path as well as the CPU
    one (MEASURED: asked to narrate a ``self_weights`` payload, the seat wrote a
    description of a weight vector -- the laundering the banner prevents).

    With no endpoint the class is inert (``flush`` returns nothing), which is what
    makes it safe as a default-off flag: the CPU tier never constructs it.
    """

    def __init__(self, *, endpoint: str | None = None, model: str = "renderer",
                 timeout: float = 300.0, max_items: int = 8):
        super().__init__()
        self.endpoint = endpoint
        self.model = model
        self.timeout = float(timeout)
        self.max_items = int(max_items)
        self.pending: list[dict[str, str]] = []
        self.prose: list[str] = []
        self.failures: int = 0
        self.restricted_formal: int = 0

    def present(self, envelope: Envelope) -> str:
        line = super().present(envelope)
        body, meta = _formal_body(envelope)
        # A RESTRICTED envelope is NOT buffered for narration. The base class's
        # banner says "(reception without reduction; not narrated as prose)" and
        # MEASURED this matters: asked to render a `self_weights` payload, the
        # seat answered "This is a weight vector representing coefficients for a
        # linear combination of features..." -- exactly the laundry the banner
        # exists to prevent. The human sees the class and the formal body, never
        # a prose wrapper that could make weights read as narrative.
        if envelope.tag in RESTRICTED_TAGS:
            self.restricted_formal += 1
            return line
        if len(self.pending) < self.max_items:
            self.pending.append({
                "body": body,
                "form": meta["form"],
                "src": envelope.src.value,
                "tag": GuardTag(envelope.tag).value,
                "restricted": str(envelope.tag in RESTRICTED_TAGS).lower(),
            })
        return line

    def flush(self) -> list[str]:
        """Ask the seat for one sentence of prose per buffered formal line."""

        if not self.endpoint or not self.pending:
            return []
        import json
        import urllib.request

        out: list[str] = []
        for item in self.pending:
            banner = (f"This item is classed {item['tag']} (restricted: "
                      f"{item['restricted']}); name that class plainly.\n"
                      if item["restricted"] == "true" else "")
            body = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": (
                        "You render formal results as prose for a human reader. "
                        "One or two sentences. Do not add facts, do not reason, "
                        "do not ask questions.")},
                    {"role": "user", "content": banner + item["body"]},
                ],
                "temperature": 0.5,
                "max_tokens": 160,
            }
            request = urllib.request.Request(
                self.endpoint.rstrip("/") + "/v1/chat/completions",
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json"}, method="POST")
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as reply:
                    data = json.loads(reply.read().decode())
                text = str(data["choices"][0]["message"].get("content") or "").strip()
            except Exception:                      # noqa: BLE001 - a dead seat is counted
                self.failures += 1
                continue
            out.append(text)
            self.prose.append(text)
        self.pending = []
        return out

    def summary(self) -> dict[str, int]:
        base = super().summary()
        base.update({"pending": len(self.pending), "prose": len(self.prose),
                     "live_failures": self.failures,
                     "restricted_formal_only": self.restricted_formal})
        return base
