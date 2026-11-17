"""Named channels: the fixed (src, dst, kind) sets the bus will carry.

A channel is an admission table, not a topic.  ``dmn_out`` exists because
DMN->JEV CANDIDATE is a legal edge and nothing else is; the channel refuses a
type that the topology does not have, so a new wire is a visible edit to this
file rather than an accident in a producer.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

from .envelope import Envelope, Kind, Node


class UnknownChannel(Exception):
    """No channel by that name."""


@dataclass(frozen=True)
class Channel:
    """One named channel and the fixed set of edges it admits."""

    name: str
    admits: frozenset[tuple[Node, Node, Kind]]

    def admits_envelope(self, envelope: Envelope) -> bool:
        return (envelope.src, envelope.dst, envelope.kind) in self.admits

    def describe(self) -> str:
        edges = sorted(
            f"{src.value}->{dst.value}:{kind.value}" for src, dst, kind in self.admits
        )
        return f"{self.name} admits {', '.join(edges)}"


def _channel(name: str, edges: list[tuple[Node, Node, Kind]]) -> Channel:
    return Channel(name=name, admits=frozenset(edges))


#: The eight channels.  Every published envelope must match one of these edges --
#: there is no "everything" channel and no dynamic registration.
CHANNELS: Mapping[str, Channel] = MappingProxyType(
    {
        # The interface layer's only way in: sensory -> ODE.  There is no channel
        # from sensory to DMN or CEN -- the interface rule is structural.
        "sensory": _channel("sensory", [(Node.SENSORY, Node.ODE, Kind.SENSORY)]),
        # The core loop.
        "dmn_out": _channel("dmn_out", [(Node.DMN, Node.JEV, Kind.CANDIDATE)]),
        "jev_out": _channel("jev_out", [(Node.JEV, Node.ODE, Kind.SEMVEC)]),
        "ode_state": _channel(
            "ode_state",
            [
                (Node.ODE, Node.CEN, Kind.GATE_DECISION),
                (Node.ODE, Node.CEN, Kind.CANDIDATE),
            ],
        ),
        "cen_out": _channel(
            "cen_out",
            [
                (Node.CEN, Node.PROLOG, Kind.PROLOG_QUERY),
                (Node.CEN, Node.PROLOG, Kind.PROLOG_ASSERT),
                (Node.CEN, Node.PROLOG, Kind.PROLOG_RETRACT),
                (Node.CEN, Node.DMN, Kind.INVARIANT),
                (Node.CEN, Node.EFFECTOR, Kind.CMD),
                (Node.CEN, Node.RENDER, Kind.RENDER_TEXT),
            ],
        ),
        "prolog_out": _channel(
            "prolog_out", [(Node.PROLOG, Node.CEN, Kind.PROLOG_RESULT)]
        ),
        "effector": _channel("effector", [(Node.CEN, Node.EFFECTOR, Kind.CMD)]),
        "render": _channel("render", [(Node.CEN, Node.RENDER, Kind.RENDER_TEXT)]),
    }
)


def channel_names() -> tuple[str, ...]:
    return tuple(CHANNELS)


def get_channel(name: str) -> Channel:
    try:
        return CHANNELS[name]
    except KeyError:
        raise UnknownChannel(
            f"unknown channel {name!r}; known channels: {', '.join(CHANNELS)}"
        ) from None
