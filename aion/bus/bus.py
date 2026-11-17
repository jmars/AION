"""The asyncio bus: admission is a decision, and a refusal is an exception.

Publish order of checks, each of which raises :class:`BusRefusal` (never a log
line and a ``return``):

1. the object is an :class:`Envelope`;
2. its kind, payload and tag are the typed things the registry defines -- this is
   the check that catches a hand-built envelope (``model_construct``) that
   skipped validation;
3. the channel exists and admits this exact (src, dst, kind) edge;
4. the routing guard admits (tag, dst);
5. ``epoch`` is monotonic per source, so a stale producer cannot rewind time.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

from ..guard.routing_guard import RoutingGuard
from .channels import CHANNELS, Channel, UnknownChannel
from .envelope import PAYLOAD_MODELS, Envelope, GuardTag, Kind, Node

Callback = Callable[[Envelope], Any]


class BusRefusal(Exception):
    """A publish the bus refused.  It is an exception, not a metric."""


@dataclass
class Subscription:
    channel: str
    callback: Callback
    _bus: "Bus" = field(repr=False)
    active: bool = True

    def cancel(self) -> None:
        if self.active:
            self._bus._unsubscribe(self)
            self.active = False


class Bus:
    """A typed, tagged, epoch-monotonic publish/subscribe bus."""

    def __init__(
        self,
        *,
        routing_guard: RoutingGuard | None = None,
        channels: Mapping[str, Channel] | None = None,
    ) -> None:
        self._guard = routing_guard if routing_guard is not None else RoutingGuard()
        self._channels: dict[str, Channel] = dict(channels or CHANNELS)
        self._subscribers: dict[str, list[Subscription]] = {
            name: [] for name in self._channels
        }
        self._last_epoch: dict[Node, int] = {}
        self.counts: dict[str, int] = {name: 0 for name in self._channels}
        self.refused: int = 0
        self.last_refusal: str | None = None

    # -- subscription ------------------------------------------------------ #

    @property
    def channel_names(self) -> tuple[str, ...]:
        return tuple(self._channels)

    def subscribe(self, channel: str, callback: Callback) -> Subscription:
        try:
            self._channels[channel]
        except KeyError:
            raise UnknownChannel(
                f"unknown channel {channel!r}; known channels: "
                f"{', '.join(self._channels)}"
            ) from None
        subscription = Subscription(channel=channel, callback=callback, _bus=self)
        self._subscribers[channel].append(subscription)
        return subscription

    def _unsubscribe(self, subscription: Subscription) -> None:
        try:
            self._subscribers[subscription.channel].remove(subscription)
        except ValueError:
            pass

    def subscriber_count(self, channel: str) -> int:
        return len(self._subscribers[channel])

    # -- publishing -------------------------------------------------------- #

    @property
    def total(self) -> int:
        return sum(self.counts.values())

    def _refuse(self, reason: str) -> None:
        self.refused += 1
        self.last_refusal = reason
        raise BusRefusal(reason)

    async def publish(self, channel: str, envelope: Envelope) -> None:
        if not isinstance(envelope, Envelope):
            self._refuse(
                f"not an envelope: {type(envelope).__name__} "
                f"(every crossing must be a typed Envelope)"
            )

        kind = envelope.kind
        if not isinstance(kind, Kind):
            self._refuse(f"untyped envelope: unknown kind {kind!r}")
        model = PAYLOAD_MODELS.get(kind)
        if model is None or not isinstance(envelope.payload, model):
            self._refuse(
                f"untyped envelope: payload is not a validated {kind.value} "
                f"(got {type(envelope.payload).__name__})"
            )
        if not isinstance(envelope.tag, GuardTag):
            self._refuse(f"untagged envelope: unknown tag {envelope.tag!r}")

        if channel not in self._channels:
            self._refuse(
                f"unknown channel {channel!r}; known channels: "
                f"{', '.join(self._channels)}"
            )
        if not self._channels[channel].admits_envelope(envelope):
            self._refuse(
                f"channel {channel!r} does not admit "
                f"{envelope.src.value}->{envelope.dst.value}:{kind.value}"
            )

        decision = self._guard.decide(envelope.tag, envelope.dst)
        if not decision.allowed:
            self._refuse(decision.reason)

        last = self._last_epoch.get(envelope.src)
        if last is not None and envelope.epoch < last:
            self._refuse(
                f"non-monotonic epoch for {envelope.src.value}: "
                f"{envelope.epoch} after {last}"
            )
        self._last_epoch[envelope.src] = envelope.epoch

        self.counts[channel] = self.counts.get(channel, 0) + 1
        for subscription in list(self._subscribers.get(channel, ())):
            result = subscription.callback(envelope)
            if inspect.isawaitable(result):
                await result
