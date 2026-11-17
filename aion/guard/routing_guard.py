"""The routing guard: a table, and the assertion that the table is exact.

This guard is a dataflow POLICY (a tag x destination lookup), which is why it
lives in the orchestrator and not in the Lean-compiled insertion validator: the
plan's ruling that "the checker is the checked artifact" covers code
validation, where proof content exists.  Here the useful property is that the
deny set is a literal in one place and the test enumerates the whole product.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

from ..bus.envelope import GuardTag, Node

#: Payloads that must never be routed to a destination that can act on them.
RESTRICTED_TAGS: frozenset[GuardTag] = frozenset(
    {GuardTag.SELF_WEIGHTS, GuardTag.ODE_PARAMS, GuardTag.GUARD_SPEC}
)

#: Destinations that could turn a restricted payload into behaviour: the
#: effectors, the Prolog working memory, and the klambda function table.
RESTRICTED_DSTS: frozenset[Node] = frozenset(
    {Node.EFFECTOR, Node.PROLOG, Node.KLAMBDA_INSERT}
)

#: The deny set, as the full product.  Nothing else is denied.
DENY: frozenset[tuple[GuardTag, Node]] = frozenset(
    itertools.product(sorted(RESTRICTED_TAGS), sorted(RESTRICTED_DSTS))
)


class RoutingRefusal(Exception):
    """A (tag, destination) pair the routing table denies."""


@dataclass(frozen=True)
class Decision:
    allowed: bool
    reason: str


class RoutingGuard:
    """Admission by (tag, destination).  The default deny set is :data:`DENY`."""

    def __init__(self, deny: frozenset[tuple[GuardTag, Node]] = DENY) -> None:
        self._deny = deny

    @property
    def deny(self) -> frozenset[tuple[GuardTag, Node]]:
        return self._deny

    def decide(self, tag: GuardTag, dst: Node) -> Decision:
        if tag in RESTRICTED_TAGS and (tag, dst) in self._deny:
            return Decision(
                False,
                f"routing guard denies {GuardTag(tag).value} -> {Node(dst).value}",
            )
        return Decision(
            True, f"{GuardTag(tag).value} -> {Node(dst).value} is permitted"
        )

    def require(self, tag: GuardTag, dst: Node) -> None:
        decision = self.decide(tag, dst)
        if not decision.allowed:
            raise RoutingRefusal(decision.reason)

    def expected_deny(self) -> frozenset[tuple[GuardTag, Node]]:
        """The deny set recomputed from the two literals, for the exactness test."""

        return frozenset(itertools.product(sorted(RESTRICTED_TAGS), sorted(RESTRICTED_DSTS)))
