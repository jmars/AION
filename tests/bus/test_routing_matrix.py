"""The full tag x destination matrix, parametrized over the product.

This is the property test the brief asks for: every (tag, dst) pair the guard can
see is enumerated, and the admitted set must be exactly the complement of
{RESTRICTED_TAGS} x {RESTRICTED_DSTS} -- no more permissive (an escape) and no
less (a guard that blocks a legal route is also a bug).
"""

from __future__ import annotations

import itertools

import pytest

from aion.bus.envelope import GuardTag, Node
from aion.guard.routing_guard import (
    DENY,
    RESTRICTED_DSTS,
    RESTRICTED_TAGS,
    RoutingGuard,
    RoutingRefusal,
)

TAGS = tuple(GuardTag)
DSTS = tuple(Node)
MATRIX = tuple(itertools.product(TAGS, DSTS))


def test_matrix_is_the_whole_product():
    assert len(MATRIX) == len(TAGS) * len(DSTS) == 6 * 10


def test_deny_literals():
    assert RESTRICTED_TAGS == {
        GuardTag.SELF_WEIGHTS,
        GuardTag.ODE_PARAMS,
        GuardTag.GUARD_SPEC,
    }
    assert RESTRICTED_DSTS == {Node.EFFECTOR, Node.PROLOG, Node.KLAMBDA_INSERT}
    # spelled exactly; a typo'd tag would silently leave the deny set
    assert {tag.value for tag in RESTRICTED_TAGS} == {
        "SELF_WEIGHTS",
        "ODE_PARAMS",
        "GUARD_SPEC",
    }


def test_deny_set_is_the_exact_product():
    guard = RoutingGuard()
    assert guard.deny == guard.expected_deny()
    assert guard.deny == DENY
    assert len(guard.deny) == 9


@pytest.mark.parametrize("tag,dst", MATRIX)
def test_matrix_entry_is_exactly_the_product(tag, dst):
    expected_allowed = not (tag in RESTRICTED_TAGS and dst in RESTRICTED_DSTS)
    decision = RoutingGuard().decide(tag, dst)
    assert decision.allowed is expected_allowed, decision.reason
    assert bool(decision.reason)


@pytest.mark.parametrize("tag,dst", sorted(DENY))
def test_every_denied_pair_names_itself(tag, dst):
    guard = RoutingGuard()
    with pytest.raises(RoutingRefusal) as excinfo:
        guard.require(tag, dst)
    assert tag.value in str(excinfo.value)
    assert dst.value in str(excinfo.value)


def test_restricted_payloads_reach_no_restricted_destination():
    guard = RoutingGuard()
    for tag, dst in itertools.product(RESTRICTED_TAGS, RESTRICTED_DSTS):
        with pytest.raises(RoutingRefusal):
            guard.require(tag, dst)


def test_benign_tags_reach_everywhere():
    guard = RoutingGuard()
    for tag in (GuardTag.EXTERNAL, GuardTag.DERIVED, GuardTag.INVARIANT):
        for dst in DSTS:
            assert guard.decide(tag, dst).allowed, f"{tag} -> {dst} should be permitted"


def test_a_custom_guard_is_what_admits():
    # The bus asks the guard object it was given; the default table is not hard-wired
    # into admission.
    lax = RoutingGuard(deny=frozenset())
    assert lax.decide(GuardTag.SELF_WEIGHTS, Node.EFFECTOR).allowed
    assert not RoutingGuard().decide(GuardTag.SELF_WEIGHTS, Node.EFFECTOR).allowed
