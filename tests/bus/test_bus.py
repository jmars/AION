"""The bus: admission, refusals, epoch monotonicity, delivery.

Every refusal here is an exception from ``publish``.  The tests that matter are
the bypass ones: an envelope assembled with ``model_construct`` (so pydantic never
looked at it) must still be refused, because the bus -- not the constructor -- is
the last line before a subscriber sees it.
"""

from __future__ import annotations

import asyncio

import pytest

from aion.bus.bus import Bus, BusRefusal
from aion.bus.channels import UnknownChannel
from aion.bus.envelope import (
    CandidatePayload,
    CmdPayload,
    Envelope,
    GuardTag,
    InvariantPayload,
    Kind,
    Node,
    PrologQueryPayload,
    Provenance,
    Route,
    GateDecisionPayload,
)
from aion.guard.routing_guard import RoutingGuard

PROV = Provenance(producer="test")


def candidate_payload() -> CandidatePayload:
    return CandidatePayload(
        text="a river past the lattice",
        terms=["(assoc river tick-1)"],
        seed="(invariant genesis)",
        retrieved=[1],
    )


def envelope(**overrides) -> Envelope:
    fields = dict(
        id="dmn-000001",
        ts=0.0,
        src=Node.DMN,
        dst=Node.JEV,
        kind=Kind.CANDIDATE,
        tag=GuardTag.DERIVED,
        epoch=0,
        payload=candidate_payload(),
        provenance=PROV,
    )
    fields.update(overrides)
    return Envelope(**fields)


def publish(bus: Bus, channel: str, env) -> None:
    asyncio.run(bus.publish(channel, env))


# --------------------------------------------------------------------------- #
# delivery
# --------------------------------------------------------------------------- #


def test_subscriber_receives_an_admitted_envelope():
    bus = Bus()
    got = []
    bus.subscribe("dmn_out", got.append)
    env = envelope()
    publish(bus, "dmn_out", env)
    assert [e.id for e in got] == [env.id]
    assert bus.counts["dmn_out"] == 1
    assert bus.total == 1


def test_async_subscriber_is_awaited_in_order():
    bus = Bus()
    seen = []

    async def record(env):
        await asyncio.sleep(0)
        seen.append(env.id)

    bus.subscribe("dmn_out", record)
    publish(bus, "dmn_out", envelope())
    assert seen == ["dmn-000001"]


def test_cancelled_subscription_stops_delivery():
    bus = Bus()
    got = []
    subscription = bus.subscribe("dmn_out", got.append)
    publish(bus, "dmn_out", envelope(id="dmn-000001"))
    subscription.cancel()
    publish(bus, "dmn_out", envelope(id="dmn-000002"))
    assert [e.id for e in got] == ["dmn-000001"]
    assert bus.subscriber_count("dmn_out") == 0


def test_subscribe_to_unknown_channel_is_refused():
    with pytest.raises(UnknownChannel):
        Bus().subscribe("everything", lambda env: None)


# --------------------------------------------------------------------------- #
# typing
# --------------------------------------------------------------------------- #


def test_publishing_a_non_envelope_is_refused():
    bus = Bus()
    with pytest.raises(BusRefusal) as excinfo:
        publish(bus, "dmn_out", {"kind": "CANDIDATE"})
    assert "not an envelope" in str(excinfo.value)
    assert bus.refused == 1
    assert bus.counts["dmn_out"] == 0


def test_a_hand_built_untagged_envelope_is_refused():
    # model_construct skips validation: this is the bypass the bus must catch.
    bypass = Envelope.model_construct(
        id="dmn-000001",
        ts=0.0,
        src=Node.DMN,
        dst=Node.JEV,
        kind=Kind.CANDIDATE,
        tag="SELF_WEIGHTES",
        epoch=0,
        payload=candidate_payload(),
        provenance=PROV,
    )
    bus = Bus()
    with pytest.raises(BusRefusal) as excinfo:
        publish(bus, "dmn_out", bypass)
    assert "untagged" in str(excinfo.value)


def test_a_hand_built_untyped_envelope_is_refused():
    bypass = Envelope.model_construct(
        id="dmn-000001",
        ts=0.0,
        src=Node.DMN,
        dst=Node.JEV,
        kind=Kind.CANDIDATE,
        tag=GuardTag.DERIVED,
        epoch=0,
        payload={"text": "raw dict, never validated"},
        provenance=PROV,
    )
    bus = Bus()
    with pytest.raises(BusRefusal) as excinfo:
        publish(bus, "dmn_out", bypass)
    assert "untyped" in str(excinfo.value)


def test_a_hand_built_unknown_kind_is_refused():
    bypass = Envelope.model_construct(
        id="dmn-000001",
        ts=0.0,
        src=Node.DMN,
        dst=Node.JEV,
        kind="BOGUS",
        tag=GuardTag.DERIVED,
        epoch=0,
        payload=candidate_payload(),
        provenance=PROV,
    )
    bus = Bus()
    with pytest.raises(BusRefusal) as excinfo:
        publish(bus, "dmn_out", bypass)
    assert "untyped" in str(excinfo.value)


# --------------------------------------------------------------------------- #
# admission: channel, topology, routing guard
# --------------------------------------------------------------------------- #


def test_unknown_channel_publish_is_refused():
    with pytest.raises(BusRefusal) as excinfo:
        publish(Bus(), "everything", envelope())
    assert "unknown channel" in str(excinfo.value)


def test_an_edge_the_channel_does_not_admit_is_refused():
    bus = Bus()
    wrong = envelope(kind=Kind.INVARIANT, payload=InvariantPayload(sexpr="(invariant genesis)"))
    with pytest.raises(BusRefusal) as excinfo:
        publish(bus, "dmn_out", wrong)
    assert "does not admit" in str(excinfo.value)


def test_the_routing_guard_refuses_a_restricted_tag_at_a_restricted_dst():
    bus = Bus()
    tagged = envelope(
        src=Node.CEN,
        dst=Node.PROLOG,
        kind=Kind.PROLOG_QUERY,
        tag=GuardTag.ODE_PARAMS,
        payload=PrologQueryPayload(goal="(holds ?what)", clauses=["(fact river tick-1)"]),
    )
    with pytest.raises(BusRefusal) as excinfo:
        publish(bus, "cen_out", tagged)
    assert "ODE_PARAMS -> PROLOG" in str(excinfo.value)
    assert bus.counts["cen_out"] == 0


def test_a_restricted_tag_at_a_permitted_dst_is_admitted():
    bus = Bus()
    envelope_with_tag = envelope(tag=GuardTag.SELF_WEIGHTS)
    publish(bus, "dmn_out", envelope_with_tag)
    assert bus.counts["dmn_out"] == 1


def test_admission_comes_from_the_guard_object():
    bus = Bus(routing_guard=RoutingGuard(deny=frozenset()))
    envelope_with_tag = envelope(
        src=Node.CEN,
        dst=Node.EFFECTOR,
        kind=Kind.CMD,
        tag=GuardTag.SELF_WEIGHTS,
        payload=CmdPayload(sexpr="(emit slot-1)"),
    )
    publish(bus, "effector", envelope_with_tag)
    assert bus.counts["effector"] == 1


# --------------------------------------------------------------------------- #
# epoch monotonicity per source
# --------------------------------------------------------------------------- #


def test_epoch_must_not_rewind_for_one_source():
    bus = Bus()
    publish(bus, "dmn_out", envelope(id="dmn-000001", epoch=5))
    with pytest.raises(BusRefusal) as excinfo:
        publish(bus, "dmn_out", envelope(id="dmn-000002", epoch=4))
    assert "non-monotonic epoch" in str(excinfo.value)
    assert bus.counts["dmn_out"] == 1


def test_equal_epochs_are_allowed():
    # Several envelopes are legitimately produced within one tick.
    bus = Bus()
    publish(bus, "dmn_out", envelope(id="dmn-000001", epoch=5))
    publish(bus, "dmn_out", envelope(id="dmn-000002", epoch=5))
    assert bus.counts["dmn_out"] == 2


def test_epochs_are_tracked_per_source():
    bus = Bus()
    publish(bus, "dmn_out", envelope(id="dmn-000001", epoch=9))

    async def go():
        await bus.publish(
            "jev_out",
            envelope(
                id="jev-000001",
                src=Node.JEV,
                dst=Node.ODE,
                kind=Kind.SEMVEC,
                epoch=0,
                payload={"novelty": 0.5, "relevance": 0.5, "safety": 0.5, "conf": 0.5},
            ),
        )

    asyncio.run(go())
    assert bus.counts["jev_out"] == 1


def test_refusal_record_is_kept_for_telemetry():
    bus = Bus()
    with pytest.raises(BusRefusal):
        publish(bus, "dmn_out", envelope(src=Node.CEN))
    assert bus.refused == 1
    assert bus.last_refusal


def test_gate_decision_route_enum_survives_the_bus():
    bus = Bus()
    got = []
    bus.subscribe("ode_state", got.append)
    gate = GateDecisionPayload(
        g=0.7, tau_ms=12.5, route=Route.CEN, flush=[2], sensory_mask=False
    )
    publish(
        bus,
        "ode_state",
        envelope(id="ode-000001", src=Node.ODE, dst=Node.CEN, kind=Kind.GATE_DECISION, payload=gate),
    )
    assert got[0].payload.route is Route.CEN
    assert got[0].payload.tau_ms == 12.5
