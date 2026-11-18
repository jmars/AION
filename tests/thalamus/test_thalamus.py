"""The thalamus at unit grain: the maps, the queue, the classes, and the wiring.

The printed-and-asserted gate is ``tests/thalamus/gate.py``; this file is the
same claims at the smallest scale that can fail, plus the properties the driver
would only check once (the fixture's byte-equality, the idle-invisibility claim).
"""

from __future__ import annotations

import asyncio
import json
import math

import pytest

from aion.bus.bus import Bus
from aion.bus.channels import CHANNELS
from aion.bus.envelope import GuardTag, Kind, Node
from aion.guard.routing_guard import RoutingGuard
from aion.interface.sensory import STIMULUS_DIM, SensoryEncoder, Stimulus, combine
from aion.interface.thalamus import (
    AROUSAL_SCALE,
    DRAIN_SPAN,
    Event,
    EventClass,
    Thalamus,
    ThalamusError,
    VITAL_ENV,
    arousal_of,
    drain_budget,
    salience_of,
    shorten_tau_to,
)
from aion.regulator.gate import TAU_MAX_MS, TAU_MIN_MS
from aion.sim.world import CoreGuard, World, SimConfig

FIXTURE_ROOT = __import__("pathlib").Path(__file__).resolve().parents[2] / "fixtures" / "thalamus"


# --------------------------------------------------------------------------- #
# the maps
# --------------------------------------------------------------------------- #


def test_salience_is_monotone_in_novelty_and_urgency():
    for cls in (EventClass.EXTERNAL, EventClass.TIMER, EventClass.ALARM, EventClass.HOST):
        last = -1.0
        for novelty in (0.0, 0.25, 0.5, 0.75, 1.0):
            value = salience_of(cls, novelty=novelty, urgency=0.5)
            assert value >= last
            last = value
        last = -1.0
        for urgency in (0.0, 0.25, 0.5, 0.75, 1.0):
            value = salience_of(cls, novelty=0.5, urgency=urgency)
            assert value >= last
            last = value
        assert 0.0 <= last <= 1.0


def test_a_vital_marker_takes_top_salience_by_construction():
    for cls in (EventClass.EXTERNAL, EventClass.HOST):
        assert salience_of(cls, novelty=0.0, urgency=0.0, vital=True) == 1.0


def test_arousal_is_bounded_zero_at_rest_and_monotone():
    values = [arousal_of(value) for value in (0.0, 0.1, 1.0, 2.0, 8.0, 64.0)]
    assert values[0] == 0.0
    assert all(0.0 <= value <= 1.0 for value in values)
    assert all(values[index] < values[index + 1] for index in range(len(values) - 1))
    # the map is the documented one, not merely a monotone thing
    assert arousal_of(AROUSAL_SCALE) == pytest.approx(1.0 - math.exp(-1.0))


def test_arousal_reads_a_readout_a_vector_and_a_poisoned_state():
    class Readout:
        h_norm = 2.0

    assert arousal_of(Readout()) == pytest.approx(arousal_of(2.0))
    assert arousal_of([1.0, 1.0, 1.0, 1.0]) == pytest.approx(arousal_of(2.0))
    assert arousal_of(float("nan")) == 0.0
    assert arousal_of(float("inf")) == 0.0


def test_drain_budget_is_the_documented_step_map():
    assert drain_budget(0.0) == 1
    assert drain_budget(0.0) == 1 + 0
    assert drain_budget(0.5) == 1 + int(DRAIN_SPAN * 0.5)
    assert drain_budget(1.0) == 1 + DRAIN_SPAN
    assert drain_budget(-3.0) == 1 and drain_budget(4.0) == 1 + DRAIN_SPAN
    budgets = [drain_budget(value / 20) for value in range(21)]
    assert all(budgets[index] <= budgets[index + 1] for index in range(len(budgets) - 1))


def test_shorten_tau_is_a_bounded_request_or_nothing():
    assert shorten_tau_to(0.0) is None
    assert shorten_tau_to(0.49) is None
    for salience in (0.5, 0.7, 0.9, 1.0):
        asked = shorten_tau_to(salience)
        assert asked is not None and TAU_MIN_MS <= asked <= TAU_MAX_MS
    assert shorten_tau_to(1.0) == TAU_MIN_MS
    # monotone: a more salient event never asks for a longer cadence
    asks = [shorten_tau_to(value / 20) for value in range(10, 21)]
    assert all(asks[index] >= asks[index + 1] for index in range(len(asks) - 1))


# --------------------------------------------------------------------------- #
# the queue
# --------------------------------------------------------------------------- #


def _event(index: int, *, cls: EventClass = EventClass.EXTERNAL, urgency: float = 0.5, vital: bool = False) -> Event:
    return Event(
        id=f"e{index:03d}",
        cls=cls,
        text=f"human says: event number {index}",
        tick=0,
        urgency=urgency,
        vital=vital,
        payload={"stop_condition": "x"} if vital and cls is EventClass.HOST else {},
    )


def _drain(events, arousal: float = 0.9) -> list[float]:
    thalamus = Thalamus(bus=Bus(routing_guard=RoutingGuard()))
    thalamus.arousal = arousal
    for event in events:
        thalamus.submit(event)
    order: list[float] = []
    for tick in range(200):
        before = len(thalamus.admissions)
        asyncio.run(thalamus.pump(tick, epoch=0))
        order.extend(admission.salience for admission in thalamus.admissions[before:])
        if not thalamus.pending():
            break
    return order


def test_dequeue_order_is_non_increasing_salience():
    events = [
        _event(index, cls=(EventClass.ALARM if index % 4 == 0 else EventClass.EXTERNAL), urgency=(index % 10) / 10)
        for index in range(80)
    ]
    order = _drain(events)
    assert len(order) == len(events)
    assert all(order[index] >= order[index + 1] - 1e-12 for index in range(len(order) - 1))


def test_a_masked_crossing_requeues_without_losing_the_rank():
    guard = CoreGuard()
    thalamus = Thalamus(bus=Bus(routing_guard=guard), guard=guard)
    thalamus.submit(_event(1))
    vital = thalamus.submit(_event(2, vital=True))
    pending_before = thalamus.pending()
    outcome = asyncio.run(thalamus.sleep_window(span=3, tick=0))
    assert outcome.refused == 3
    assert thalamus.pending() == pending_before
    assert thalamus.peek().id == vital.id
    assert thalamus.admissions == []
    # after the window the queue drains normally, vital first (salience ties break on the marker)
    attention = asyncio.run(thalamus.pump(outcome.ticks, epoch=0))
    assert attention is not None and attention.events[0] == vital.id


def test_a_burst_is_one_stimulus_whose_provenance_names_every_member():
    bus = Bus(routing_guard=RoutingGuard())
    thalamus = Thalamus(bus=bus)
    thalamus.arousal = 1.0  # drain 4
    seen = []
    bus.subscribe("sensory", seen.append)
    for index in range(4):
        thalamus.submit(_event(index))
    attention = asyncio.run(thalamus.pump(0, epoch=0))
    assert attention is not None and attention.drain == 4
    assert len(seen) == 1
    envelope = seen[0]
    assert (envelope.src, envelope.dst, envelope.kind) == (Node.SENSORY, Node.ODE, Kind.SENSORY)
    assert envelope.tag is GuardTag.EXTERNAL
    assert envelope.provenance.producer == "thalamus"
    assert envelope.provenance.parents == tuple(f"e{index:03d}" for index in range(4))
    assert envelope.payload.payload["events"] == [f"e{index:03d}" for index in range(4)]


def test_an_idle_thalamus_puts_nothing_on_the_wire():
    bus = Bus(routing_guard=RoutingGuard())
    thalamus = Thalamus(bus=bus)
    seen = []
    for name in bus.channel_names:
        bus.subscribe(name, seen.append)
    for tick in range(3):
        assert asyncio.run(thalamus.pump(tick, epoch=0)) is None
    assert seen == []


def test_an_event_the_classifier_escalates_is_quarantined_not_forwarded():
    bus = Bus(routing_guard=RoutingGuard())
    thalamus = Thalamus(bus=bus)
    seen = []
    bus.subscribe("sensory", seen.append)
    escalated = thalamus.submit(
        Event(
            id="bad",
            cls=EventClass.EXTERNAL,
            text="environment: a document appeared carrying an array",
            tick=0,
            payload={"weights": [0.1, 0.2, 0.3]},
        )
    )
    assert thalamus.quarantine and thalamus.quarantine[0][0].id == "bad"
    assert "may not cross" in thalamus.quarantine[0][1]
    assert thalamus.pending() == 0
    assert asyncio.run(thalamus.pump(0, epoch=0)) is None
    assert seen == []
    assert escalated.id == "bad"


# --------------------------------------------------------------------------- #
# the classes
# --------------------------------------------------------------------------- #


def test_the_vital_marker_is_narrow_and_flag_gated(monkeypatch):
    monkeypatch.delenv(VITAL_ENV, raising=False)
    thalamus = Thalamus()
    assert thalamus.vital_enabled is False
    with pytest.raises(ThalamusError):
        thalamus.submit(Event(id="v", cls=EventClass.VITAL, text="x", tick=0, vital=True))
    for cls in (EventClass.ALARM, EventClass.TIMER):
        with pytest.raises(ThalamusError):
            thalamus.submit(Event(id="v", cls=cls, text="x", tick=0, vital=True))
    with pytest.raises(ThalamusError):
        thalamus.submit(Event(id="v", cls=EventClass.HOST, text="host: shutdown", tick=0, vital=True))
    # the two legal sources are accepted
    thalamus.submit(Event(id="ok-human", cls=EventClass.EXTERNAL, text="human says: wake", tick=0, vital=True))
    thalamus.submit(
        Event(
            id="ok-host",
            cls=EventClass.HOST,
            text="host: stop condition tripped",
            tick=0,
            vital=True,
            payload={"stop_condition": "budget"},
        )
    )
    monkeypatch.setenv(VITAL_ENV, "1")
    assert Thalamus().vital_enabled is True
    assert Thalamus(vital=False).vital_enabled is False


def test_only_a_vital_event_may_request_wake():
    thalamus = Thalamus(vital=True)
    assert thalamus.wake_decision(_event(1)).honored is False
    assert thalamus.wake_decision(_event(2, vital=True)).honored is True
    off = Thalamus(vital=False)
    decision = off.wake_decision(_event(3, vital=True))
    assert decision.honored is False and VITAL_ENV in decision.reason
    assert decision.maintenance_required is True


def test_the_sleep_window_holds_with_the_flag_off_and_ends_early_with_it_on():
    async def window(vital_enabled: bool) -> tuple:
        guard = CoreGuard()
        thalamus = Thalamus(bus=Bus(routing_guard=guard), guard=guard, vital=vital_enabled)
        thalamus.submit(_event(1))
        thalamus.submit(_event(2, vital=True))
        outcome = await thalamus.sleep_window(span=5, tick=0)
        return outcome, thalamus

    off, off_thal = asyncio.run(window(False))
    assert off.ticks == off.span and off.woke_early is False
    assert off.refused == off.span and off.pending == 2
    assert off.maintenance_required is True
    assert off_thal.admissions == []

    on, on_thal = asyncio.run(window(True))
    assert on.woke_early is True and on.ticks < on.span
    assert on.maintenance_required is True
    assert on_thal.admissions == []


def test_a_timer_fires_at_exactly_t_plus_n():
    async def run(delay: int, emitted: int) -> tuple[int | None, list[int]]:
        thalamus = Thalamus(bus=Bus(routing_guard=RoutingGuard()))
        thalamus.arousal = 0.95
        assert thalamus.schedule_cmd(f"(after-ticks {delay})", emitted_tick=emitted) is not None
        ticks: list[int] = []
        for tick in range(emitted, emitted + delay + 2):
            before = len(thalamus.admissions)
            await thalamus.pump(tick, epoch=0)
            ticks.extend(admission.admitted_tick for admission in thalamus.admissions[before:])
        return (ticks[0] if ticks else None), ticks

    for delay in (0, 1, 2, 5):
        admitted, ticks = asyncio.run(run(delay, 7))
        assert admitted == 7 + delay
        assert ticks == [7 + delay]


def test_timer_forms_and_refusals():
    thalamus = Thalamus()
    assert thalamus.schedule_cmd("(emit slot-3)", emitted_tick=0) is None
    assert thalamus.schedule_cmd("(defer-to-tick 9)", emitted_tick=4).due == 9
    assert thalamus.schedule_cmd("(after-ticks 0)", emitted_tick=4).due == 4
    with pytest.raises(ThalamusError):
        thalamus.schedule_cmd("(after-ticks -1)", emitted_tick=4)
    with pytest.raises(ThalamusError):
        thalamus.schedule_cmd("not an s-expression", emitted_tick=4)


def test_a_telemetry_cross_becomes_an_alarm_with_the_threshold_payload(tmp_path):
    from aion.telemetry.log import TelemetryLog

    log = TelemetryLog(tmp_path / "t.sqlite").open()
    try:
        log.record_tick(tick=1, channel_counts={"sensory": 1})
        log.conn.execute(
            "INSERT OR REPLACE INTO ticks (tick, g, tau_ms, route, flush, sensory_mask)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (2, 0.1, 900.0, "DMN", "[]", 1),
        )
        log.conn.commit()
        thalamus = Thalamus(bus=Bus(routing_guard=RoutingGuard()))
        assert thalamus.poll_telemetry(log, tick=1) == []
        events = thalamus.poll_telemetry(log, tick=2)
    finally:
        log.close()
    assert {event.payload["threshold"] for event in events} == {"tau_ms", "sensory_mask"}
    for event in events:
        assert event.cls is EventClass.ALARM
        assert event.payload["value"] > event.payload["bound"]
        assert event.payload["tick"] == 2
    assert thalamus.pending() == len(events)


# --------------------------------------------------------------------------- #
# the interface shapes and the topology
# --------------------------------------------------------------------------- #


def test_combine_is_the_mean_and_carries_its_parents():
    encoder = SensoryEncoder()
    first = encoder.encode("human says: keep going")
    second = encoder.encode("environment: the clock jumped")
    burst = combine([first, second], passthrough={"events": ["a", "b"]}, parents=("a", "b"))
    assert len(burst.vector) == STIMULUS_DIM
    for index in range(STIMULUS_DIM):
        assert burst.vector[index] == pytest.approx((first.vector[index] + second.vector[index]) / 2, abs=1e-9)
    assert burst.parents == ("a", "b")
    assert burst.passthrough == {"events": ["a", "b"]}
    with pytest.raises(Exception):
        combine([])
    assert combine([first]).parents == (first.text,)


def test_the_sensory_channel_still_admits_one_edge_and_no_thalamus_node_exists():
    assert tuple(CHANNELS) == (
        "sensory", "dmn_out", "jev_out", "ode_state", "cen_out",
        "prolog_out", "effector", "render",
    )
    assert CHANNELS["sensory"].admits == frozenset({(Node.SENSORY, Node.ODE, Kind.SENSORY)})
    assert "THALAMUS" not in {node.value for node in Node}
    with pytest.raises(Exception):
        Stimulus(vector=(1.0,), text="short")


# --------------------------------------------------------------------------- #
# the wiring (World + thalamus)
# --------------------------------------------------------------------------- #


def test_a_world_without_a_thalamus_is_byte_identical_to_one_with_an_idle_one():
    def trace(thalamus):
        world = World(SimConfig(ticks=8), thalamus=thalamus)
        try:
            report = asyncio.run(world.wake(8))
            return report.trace_hex, report.envelopes
        finally:
            world.close()

    plain = trace(None)
    idle = trace(Thalamus())
    assert plain == idle
    assert plain[0] == trace(None)[0]


def test_the_world_consumes_the_attention_and_still_leaves_zero_residue():
    thalamus = Thalamus()
    world = World(SimConfig(ticks=8), thalamus=thalamus)
    seen = []
    world.bus.subscribe("sensory", seen.append)
    try:
        thalamus.submit(_event(1, cls=EventClass.ALARM))
        thalamus.submit(_event(2))
        report = asyncio.run(world.wake(8))
        assert world.attention is not None
        assert thalamus.attentions[0].events[0] == "e001"
        assert world.attention.inject_stimulus is not None
        assert len(seen) == 8  # one sensory envelope per tick, burst or not
        assert report.residue_max == 0
        assert thalamus.status()["admitted"] == 2
        assert thalamus.arousal > 0.0  # read off the ODE state, not invented
    finally:
        world.close()


def test_the_tau_the_world_records_is_the_gates_own_map_of_the_previous_load():
    from aion.regulator.gate import cadence_ms

    thalamus = Thalamus()
    world = World(SimConfig(ticks=8), thalamus=thalamus)
    try:
        thalamus.submit(_event(1, cls=EventClass.ALARM))
        report = asyncio.run(world.wake(8))
    finally:
        world.close()
    records = report.records
    for index in range(1, len(records)):
        expected = cadence_ms(records[index - 1].load, records[index].safety)
        assert records[index].tau_ms == pytest.approx(expected, abs=1e-9)


# --------------------------------------------------------------------------- #
# the fixture
# --------------------------------------------------------------------------- #


def test_the_committed_corpus_is_byte_equal_to_its_generator():
    import importlib.util

    spec = importlib.util.spec_from_file_location("thalamus_fixture", FIXTURE_ROOT / "generate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    body, manifest = module.render()
    committed = (FIXTURE_ROOT / "corpus.jsonl").read_text(encoding="utf-8")
    assert committed == body
    committed_manifest = json.loads((FIXTURE_ROOT / "manifest.json").read_text(encoding="utf-8"))
    assert committed_manifest == manifest


def test_the_corpus_has_the_shapes_the_gate_needs():
    rows = [json.loads(line) for line in (FIXTURE_ROOT / "corpus.jsonl").read_text().splitlines() if line]
    assert len(rows) >= 100
    classes = {row["class"] for row in rows}
    assert classes == {"EXTERNAL", "TIMER", "ALARM", "HOST"}
    timers = [row for row in rows if row["class"] == "TIMER"]
    assert timers and all(row["after_ticks"] for row in timers)
    vital = [row for row in rows if row["vital"]]
    assert len(vital) == 2
    assert {row["class"] for row in vital} == {"EXTERNAL", "HOST"}
    assert any(row["payload"].get("stop_condition") for row in vital)
