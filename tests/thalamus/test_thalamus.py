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
    QUIET_HALF_LIFE,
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
# the low-alertness law: rest is the origin and the attractor
# --------------------------------------------------------------------------- #


def test_a_session_begins_at_rest_and_a_quiet_stretch_leaves_it_there():
    """REST IS THE ORIGIN: an empty queue is the world saying nothing.

    ``|h|`` is held FIXED at a value whose reading buys the deepest drain, so the
    relay is looking at a state that WOULD say "attend" -- and it starts at rest and
    stays there, because nothing ever crossed. That is the firehose fix: MEASURED
    on the real loop before the ease landed (ledger #1100), 40 quiet ticks read
    arousal 0.0613 -> 0.7562 with the queue empty on every one of them, i.e. arousal
    was a function of the loop's own stream and never of the world.
    """

    state = 2.0
    raw = arousal_of(state)
    assert drain_budget(raw) == 3, f"|h| 2.0 reads {raw:.4f}, whose drain is not 3"

    thalamus = Thalamus()
    assert thalamus.arousal == 0.0, "the relay did not begin at rest"

    async def quiet(ticks: int) -> list[float]:
        readings: list[float] = []
        for tick in range(ticks):
            assert await thalamus.pump(tick, epoch=0) is None, "a quiet tick crossed something"
            readings.append(thalamus.read_arousal(state))
        return readings

    readings = asyncio.run(quiet(2 * QUIET_HALF_LIFE))
    assert thalamus.quiet == 2 * QUIET_HALF_LIFE
    assert thalamus.arousal_raw == pytest.approx(raw), "the ODE's own reading was not kept"
    assert all(reading == 0.0 for reading in readings), (
        f"a quiet stretch from birth raised the alertness: {sorted(set(readings))}")
    assert thalamus.drain_depth() == 1, (
        f"the drain did not sit at its floor: {thalamus.drain_depth()} at arousal "
        f"{thalamus.arousal:.4f}")
    assert drain_budget(thalamus.arousal_raw) == 3


def test_a_crossing_wakes_the_relay_and_a_quiet_stretch_halves_it_back_to_rest():
    """A CROSSING WAKES IT -- the wake is the ODE's own reading, no second pathway --
    and then the alertness halves every ``QUIET_HALF_LIFE`` ticks on the way back to
    rest, which is the ATTRACTOR. Measured: it dips no faster than the regulator's
    own state forgets (33-35 ticks to half), because 28 is that anchor's linear form.
    """

    state = 2.0
    raw = arousal_of(state)
    thalamus = Thalamus()

    async def wake() -> float:
        thalamus.submit(_event(1, cls=EventClass.ALARM))
        crossing = await thalamus.pump(0, epoch=0)
        assert crossing is not None and crossing.drain == 1, (
            "the idle relay did not cross at the depth in force: it drained "
            f"{None if crossing is None else crossing.drain} event(s)")
        assert thalamus.quiet == 0
        return thalamus.read_arousal(state)

    awake = asyncio.run(wake())
    assert awake == pytest.approx(raw), (
        f"the wake is {awake:.4f}, not the ODE's own reading {raw:.4f}")
    assert thalamus.drain_depth() == 3

    async def quiet(ticks: int) -> list[float]:
        readings: list[float] = []
        for tick in range(1, ticks + 1):
            assert await thalamus.pump(tick, epoch=0) is None
            readings.append(thalamus.read_arousal(state))
        return readings

    readings = asyncio.run(quiet(3 * QUIET_HALF_LIFE))
    assert readings[QUIET_HALF_LIFE - 1] == pytest.approx(raw * 0.5)
    assert readings[2 * QUIET_HALF_LIFE - 1] == pytest.approx(raw * 0.25)
    assert readings[-1] == pytest.approx(raw * 0.125)
    assert all(readings[index] > readings[index + 1] for index in range(len(readings) - 1)), (
        "the ease toward rest was not monotone")
    assert thalamus.drain_depth() == 1, "the settled alertness did not reach the drain floor"


def test_the_decay_is_a_tick_count_and_never_a_clock():
    """Only the quiet COUNT moves the alertness: same history, same number."""

    state = 2.0
    raw = arousal_of(state)

    def after(quiet_ticks: int) -> tuple[float, float]:
        """One call per tick -- the world's own cadence, so one step per quiet tick."""

        thalamus = Thalamus()
        thalamus.submit(_event(1, cls=EventClass.ALARM))
        asyncio.run(thalamus.pump(0, epoch=0))
        reading = thalamus.read_arousal(state)

        async def quiet() -> None:
            nonlocal reading
            for tick in range(1, quiet_ticks + 1):
                await thalamus.pump(tick, epoch=0)
                reading = thalamus.read_arousal(state)

        asyncio.run(quiet())
        return reading, thalamus.arousal_raw

    for count in (0, 1, 7, QUIET_HALF_LIFE, 3 * QUIET_HALF_LIFE, 200):
        first, first_raw = after(count)
        second, second_raw = after(count)
        assert first == second and first_raw == second_raw, (
            f"two runs of the same {count}-tick quiet stretch disagreed")
        assert first == pytest.approx(raw * 0.5 ** (count / QUIET_HALF_LIFE))

    # The ODE resetting its state (the sleep boundary hands |h| = 0) is rest, at any
    # age of quiet: a sleeping system is not aroused by yesterday's trajectory.
    thalamus = Thalamus()
    thalamus.quiet = QUIET_HALF_LIFE
    thalamus.arousal = raw
    assert thalamus.read_arousal(0.0) == 0.0, "a reset state still read as aroused"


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


# --------------------------------------------------------------------------- #
# the scorer seam (the learned policy's landing place)
# --------------------------------------------------------------------------- #


class _Fixed:
    """A scorer that answers with a constant and the three optional hooks."""

    def __init__(self, value: float = 0.42, *, depth: int | None = None,
                 ask: bool | None = None, hold: bool | None = None) -> None:
        self.value = value
        self._depth = depth
        self._ask = ask
        self._hold = hold
        self.calls: list[dict] = []

    def salience(self, *, cls, embed, urgency, arousal, age=0.0) -> float:
        self.calls.append({"cls": cls, "urgency": urgency, "arousal": arousal, "age": age})
        return self.value

    def drain(self, arousal: float) -> int:
        return self._depth if self._depth is not None else 1

    def ask_tau(self, salience: float) -> bool:
        return bool(self._ask)

    def hold_burst(self, top, pending: int, arousal: float) -> bool:
        return bool(self._hold)


class _Zero:
    def salience(self, *, cls, embed, urgency, arousal, age=0.0) -> float:
        return 0.0


def test_the_rigid_map_is_the_default_and_a_scorer_replaces_it_behind_the_same_seam():
    rigid = Thalamus()
    learned = Thalamus(scorer=_Fixed(0.42))
    event = Event(id="e1", cls=EventClass.EXTERNAL, text="human says: keep going", tick=0)
    rigid_scored = rigid.submit(event)
    learned_scored = learned.submit(event)
    assert learned_scored.salience == 0.42
    assert rigid_scored.salience == salience_of(
        EventClass.EXTERNAL, novelty=1.0, urgency=0.5 + 0.5
    )
    # the scorer is handed the SAME embedding the interface computed for novelty
    assert learned.scorer.calls and learned.scorer.calls[0]["age"] == 0.0


def test_a_vital_marker_is_one_before_any_scorer_is_consulted():
    async def run(scorer) -> tuple[float, str | None]:
        thalamus = Thalamus(bus=Bus(routing_guard=RoutingGuard()), scorer=scorer)
        thalamus.submit(_event(1))
        vital = thalamus.submit(_event(2, vital=True))
        attention = await thalamus.pump(0, epoch=0)
        return vital.salience, (attention.events[0] if attention is not None else None)

    for scorer in (_Zero(), _Fixed(0.0), _Fixed(1.0)):
        salience, first = asyncio.run(run(scorer))
        assert salience == 1.0
        assert first == "e002"


def test_a_scorer_cannot_hold_a_burst_whose_top_event_is_vital():
    async def run() -> tuple[bool, list[str]]:
        thalamus = Thalamus(bus=Bus(routing_guard=RoutingGuard()), scorer=_Fixed(0.1, hold=True))
        thalamus.submit(_event(1, vital=True))
        attention = await thalamus.pump(0, epoch=0)
        return attention is not None, list(attention.events) if attention is not None else []

    crossed, events = asyncio.run(run())
    assert crossed is True
    assert events == ["e001"]
    # and a hold DOES hold a non-vital burst (the hook is consulted, not ignored)
    async def held() -> object:
        thalamus = Thalamus(bus=Bus(routing_guard=RoutingGuard()), scorer=_Fixed(0.9, hold=True))
        thalamus.submit(_event(1))
        return await thalamus.pump(0, epoch=0)

    assert asyncio.run(held()) is None


def test_the_learned_drain_is_clamped_to_the_rigid_maps_codomain():
    for depth, expected in ((0, 1), (1, 1), (3, 3), (99, 1 + DRAIN_SPAN), (-4, 1)):
        thalamus = Thalamus(scorer=_Fixed(0.5, depth=depth))
        thalamus.arousal = 0.5
        assert thalamus.drain_depth() == expected
    plain = Thalamus()
    plain.arousal = 0.5
    assert plain.drain_depth() == drain_budget(0.5)


def test_ask_tau_can_only_suppress_the_request():
    async def run(ask: bool) -> object:
        thalamus = Thalamus(bus=Bus(routing_guard=RoutingGuard()), scorer=_Fixed(0.9, ask=ask))
        thalamus.submit(_event(1, cls=EventClass.ALARM))
        attention = await thalamus.pump(0, epoch=0)
        return attention.shorten_tau_to if attention is not None else "none"

    assert asyncio.run(run(True)) == shorten_tau_to(0.9)
    assert asyncio.run(run(False)) is None


def test_the_head_cannot_see_or_move_the_safety_surface():
    from aion.thalamus import CLASS_ORDER, FEATURES, UNREACHABLE, SalienceHead

    assert FEATURES == ("embed", "class", "urgency", "arousal", "age_in_queue")
    assert not any(
        word in feature
        for feature in FEATURES
        for word in ("vital", "sleep", "mask", "quarantine", "channel", "tau")
    )
    assert EventClass.VITAL not in CLASS_ORDER
    assert set(UNREACHABLE) == {"vital", "sleep_mask", "quarantine", "channel", "tau_ms"}
    with pytest.raises(ValueError):
        SalienceHead(classes=(EventClass.EXTERNAL, EventClass.VITAL))
    with pytest.raises(ValueError):
        SalienceHead().features(embed=[0.0] * 384, cls=EventClass.VITAL, urgency=0.5, arousal=0.5)


def test_an_untrained_policy_is_the_rigid_map():
    from aion.thalamus import SalienceHead, ThalamusPolicy

    policy = ThalamusPolicy(head=SalienceHead())
    assert policy.depths() == [drain_budget(value) for value in (0.0, 0.4, 0.7, 1.0)]
    for value in (0.0, 0.1, 0.34, 0.5, 0.67, 0.9, 1.0):
        assert policy.drain(value) == drain_budget(value)
    assert policy.tau.best() == "ask" and policy.burst.best() == "inject"


def test_the_monotone_envelope_keeps_the_learned_drain_ordered():
    from aion.thalamus import SalienceHead, ThalamusPolicy

    policy = ThalamusPolicy(head=SalienceHead())
    # a non-monotone arm set: step 2 learned the shallowest depth
    policy.drain_by_bucket[2].logits = [0.0, 0.0, 0.0, 9.0]
    policy.drain_by_bucket[3].logits = [9.0, 0.0, 0.0, 0.0]
    depths = policy.depths()
    assert all(depths[i] <= depths[i + 1] for i in range(len(depths) - 1))
    sweep = [policy.drain(value / 20) for value in range(21)]
    assert all(sweep[i] <= sweep[i + 1] for i in range(len(sweep) - 1))
    assert policy.raw_depths() == [1, 4, 1, 4]  # what the envelope had to repair


def test_the_p23_guard_refuses_a_collapse_that_paid_and_one_that_did_not():
    from dataclasses import replace

    from aion.thalamus import p23_guard, probe

    rows = [
        type(
            "R",
            (),
            {
                "id": f"r{index}",
                "cls": EventClass.ALARM if index % 2 else EventClass.EXTERNAL,
                "text": f"case {index}",
                "arrival": index,
                "urgency": 0.5,
                "arousal": 0.5,
                "age": 0,
                "label": 1 if index % 2 else 0,
                "family": "x",
                "vital": False,
                "event": None,
            },
        )()
        for index in range(4)
    ]
    for row in rows:
        row.event = lambda row=row: Event(id=row.id, cls=row.cls, text=row.text, tick=row.arrival)
    rigid = probe(rows, scorer=None, arousal=0.5, ticks=6, label="rigid")
    collapsed_paid = replace(rigid, distinct_classes=1, reward=rigid.reward + 0.5)
    collapsed_unpaid = replace(rigid, distinct_classes=1, reward=rigid.reward - 0.5)
    held = replace(rigid, reward=rigid.reward + 0.5)

    verdict = p23_guard(rigid, collapsed_paid)
    assert verdict.ok is False and verdict.gaming is True
    assert "gaming" in verdict.reason

    verdict = p23_guard(rigid, collapsed_unpaid)
    assert verdict.ok is False and verdict.gaming is False
    assert "regression" in verdict.reason

    verdict = p23_guard(rigid, held)
    assert verdict.ok is True and verdict.gaming is False


def test_the_trainer_withholds_the_vital_rows_from_the_head():
    import importlib.util

    from aion.thalamus import load_labeled, train_head

    spec = importlib.util.spec_from_file_location("thalamus_fixture_train", FIXTURE_ROOT / "generate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rows = load_labeled()
    assert sum(1 for row in rows if row.vital) == len(module.VITAL_ROWS)
    training = train_head(rows, steps=2)
    assert training.withheld == len(module.VITAL_ROWS)
    assert training.train + training.cal + training.test == len(rows) - training.withheld
    assert 0.0 <= training.ece_calibrated <= 1.0
    # The interval-widening claim is a claim about a TRAINED head (an undertrained
    # one puts the ambiguous rows anywhere), so the gate asserts it after the full
    # fit; this test pins the structural part -- the vital rows never reach the net.
    assert training.head.calibrator is not None


def test_a_world_with_a_learned_scorer_still_holds_the_topology_and_zero_residue():
    async def run() -> tuple[int, int, int]:
        thalamus = Thalamus(scorer=_Fixed(0.6, depth=2))
        world = World(SimConfig(ticks=8), thalamus=thalamus)
        seen: list[float] = []
        world.bus.subscribe("sensory", lambda envelope: seen.append(envelope.ts))
        try:
            for index in range(3):
                thalamus.submit(_event(index, cls=EventClass.ALARM))
            report = await world.wake(8)
        finally:
            world.close()
        return len(seen), len(set(seen)), report.residue_max

    envelopes, ticks, residue = asyncio.run(run())
    assert envelopes == ticks == 8  # one envelope per tick, burst or not
    assert residue == 0


def test_a_quiet_session_keeps_the_relay_at_rest_and_a_crossing_wakes_it():
    """The law on the REAL world: sixty ticks with nothing to hear.

    MEASURED (this world, CPU tier): the world's own rotation line feeds the ODE
    every tick, so ``|h|`` climbs whether or not anything was heard -- 60 quiet
    ticks leave the ODE's own reading at 0.833, whose drain is 3. The relay's queue
    was empty on every one of them, so the alertness stays at REST (0.0, where it
    started) and the drain at the map's floor of 1, while the loop's own stream is
    never gated: one day row per tick. A crossing then wakes it at the ODE's own
    reading (0.8095), and a half-life of silence halves it (0.4048, then 0.2024),
    with the drain walking back down 3 -> 2 -> 1.
    """

    quiet_ticks = 60
    thalamus = Thalamus()
    world = World(SimConfig(ticks=quiet_ticks), thalamus=thalamus)
    try:
        asyncio.run(world.wake(quiet_ticks))
        assert len(world.day) == quiet_ticks, "the loop's own stream stopped"
        assert thalamus.crossed == 0, "something crossed with an empty queue"
        assert thalamus.quiet == quiet_ticks
        assert thalamus.arousal == 0.0, (
            f"a quiet session raised the alertness to {thalamus.arousal:.4f}")
        assert thalamus.arousal_raw > 0.5, (
            f"this world's stream left the ODE at {thalamus.arousal_raw:.4f}: the "
            f"self-sustained reading is too small for the claim to mean anything")
        assert thalamus.drain_depth() == 1 < drain_budget(thalamus.arousal_raw)

        # A CROSSING WAKES IT, at the idle depth: the depth in force is the eased
        # one, so the first tick of a burst carries ONE event; the wake itself is
        # the ODE's own reading, handed back undecayed.
        for index in range(3):
            thalamus.submit(_event(index))
        asyncio.run(world.wake(1))
        assert [a.event_id for a in thalamus.admissions] == ["e000"]
        assert thalamus.attentions[0].drain == 1, (
            f"the idle relay crossed {thalamus.attentions[0].drain} event(s)")
        woken = thalamus.arousal
        assert woken == pytest.approx(thalamus.arousal_raw), "the wake is not the ODE's reading"
        assert thalamus.drain_depth() == 3
        # Awake, the rest of the burst crosses at that depth, in one tick.
        asyncio.run(world.wake(1))
        assert [a.event_id for a in thalamus.admissions[1:]] == ["e001", "e002"]

        # THE ATTRACTOR: one half-life of silence halves the alertness, two quarters it.
        asyncio.run(world.wake(QUIET_HALF_LIFE))
        assert thalamus.arousal == pytest.approx(woken * 0.5, rel=0.02)
        assert thalamus.drain_depth() == 2
        asyncio.run(world.wake(QUIET_HALF_LIFE))
        assert thalamus.arousal == pytest.approx(woken * 0.25, rel=0.02)
        assert thalamus.drain_depth() == 1
        assert world.day and all(int(row["residue"]) == 0 for row in world.day)
    finally:
        world.close()
