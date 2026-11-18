"""THE THALAMUS GATE: the eight claims, printed with their numbers and asserted.

Run it with ``python3 tests/thalamus/gate.py`` (or through
``bash aion/scripts/check-thalamus.sh``, which also runs the pytest suite and the
existing golden-hash test path). CPU tier only: seeded, no network, no endpoint,
no container, no GPU.

Sections, in the brief's order:

  1. INTERRUPT LATENCY  — seeded corpus, arrival -> admitting tick, P50/P99 in
                          ticks AND the wall clock of one crossing, asserted
                          against bounds this file prints;
  2. SALIENCE ORDERING  — random corpora, many seeds: dequeue order is
                          non-increasing salience (and a masked requeue keeps it);
  3. AROUSAL SCALING    — higher arousal drains the same corpus in fewer ticks;
                          the map is printed and its monotonicity asserted;
  4. TIMER EXACTNESS    — a deferred Cmd fires at exactly t+n (never t+n-1);
  5. ALARM WIRING       — a telemetry threshold cross becomes an ALARM event
                          carrying the threshold's payload;
  6. VITAL              — default OFF: queued, not admitted, mask holds, dequeued
                          first after wake; flag ON: the window ends early and the
                          sleep cycle's maintenance still runs;
  7. TOPOLOGY           — no new channel, no new node, one sensory envelope per
                          tick, and the wired world's edges == the stub's edges
                          (the golden hash itself is re-run by the shell gate);
  8. RESIDUE            — residue == 0 after every reduction, and 0 after sleep.

Exit status: 0 only if every assertion held.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import random
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from aion.bus.bus import Bus  # noqa: E402
from aion.bus.channels import CHANNELS  # noqa: E402
from aion.bus.envelope import Kind, Node  # noqa: E402
from aion.guard.routing_guard import RoutingGuard  # noqa: E402
from aion.interface.thalamus import (  # noqa: E402
    ALARM_BOUNDS,
    AROUSAL_SCALE,
    DRAIN_SPAN,
    Event,
    EventClass,
    Thalamus,
    arousal_of,
    drain_budget,
    shorten_tau_to,
)
from aion.regulator.gate import TAU_MAX_MS, TAU_MIN_MS, cadence_ms  # noqa: E402
from aion.sim.world import SimConfig, World  # noqa: E402
from aion.telemetry.log import TelemetryLog  # noqa: E402

CORPUS = ROOT / "fixtures" / "thalamus" / "corpus.jsonl"
MANIFEST = ROOT / "fixtures" / "thalamus" / "manifest.json"

#: A crossed tick (cadence collapsed, input masked) and a benign one, for section 5.
ALARM_ROW = {"tick": 7, "g": 0.12, "tau_ms": 900.0, "route": "DMN", "flush": "[]", "sensory_mask": 1}
BENIGN_ROW = {"tick": 8, "g": 0.71, "tau_ms": 12.5, "route": "CEN", "flush": "[]", "sensory_mask": 0}

#: Bounds. Each is defensible, and printing the measured value beside it is the
#: point: a corpus that drifts past the bound is a red gate, not a re-tune.
LATENCY_P99_TICKS = 6
LATENCY_P50_TICKS = 2
LATENCY_P99_US = 5_000.0

FAILURES: list[str] = []


def check(condition: bool, message: str) -> bool:
    if not condition:
        FAILURES.append(message)
        print(f"  ASSERT FAILED: {message}")
    return bool(condition)


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(math.ceil(q * len(ordered))) - 1))
    return ordered[index]


def corpus_rows() -> list[dict]:
    return [json.loads(line) for line in CORPUS.read_text(encoding="utf-8").splitlines() if line.strip()]


def event_of(row: dict) -> Event:
    return Event(
        id=row["id"],
        cls=EventClass(row["class"]),
        text=row["text"],
        tick=int(row["arrival"]),
        urgency=float(row["urgency"]),
        vital=bool(row["vital"]),
        payload=dict(row["payload"]),
    )


# --------------------------------------------------------------------------- #
# 1. interrupt latency
# --------------------------------------------------------------------------- #


def section_latency() -> None:
    print("== [1/8] interrupt latency (arrival -> admitting tick; and one crossing in us) ==")
    print(
        "  the corpus arrives at ~0.94 events/tick, so drain 1/tick is the SATURATED "
        "regime and drain 2-3 is the operating one; both are measured and both bounds "
        "are printed"
    )
    rows = corpus_rows()
    span = max(int(row["arrival"]) for row in rows)

    async def run(arousal_value: float) -> tuple[list[float], list[float]]:
        bus = Bus(routing_guard=RoutingGuard())
        thalamus = Thalamus(bus=bus, embed_dim=384)
        thalamus.arousal = arousal_value  # the drain budget this latency is measured at
        pending = sorted(rows, key=lambda row: int(row["arrival"]))
        cursor = 0
        costs: list[float] = []
        # Pump past the last arrival until the queue is empty: an event that is
        # still queued has no admitting tick to measure, and dropping it from the
        # percentile would flatter the number.
        for tick in range(span + len(rows) + 1):
            while cursor < len(pending) and int(pending[cursor]["arrival"]) <= tick:
                thalamus.submit(event_of(pending[cursor]))
                cursor += 1
            began = time.perf_counter()
            await thalamus.pump(tick, epoch=0)
            costs.append((time.perf_counter() - began) * 1e6)
            if cursor >= len(pending) and not thalamus.pending():
                break
        latencies = [float(admission.latency) for admission in thalamus.admissions]
        check(
            len(thalamus.admissions) == len(rows),
            f"every corpus event crossed (admitted {len(thalamus.admissions)} of {len(rows)})",
        )
        check(thalamus.quarantine == [], "the corpus needed no quarantine (no escalated tag)")
        return latencies, costs

    for arousal_value, budget, p50_bound, p99_bound in (
        (0.0, 1, LATENCY_P50_TICKS, None),
        (0.55, 2, LATENCY_P50_TICKS, LATENCY_P99_TICKS),
        (0.9, 3, LATENCY_P50_TICKS, LATENCY_P99_TICKS),
    ):
        latencies, costs = asyncio.run(run(arousal_value))
        p50, p99 = percentile(latencies, 0.50), percentile(latencies, 0.99)
        u50, u99 = percentile(costs, 0.50), percentile(costs, 0.99)
        worst = max(latencies)
        label = "rest" if arousal_value == 0.0 else f"arousal {arousal_value}"
        print(
            f"  {label:<12} drain {drain_budget(arousal_value)}/tick: "
            f"latency P50 {p50:.0f} P99 {p99:.0f} max {worst:.0f} tick(s) over "
            f"{len(latencies)} events; crossing P50 {u50:.0f}us P99 {u99:.0f}us"
        )
        check(p50 <= p50_bound, f"{label}: P50 {p50:.0f} ticks <= {p50_bound}")
        if p99_bound is not None:
            check(p99 <= p99_bound, f"{label}: P99 {p99:.0f} ticks <= {p99_bound}")
        else:
            # Saturated: the latency cannot exceed draining the whole corpus at this
            # drain rate. That is arithmetic, and asserting it is what shows the tail
            # is backlog rather than a lost event.
            saturation = math.ceil(len(latencies) / drain_budget(arousal_value))
            check(worst <= saturation, f"{label}: max {worst} <= the saturation bound {saturation}")
        check(u99 <= LATENCY_P99_US, f"{label}: crossing P99 {u99:.0f}us <= {LATENCY_P99_US:.0f}us")


# --------------------------------------------------------------------------- #
# 2. salience ordering
# --------------------------------------------------------------------------- #


def random_corpus(seed: int, count: int = 60) -> list[Event]:
    rng = random.Random(seed)
    words = ("lattice", "sextant", "river", "mirror", "cipher", "orbit", "anchor", "velvet")
    events: list[Event] = []
    for index in range(count):
        cls = rng.choice(
            (EventClass.EXTERNAL, EventClass.EXTERNAL, EventClass.ALARM, EventClass.HOST, EventClass.TIMER)
        )
        events.append(
            Event(
                id=f"s{seed}-{index:03d}",
                cls=cls,
                text=f"{cls.value.lower()} {rng.choice(words)} {rng.choice(words)} {index}",
                tick=rng.randrange(8),
                urgency=round(rng.random(), 3),
            )
        )
    return events


def section_ordering() -> None:
    print("== [2/8] salience ordering (random corpora, many seeds, non-increasing dequeue) ==")
    seeds = list(range(20))
    checked = 0

    async def drain_all(events: list[Event], arousal_value: float) -> list[float]:
        bus = Bus(routing_guard=RoutingGuard())
        thalamus = Thalamus(bus=bus)
        thalamus.arousal = arousal_value
        for event in events:
            thalamus.submit(event)
        order: list[float] = []
        for tick in range(60):
            before = len(thalamus.admissions)
            await thalamus.pump(tick, epoch=0)
            for admission in thalamus.admissions[before:]:
                order.append(admission.salience)
            if not thalamus.pending():
                break
        return order

    for seed in seeds:
        for arousal_value in (0.0, 0.55, 0.95):
            order = asyncio.run(drain_all(random_corpus(seed), arousal_value))
            checked += len(order)
            decreasing = all(order[i] >= order[i + 1] - 1e-12 for i in range(len(order) - 1))
            check(decreasing, f"seed {seed} at arousal {arousal_value}: dequeue order not non-increasing")

    # A masked requeue must keep its rank: the held event is still first afterwards.
    async def requeue_rank() -> tuple[str | None, float, float, int]:
        from aion.sim.world import CoreGuard

        guard = CoreGuard()
        thalamus = Thalamus(bus=Bus(routing_guard=guard), guard=guard)
        thalamus.submit(Event(id="low", cls=EventClass.EXTERNAL, text="human says: keep going", tick=0))
        vital = thalamus.submit(
            Event(id="high", cls=EventClass.EXTERNAL, text="human says: wake up", tick=0, vital=True)
        )
        outcome = await thalamus.sleep_window(span=3, tick=0)
        first = thalamus.peek()
        await thalamus.pump(outcome.ticks, epoch=0)
        return (
            first.id if first else None,
            first.salience if first else 0.0,
            vital.salience,
            outcome.refused,
        )

    held_id, held_salience, vital_salience, refused = asyncio.run(requeue_rank())
    print(
        f"  {len(seeds)} seeds x 3 arousal levels: {checked} dequeues, non-increasing everywhere; "
        f"masked requeue kept {held_id} at salience {held_salience:.3f} "
        f"(vital {vital_salience:.3f}, {refused} bus refusal(s))"
    )
    check(held_id == "high", f"the masked requeue kept the vital event first (got {held_id})")
    check(held_salience >= vital_salience, "the requeued vital event kept its salience")
    check(refused > 0, "the sleep mask refused the crossing (bus-enforced)")


# --------------------------------------------------------------------------- #
# 3. arousal scaling
# --------------------------------------------------------------------------- #


def section_arousal() -> None:
    print("== [3/8] arousal scaling (read off h; the map, printed and asserted monotone) ==")
    print(
        f"  arousal = 1 - exp(-|h| / {AROUSAL_SCALE}); "
        f"drain = 1 + floor({DRAIN_SPAN} * arousal)"
    )
    for h_norm in (0.0, 0.1, 0.5, 1.0, 2.0, 5.0, 20.0):
        value = arousal_of(h_norm)
        print(f"    |h| {h_norm:6.2f} -> arousal {value:.4f} -> drain {drain_budget(value)}")

    events = random_corpus(4242, count=48)

    async def ticks_to_drain(arousal_value: float) -> int:
        bus = Bus(routing_guard=RoutingGuard())
        thalamus = Thalamus(bus=bus)
        thalamus.arousal = arousal_value
        for event in events:
            thalamus.submit(event)
        for tick in range(400):
            await thalamus.pump(tick, epoch=0)
            if not thalamus.pending():
                return tick + 1
        return 400

    sweep = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    drained = [asyncio.run(ticks_to_drain(value)) for value in sweep]
    print("    ticks to drain 48 events: " + ", ".join(
        f"{value:.1f}->{count}" for value, count in zip(sweep, drained)
    ))
    monotone = all(drained[i] >= drained[i + 1] for i in range(len(drained) - 1))
    strict = sum(1 for i in range(len(drained) - 1) if drained[i] > drained[i + 1])
    check(monotone, "higher arousal never drains slower")
    check(strict >= 2, f"the sweep shows real steps, not one plateau (strict drops {strict})")
    check(drained[-1] < drained[0], "full arousal drains strictly faster than rest")

    # The read itself: bounded, zero at rest, monotone, and dead on a poisoned state.
    values = [arousal_of(norm) for norm in (0.0, 0.25, 0.5, 1.0, 4.0, 16.0)]
    check(all(0.0 <= value <= 1.0 for value in values), "arousal is bounded in [0,1]")
    check(values[0] == 0.0, "arousal is 0 at rest")
    check(all(values[i] < values[i + 1] for i in range(len(values) - 1)), "arousal is strictly increasing in |h|")
    check(arousal_of(float("nan")) == 0.0, "a non-finite |h| reads as 0 arousal")

    # Non-actuation: the request exists, is bounded by the gate's own range, and
    # there is no path from it to tau.
    requests = [shorten_tau_to(s) for s in (0.0, 0.49, 0.5, 0.8, 1.0)]
    print(f"    shorten_tau_to over salience 0..1: {requests}")
    check(requests[0] is None and requests[1] is None, "below the floor the thalamus asks for nothing")
    check(all(TAU_MIN_MS <= value <= TAU_MAX_MS for value in requests if value is not None),
          "every request is inside the gate's own cadence range")
    check(requests[-1] == TAU_MIN_MS, "salience 1.0 asks for the gate's own floor")


# --------------------------------------------------------------------------- #
# 4. timer exactness
# --------------------------------------------------------------------------- #


def section_timers() -> None:
    print("== [4/8] TIMER exactness (a deferred Cmd fires at exactly t+n) ==")
    rows = [row for row in corpus_rows() if row["class"] == "TIMER"]
    off_by_one = 0
    early = 0

    async def one(row: dict) -> tuple[int, int | None, int]:
        bus = Bus(routing_guard=RoutingGuard())
        thalamus = Thalamus(bus=bus)
        thalamus.arousal = 0.9
        emitted = int(row["arrival"])
        delay = int(row["after_ticks"])
        scheduled = thalamus.schedule_cmd(f"(after-ticks {delay})", emitted_tick=emitted)
        check(scheduled is not None and scheduled.due == emitted + delay, f"{row['id']}: due tick")
        admitted_at: int | None = None
        early_at_due_minus_one = False
        for tick in range(emitted, emitted + delay + 2):
            await thalamus.pump(tick, epoch=0)
            if admitted_at is None and thalamus.admissions:
                admitted_at = thalamus.admissions[0].admitted_tick
            if tick == emitted + delay - 1 and thalamus.admissions:
                early_at_due_minus_one = True
        return delay, admitted_at, 1 if early_at_due_minus_one else 0

    for row in rows:
        delay, admitted_at, was_early = asyncio.run(one(row))
        expected = int(row["arrival"]) + delay
        if admitted_at != expected:
            off_by_one += 1
            print(f"  {row['id']}: fired at {admitted_at}, expected exactly {expected}")
        early += was_early

    print(f"  {len(rows)} deferral(s) from the corpus; {off_by_one} off by one; "
          f"{early} fired a tick early")
    check(off_by_one == 0, f"every timer fired at exactly t+n ({off_by_one} did not)")
    check(early == 0, f"no timer fired at t+n-1 ({early} did)")

    # (defer-to-tick T) is the absolute form of the same piece of data.
    async def absolute() -> tuple[int | None, bool]:
        thalamus = Thalamus(bus=Bus(routing_guard=RoutingGuard()))
        thalamus.schedule_cmd("(defer-to-tick 12)", emitted_tick=5)
        for tick in range(5, 14):
            await thalamus.pump(tick, epoch=0)
            if thalamus.admissions:
                return thalamus.admissions[0].admitted_tick, thalamus.admissions[0].admitted_tick == 12
        return None, False

    fired_at, exact = asyncio.run(absolute())
    print(f"  (defer-to-tick 12) emitted at 5 -> admitted at {fired_at}")
    check(exact, "(defer-to-tick T) fired at exactly T")

    # A non-deferral Cmd is not a timer, and a past deadline is refused.
    thalamus = Thalamus()
    check(thalamus.schedule_cmd("(emit slot-3)", emitted_tick=0) is None,
          "a plain Cmd is not a deferral")
    try:
        thalamus.schedule_cmd("(after-ticks -2)", emitted_tick=4)
        check(False, "a timer in the past was refused")
    except Exception as exc:
        check("may not be scheduled in the past" in str(exc), "a timer in the past is refused")


# --------------------------------------------------------------------------- #
# 5. alarm wiring
# --------------------------------------------------------------------------- #


def section_alarms() -> None:
    print("== [5/8] ALARM wiring (a telemetry threshold cross becomes a payload-bearing event) ==")
    with tempfile.TemporaryDirectory(prefix="aion-thal-alarm-") as tmp:
        log = TelemetryLog(Path(tmp) / "telemetry.sqlite").open()
        try:
            log.record_tick(tick=BENIGN_ROW["tick"], channel_counts={"sensory": 1})
            log.conn.execute(
                "INSERT OR REPLACE INTO ticks (tick, g, tau_ms, route, flush, sensory_mask)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (
                    ALARM_ROW["tick"], ALARM_ROW["g"], ALARM_ROW["tau_ms"],
                    ALARM_ROW["route"], ALARM_ROW["flush"], ALARM_ROW["sensory_mask"],
                ),
            )
            log.conn.commit()
            thalamus = Thalamus(bus=Bus(routing_guard=RoutingGuard()))
            quiet = thalamus.poll_telemetry(log, tick=BENIGN_ROW["tick"])
            loud = thalamus.poll_telemetry(log, tick=ALARM_ROW["tick"])
        finally:
            log.close()

    print(f"  benign tick {BENIGN_ROW['tick']}: {len(quiet)} alarm(s); "
          f"crossed tick {ALARM_ROW['tick']}: {[event.payload['threshold'] for event in loud]}")
    check(quiet == [], "a tick inside every bound raises no alarm")
    thresholds = {event.payload["threshold"] for event in loud}
    check(thresholds == {field for field, _, _ in ALARM_BOUNDS.values()},
          f"both crossed thresholds raised an event (got {sorted(thresholds)})")
    for event in loud:
        check(event.cls is EventClass.ALARM, f"{event.id}: the class is ALARM")
        check(event.payload["value"] > event.payload["bound"], f"{event.id}: the payload carries the cross")
        check(thalamus.pending() >= 1, f"{event.id}: the alarm is queued, not just logged")
    # And the alarm actually competes: it outranks a routine external event.
    routine = thalamus.submit(Event(id="routine", cls=EventClass.EXTERNAL, text="human says: carry on", tick=9))
    top = thalamus.peek()
    print(f"  queued top: {top.id} salience {top.salience:.3f} over routine {routine.salience:.3f}")
    check(top.cls is EventClass.ALARM, "an ALARM outranks a routine external event")


# --------------------------------------------------------------------------- #
# 6. the vital class
# --------------------------------------------------------------------------- #


def section_vital() -> None:
    print("== [6/8] VITAL: default OFF (queued, mask holds, first after wake) / ON (early wake) ==")
    rows = {row["id"]: row for row in corpus_rows()}
    vital = event_of(rows["ev-vital-human"])
    others = [
        event_of(rows["ev-0003"]),
        event_of(rows["ev-0004"]),
        event_of(rows["ev-0005"]),
    ]

    async def window(vital_enabled: bool, span: int) -> dict:
        from aion.sim.world import CoreGuard

        guard = CoreGuard()
        thalamus = Thalamus(bus=Bus(routing_guard=guard), guard=guard, vital=vital_enabled)
        thalamus.arousal = 0.5
        for event in others:
            thalamus.submit(event)
        thalamus.submit(vital)
        outcome = await thalamus.sleep_window(span=span, tick=0)
        admitted_during_sleep = len(thalamus.admissions)
        first_after = await thalamus.pump(span + 1, epoch=0)
        return {
            "outcome": outcome,
            "admitted_during_sleep": admitted_during_sleep,
            "pending_after": outcome.pending,
            "first_after": first_after,
            "top_before": None,
        }

    off = asyncio.run(window(False, span=6))
    on = asyncio.run(window(True, span=6))
    print(
        f"  OFF: {off['outcome'].ticks}/{off['outcome'].span} masked ticks, "
        f"{off['outcome'].refused} bus refusal(s), {off['admitted_during_sleep']} admitted during sleep, "
        f"{off['outcome'].pending} still queued -> first after wake "
        f"{off['first_after'].events if off['first_after'] else None}"
    )
    print(
        f"  ON:  {on['outcome'].ticks}/{on['outcome'].span} masked ticks, woke_early "
        f"{on['outcome'].woke_early}, maintenance_required {on['outcome'].maintenance_required}, "
        f"first after wake {on['first_after'].events if on['first_after'] else None}"
    )
    check(off["outcome"].refused > 0, "OFF: the mask refused the crossing at the bus")
    check(off["admitted_during_sleep"] == 0, "OFF: nothing was admitted during sleep")
    check(off["outcome"].pending >= 1, "OFF: the vital event was not lost")
    check(off["outcome"].ticks == off["outcome"].span, "OFF: the span ran to its end (no early wake)")
    check(
        off["first_after"] is not None and off["first_after"].events[0] == "ev-vital-human",
        "OFF: the vital event is the FIRST thing admitted after wake",
    )
    check(on["outcome"].woke_early, "ON: a vital event ended the masked window early")
    check(on["outcome"].ticks < on["outcome"].span, "ON: the window was shorter than the span")
    check(on["outcome"].maintenance_required, "ON: the cycle's maintenance is still required")
    check(
        on["first_after"] is not None and on["first_after"].events[0] == "ev-vital-human",
        "ON: the wake honored the vital event on the next crossing",
    )

    # The marker is narrow: no other class may carry it, and no other class wakes.
    thalamus = Thalamus(vital=False)
    refused: list[str] = []
    for cls, payload in (
        (EventClass.ALARM, {}),
        (EventClass.TIMER, {}),
        (EventClass.VITAL, {}),
    ):
        try:
            thalamus.submit(Event(id=f"bad-{cls.value}", cls=cls, text="bad", tick=0, vital=True, payload=payload))
        except Exception as exc:
            refused.append(f"{cls.value}: {exc}")
    check(len(refused) == 3, f"ALARM/TIMER/VITAL may not carry the marker ({len(refused)}/3 refused)")
    try:
        thalamus.submit(Event(id="host-no-stop", cls=EventClass.HOST, text="host: shutdown", tick=0, vital=True))
        check(False, "a HOST event without a stop_condition was refused")
    except Exception as exc:
        check("stop_condition" in str(exc), "a vital HOST event must carry a stop_condition")
    decision = thalamus.wake_decision(Event(id="x", cls=EventClass.EXTERNAL, text="t", tick=0))
    check(not decision.honored, "a non-vital event may not request wake even with the flag on")
    print(f"  refused markers: {refused}")


# --------------------------------------------------------------------------- #
# 7. topology
# --------------------------------------------------------------------------- #


def section_topology() -> None:
    print("== [7/8] topology unchanged (no channel, no node, one sensory envelope per tick) ==")
    names = tuple(CHANNELS)
    print(f"  channels: {names}")
    check(
        names == (
            "sensory", "dmn_out", "jev_out", "ode_state", "cen_out",
            "prolog_out", "effector", "render",
        ),
        "the channel table is the eight it was",
    )
    sensory = CHANNELS["sensory"]
    edges = {(src, dst, kind) for src, dst, kind in sensory.admits}
    check(edges == {(Node.SENSORY, Node.ODE, Kind.SENSORY)}, "the sensory channel admits SENSORY->ODE only")
    forbidden = [(Node.SENSORY, Node.DMN), (Node.SENSORY, Node.CEN), (Node.SENSORY, Node.PROLOG)]
    check(all(not any(src is a and dst is b for src, dst, _ in edges) for a, b in forbidden),
          "no SENSORY->DMN / SENSORY->CEN / SENSORY->PROLOG edge exists")
    check("THALAMUS" not in {node.value for node in Node},
          "no THALAMUS node was added (the relay speaks as SENSORY, the only sender the channel has)")

    # One sensory envelope per tick, even with a burst queued; the edges observed
    # on a wired session are the stub's edges.
    async def wired() -> tuple[dict[str, int], set[tuple[str, str, str]], int, dict]:
        thalamus = Thalamus()
        world = World(SimConfig(ticks=10), thalamus=thalamus)
        observed: set[tuple[str, str, str]] = set()
        sensory_per_tick: dict[float, int] = {}

        def record(channel: str):
            def callback(envelope):
                observed.add((envelope.src.value, envelope.dst.value, envelope.kind.value))
                if channel == "sensory":
                    # keyed on ts: the session epoch is one value for the whole run,
                    # the tick is the frame the edge belongs to.
                    sensory_per_tick[envelope.ts] = sensory_per_tick.get(envelope.ts, 0) + 1
            return callback

        for name in world.bus.channel_names:
            world.bus.subscribe(name, record(name))
        for index in range(4):
            thalamus.submit(
                Event(id=f"burst-{index}", cls=EventClass.EXTERNAL, text=f"human says: burst {index}", tick=0)
            )
        try:
            report = await world.wake(10)
        finally:
            status = thalamus.status()
            world.close()
        return sensory_per_tick, observed, report.admitted, status

    sensory_per_tick, observed, admitted, status = asyncio.run(wired())
    print(f"  wired session: {status['crossed']} thalamic crossing(s), "
          f"sensory envelopes per tick {sorted(set(sensory_per_tick.values()))}, "
          f"{admitted} admitted tick(s)")
    check(set(sensory_per_tick.values()) == {1}, "exactly one sensory envelope per tick (a burst is one)")
    # The stub's ten edges (tests/bus/test_world.py asserts they are exactly the
    # loop's). The full wiring publishes a SUBSET of them -- it calls the Judge and
    # the working memory directly rather than over the wire -- so the claim here is
    # that the thalamus added no edge outside that set, and that the one edge it
    # speaks on is the existing SENSORY -> ODE.
    stub_edges = {
        ("SENSORY", "ODE", "SENSORY"),
        ("DMN", "JEV", "CANDIDATE"),
        ("JEV", "ODE", "SEMVEC"),
        ("ODE", "CEN", "GATE_DECISION"),
        ("ODE", "CEN", "CANDIDATE"),
        ("CEN", "PROLOG", "PROLOG_QUERY"),
        ("PROLOG", "CEN", "PROLOG_RESULT"),
        ("CEN", "DMN", "INVARIANT"),
        ("CEN", "EFFECTOR", "CMD"),
        ("CEN", "RENDER", "RENDER_TEXT"),
    }
    check(observed <= stub_edges, f"every wired edge is one of the stub's ten (extra {sorted(observed - stub_edges)})")
    check(("SENSORY", "ODE", "SENSORY") in observed, "the relay speaks on the existing sensory edge")
    check(not any(src == "SENSORY" and dst != "ODE" for src, dst, _ in observed),
          "no envelope leaves SENSORY for anything but the ODE")
    check(status["crossed"] <= 4, "a burst of four crossed in no more crossings than it had events")


# --------------------------------------------------------------------------- #
# 8. residue
# --------------------------------------------------------------------------- #


def section_residue() -> None:
    print("== [8/8] residue == 0 after every reduction (the thalamus adds no clause) ==")

    async def session() -> dict:
        thalamus = Thalamus()
        world = World(SimConfig(ticks=10), thalamus=thalamus)
        try:
            for index in range(3):
                thalamus.submit(
                    Event(id=f"r-{index}", cls=EventClass.ALARM, text=f"divergence: backlog {index}", tick=0)
                )
            wake = await world.wake(10)
            residues = [record.residue for record in wake.records]
            dynamic_before = int(world.wm.dynamic_clause_count())
            sleep = world.sleep()
            dynamic_after = int(world.wm.dynamic_clause_count())
        finally:
            world.close()
        return {
            "residues": residues,
            "max": max(residues),
            "dynamic_before": dynamic_before,
            "dynamic_after": dynamic_after,
            "report": sleep,
            "epochs": (sleep.epoch_before, sleep.epoch_after),
        }

    out = asyncio.run(session())
    print(
        f"  residues per tick: max {out['max']} over {len(out['residues'])} tick(s); "
        f"engine dynamic clauses {out['dynamic_before']} before sleep, "
        f"{out['dynamic_after']} after; cycle residue_after {out['report'].residue_after}; "
        f"epoch {out['epochs'][0]} -> {out['epochs'][1]}"
    )
    check(out["max"] == 0, "residue 0 after every reduction")
    check(out["dynamic_before"] == 0, "the engine holds no dynamic clause mid-session")
    check(out["report"].residue_after == 0, "the sleep cycle left the engine empty")
    check(out["epochs"][1] > out["epochs"][0], "the cycle's epoch bookkeeping still ran")


def section_non_actuation() -> None:
    """tau is the gate's map of (load, safety); nothing else contributes."""

    async def run() -> list[tuple[float, float, float]]:
        thalamus = Thalamus()
        world = World(SimConfig(ticks=10), thalamus=thalamus)
        try:
            for index in range(3):
                thalamus.submit(
                    Event(id=f"n-{index}", cls=EventClass.ALARM, text=f"telemetry alarm {index}", tick=0, urgency=0.9)
                )
            report = await world.wake(10)
        finally:
            world.close()
        return [(record.tau_ms, list(record.load), record.safety) for record in report.records]

    rows = asyncio.run(run())
    # The gate reads the load measured at the PREVIOUS boundary (that is the
    # closed loop: the tick's decision is a function of the last load), so the
    # claim is per-tick and starts at tick 1.
    pairs = [
        (rows[index][0], cadence_ms(rows[index - 1][1], rows[index][2]))
        for index in range(1, len(rows))
    ]
    worst = max(abs(tau - expected) for tau, expected in pairs)
    print(
        f"  non-actuation of tau: worst |tau_ms - cadence_ms(prev load, safety)| = "
        f"{worst:.2e} over {len(pairs)} tick(s) (tick 0 runs on the shipped 0.5 load)"
    )
    check(worst < 1e-6, "the thalamus never writes tau (the composed decision is the gate's own map)")


# --------------------------------------------------------------------------- #


def main() -> int:
    began = time.perf_counter()
    print(f"thalamus gate: corpus {CORPUS.name} "
          f"({json.loads(MANIFEST.read_text(encoding='utf-8'))['count']} events, "
          f"seed {json.loads(MANIFEST.read_text(encoding='utf-8'))['seed']})")
    section_latency()
    print()
    section_ordering()
    print()
    section_arousal()
    print()
    section_timers()
    print()
    section_alarms()
    print()
    section_vital()
    print()
    section_topology()
    print()
    section_residue()
    section_non_actuation()
    elapsed = time.perf_counter() - began
    print()
    if FAILURES:
        print(f"THALAMUS GATE: FAIL ({len(FAILURES)} assertion(s), {elapsed:.1f}s)")
        for failure in FAILURES:
            print(f"  - {failure}")
        return 1
    print(f"THALAMUS GATE: PASS (every assertion held, {elapsed:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
