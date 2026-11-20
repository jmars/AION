#!/usr/bin/env python3
"""The WORLD-WIRING driver: what the gate PRINTS and what it ASSERTS.

The unit is four pieces of wiring into ``aion.sim.world.World``, and this driver
measures each one on a real session rather than on a stub:

  1. THE DAYTIME IMAGE EDGE (#19) -- a reference rides the sensory payload
     ALONGSIDE the 8-dim stimulus (the vector is law), the ODE's admission decision
     admits or HOLDS the pair, and only an admitted reference is latched into the
     DMN's next emission. The CPU generator records it; the live seat's request body
     renders it. Also measured: the corpus is byte-equal to its generator.
  2. THE TIMER INTAKE (#20) -- a deferred Cmd (``(after-ticks N)``) is DATA, the
     relay schedules it, and it fires at EXACTLY ``t + N`` in a live session.
  3. THE ALARM INTAKE (#20) -- the telemetry row the tick just wrote is read back
     by ``poll_telemetry``; a crossed threshold becomes an ALARM event. The rate is
     PRINTED (the alarm flood is a finding, not a bar this unit may move).
  4. AROUSAL IS REQUEST-ONLY (#20) -- the composed cadence over a wired session is
     the gate's own map of (load, safety): the relay never writes tau.
  5. THE EARLY WAKE (#20) -- the sleep boundary consults the vital class; the flag
     decides, and the maintenance pass runs either way.
  6. THE EFFECTOR SUBSCRIPTION (#17) -- a supplied executor is SUBSCRIBED to the
     loop's command edge: real CMD envelopes published on it are refused per the
     whitelist or executed per it, an UNSUBSCRIBED executor ignores the very same
     publish, and the journal is BOUNDED (its ring stays at capacity under a flood
     while its counter grows). AMENDED under the human's ruling: the claim used to
     be anchored on the loop's OWN Cmd publish, which was a fake -- nothing is
     published on a tick now, and the probe's traffic is the gate's own.
  7. THE LOAD VECTOR'S PROVENANCE (#25) -- the four channels traced to their
     sources on BOTH tiers, with the docstring's old claim corrected.

CPU tier ONLY: no network, no model endpoint, no container, no GPU, no download.
Every number here is MEASURED by this run; the readings are labelled
INTERPRETATION, and nothing is a PROJECTION unless it says so.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import sys
import tempfile
from pathlib import Path

AION = Path(__file__).resolve().parents[2]
if str(AION) not in sys.path:
    sys.path.insert(0, str(AION))

from aion.bus.envelope import Kind, Node                          # noqa: E402
from aion.dmn.generator import DmnConfig, DmnError, FixtureDmn, VllmDmn  # noqa: E402
from aion.effect.executor import JOURNAL_CAPACITY, Executor, ExecutorConfig  # noqa: E402
from aion.guard.tags import build_envelope                        # noqa: E402
from aion.interface.sensory import SensoryEncoder, load_corpus    # noqa: E402
from aion.interface.thalamus import Event, EventClass, Thalamus   # noqa: E402
from aion.regulator.gate import cadence_ms                        # noqa: E402
from aion.sim.world import SimConfig, World                       # noqa: E402
from aion.telemetry.log import TelemetryLog                       # noqa: E402

CORPUS = AION / "fixtures" / "vision"
LONG_TICKS = 400
SHORT_TICKS = 60
LEVEL = 2
FAILURES: list[str] = []


def require(ok: bool, why: str) -> None:
    if ok:
        print(f"  [ok] {why}")
    else:
        print(f"  [FAIL] {why}")
        FAILURES.append(why)


def measured(line: str) -> None:
    print(f"  MEASURED {line}")


def interpretation(line: str) -> None:
    print(f"  INTERPRETATION {line}")


def head(title: str) -> None:
    print(f"\n== {title} ==")


# --------------------------------------------------------------------------- #
# 1. the daytime image edge
# --------------------------------------------------------------------------- #


def section_image() -> None:
    head("[1/7] the daytime image edge (#19): a reference rides the stimulus, the "
         "gate admits the PAIR")

    # The corpus is an input to a deterministic loop, so it must be a function of
    # its generator: regenerate in memory and compare to what is committed.
    import importlib.util

    spec = importlib.util.spec_from_file_location("vision_fixture", CORPUS / "generate.py")
    vision_generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vision_generator)

    files = vision_generator.generate()
    committed = {name: (CORPUS / name).read_bytes() for name in files}
    require(files == committed, "the committed corpus is byte-equal to its generator")
    manifest = json.loads((CORPUS / "manifest.json").read_text(encoding="utf-8"))
    require(manifest == vision_generator.manifest(files),
            "the manifest is byte-equal to the one the generator writes")
    refs = load_corpus(CORPUS)
    measured(f"corpus: {len(refs)} reference(s), "
             f"{sum(len(data) for data in files.values())} bytes total, ids "
             f"{[ref.id for ref in refs]}")

    # The vector is LAW: the same object with and without an image encodes to the
    # same eight numbers.
    encoder = SensoryEncoder()
    bare = encoder.encode({"tick": 3, "text": "a line"})
    dressed = encoder.encode({"tick": 3, "text": "a line"}, image=refs[0])
    require(bare.vector == dressed.vector and len(bare.vector) == 8,
            "an image does not move the 8-dim stimulus vector (it rides alongside)")
    payload = dressed.as_payload()
    require(payload["payload"]["image"]["id"] == refs[0].id
            and payload["stimulus"] == list(bare.vector),
            "the sensory payload carries the reference next to the same vector")

    # The live seat's request body renders it, and its bytes are digest-verified.
    dmn = VllmDmn(DmnConfig(seed=0, image_root=str(CORPUS)))
    body = dmn.request_body("prompt", (), refs[0].b64(CORPUS), ())
    parts = body["messages"][1]["content"]
    require(isinstance(parts, list) and any(part.get("type") == "image_url" for part in parts),
            "the live prompt renders the reference as an image_url content part")
    try:
        VllmDmn(DmnConfig(seed=0, endpoint="http://127.0.0.1:9")).emit(0, image=refs[0])
        require(False, "an image with no configured corpus root is refused")
    except DmnError as exc:
        require("image_root" in str(exc),
                "an image with no configured corpus root is refused (never silently text-only)")
    require(getattr(FixtureDmn, "accepts_image", False)
            and getattr(VllmDmn, "accepts_image", False),
            "both generators declare the capability the world checks")

    # THE SESSION. An unwired world (no relay) with a corpus and the fixture seam:
    # the latch is observable because the generator records what it was handed.
    with tempfile.TemporaryDirectory(prefix="aion-world-img-") as directory:
        config = SimConfig(ticks=SHORT_TICKS, level=LEVEL, image_period=3)
        with World(config, state_dir=directory, seeded_dmn=FixtureDmn(DmnConfig(seed=0)),
                   image_corpus=CORPUS) as world:
            seen: list[dict] = []

            def capture(envelope) -> None:
                if envelope.kind is Kind.SENSORY:
                    seen.append(dict(envelope.payload.payload))

            world.bus.subscribe("sensory", capture)
            report = asyncio.run(world.wake(SHORT_TICKS))
            day = list(world.day)
            handed = list(world.seeded_dmn.images)

    carried = [row for row in day if row["image"] is not None]
    admitted = [row for row in carried if row["image_admitted"]]
    refused = [row for row in carried if not row["image_admitted"]]
    measured(f"session: {SHORT_TICKS} ticks, {len(carried)} tick(s) carried a reference, "
             f"{len(admitted)} admitted by the gate, {len(refused)} held back; "
             f"report says {report.images_admitted}/{report.images_refused}")
    require(len(carried) > 0 and len(admitted) > 0, "the day carried images and the gate admitted some")
    require(len(refused) > 0, "the session also HELD an image back (the refusal path is exercised)")
    require(report.images_admitted == len(admitted) and report.images_refused == len(refused),
            "the report's two counters are the day's own rows")
    published_ids = {
        entry["image"]["id"] for entry in seen
        if isinstance(entry, dict) and isinstance(entry.get("image"), dict)
    }
    require(all(row["image"]["id"] in published_ids for row in carried),
            "every carried reference was published on the sensory channel")

    # THE LATCH: the generator is handed exactly the references the gate admitted,
    # one tick later -- and a refusal leaves the latch where it was.
    expected = [row["dmn_image"] for row in day[:-1] if row["dmn_image"]]
    require(handed == expected,
            "the generator was handed exactly the admitted references, in order")
    require(all(row["image"]["id"] != day[index + 1]["dmn_image"]
                for index, row in enumerate(day[:-1])
                if row["image"] is not None and not row["image_admitted"]),
            "an image the gate HELD BACK never became the DMN's conditioning reference")
    require(all(day[index + 1]["dmn_image"] == row["dmn_image"]
                for index, row in enumerate(day[:-1])
                if row["image"] is not None and not row["image_admitted"]),
            "a refusal leaves the latch untouched (the pair is admitted as a unit)")
    require(all(row["image"]["path"].startswith(("gradient", "checker", "stripes", "cross",
                                                 "noise", "border")) for row in carried),
            "every reference is corpus-relative (no host path rides the wire)")
    interpretation("the CPU generator RECORDS the reference and does not render it: the "
                   "fixture tier proves the seam, the live seat's use of the bytes is the "
                   "real tier's question")

    # THE WIRED CASE: a relay crossing every tick carries the reference on its burst,
    # so attaching a thalamus does not silently switch vision off.
    with tempfile.TemporaryDirectory(prefix="aion-world-img2-") as directory:
        thalamus = Thalamus()
        world = World(SimConfig(ticks=12, level=LEVEL, image_period=2), state_dir=directory,
                      thalamus=thalamus, image_corpus=CORPUS)
        for index in range(12):
            thalamus.submit(Event(id=f"e{index:02d}", cls=EventClass.EXTERNAL,
                                  text=f"human says: note {index}", tick=0))
        try:
            wired = asyncio.run(world.wake(12))
            wired_day = list(world.day)
        finally:
            world.close()
    burst_carried = [row for row in wired_day if row["image"] is not None]
    measured(f"wired session: {thalamus.crossed} crossing(s), {len(burst_carried)} tick(s) "
             f"carried a reference ON THE BURST, {wired.images_admitted} admitted")
    require(len(burst_carried) > 0,
            "with a relay attached the reference rides the BURST (vision is not switched off)")
    require(all(row["image"]["id"] == row["dmn_image"] or not row["image_admitted"]
                for row in burst_carried if row["image_admitted"]),
            "a burst-carried reference is latched exactly like a bare one")


# --------------------------------------------------------------------------- #
# 2-4. the wired session: timer, alarm, arousal
# --------------------------------------------------------------------------- #


def wired_session() -> dict:
    """One long wired session, reused by the timer/alarm/arousal/journal sections."""

    directory = tempfile.mkdtemp(prefix="aion-world-wired-")
    thalamus = Thalamus()
    executor = Executor(ExecutorConfig(root=Path(directory)))
    with TelemetryLog(Path(directory) / "telemetry.db") as log:
        world = World(
            SimConfig(ticks=LONG_TICKS, level=LEVEL, cmd_deferral=3),
            state_dir=Path(directory) / "state", telemetry=log, thalamus=thalamus,
            executor=executor,
        )
        report = asyncio.run(world.wake(LONG_TICKS))
        journal_after_first = len(executor.journal)
        refused_after_first = executor.refused
        # A SECOND session continues the same run: the journal must not move.
        asyncio.run(world.wake(SHORT_TICKS))
        journal_after_second = len(executor.journal)
        refused_after_second = executor.refused
        sleep = world.sleep()
        woke = world.woke_early
        reason = world.wake_reason
        world.close()
    return {
        "thalamus": thalamus, "executor": executor, "report": report,
        "journal": (journal_after_first, journal_after_second),
        "refused": (refused_after_first, refused_after_second),
        "sleep": sleep, "woke_early": woke, "wake_reason": reason,
    }


def section_timer(out: dict) -> None:
    head("[2/7] the TIMER intake (#20): a deferred Cmd fires at exactly t + N")
    thalamus: Thalamus = out["thalamus"]
    timers = [event for event in thalamus.events if event.cls is EventClass.TIMER]
    admissions = [entry for entry in thalamus.admissions if entry.cls is EventClass.TIMER]
    exact = [
        entry.arrival - int(next(
            event.scheduled_tick for event in thalamus.events
            if event.id == entry.event_id and event.scheduled_tick is not None
        )) if any(event.id == entry.event_id and event.scheduled_tick is not None
                  for event in thalamus.events) else None
        for entry in admissions
    ]
    measured(f"{len(timers)} TIMER event(s) scheduled, {len(admissions)} admitted; "
             f"arrival - scheduled_tick = {sorted(set(x for x in exact if x is not None))} "
             f"(the Cmd's own delay is 3)")
    require(len(admissions) > 0, "the live loop's deferred Cmds became TIMER events that fired")
    require(all(x == 3 for x in exact if x is not None),
            "every timer fired at EXACTLY its scheduled tick + the Cmd's delay")
    require(all(entry.arrival >= 0 for entry in admissions), "every timer's arrival is a real tick")
    interpretation("the Cmd the loop emits under a relay is `(after-ticks 3)` -- the TEA "
                   "'do at t+delta' as DATA; the effector refuses it (no such whitelist "
                   "shape), which is the executor's measured state, not this unit's bar")


def section_alarm(out: dict) -> None:
    head("[3/7] the ALARM intake (#20): the tick's own telemetry row raises the alarm")
    thalamus: Thalamus = out["thalamus"]
    alarms = [event for event in thalamus.events if event.cls is EventClass.ALARM]
    report = out["report"]
    measured(f"{len(alarms)} ALARM event(s) over {report.ticks} tick(s) "
             f"({len(alarms) / report.ticks:.3f}/tick), queue depth at the end "
             f"{thalamus.pending()}, timers pending {len(thalamus._timers)}")
    require(len(alarms) > 0, "a telemetry threshold cross became an ALARM event in the live loop")
    require(all("threshold" in event.payload and "bound" in event.payload for event in alarms),
            "every alarm carries the threshold, the value and the bound it crossed")
    require(all(event.payload["value"] > event.payload["bound"] for event in alarms),
            "every alarm's value really crossed its bound")
    require(thalamus.pending() <= 8,
            "the alarm intake did not grow the queue without bound (a starved loop drains later)")
    interpretation(f"the cadence alarm bound is {300.0} ms and the gate's own range is "
                    f"[10, 5000] ms, so a session whose pressure is above ~0.24 alarms on "
                    f"EVERY tick: the flood is MEASURED here and the lever (the thalamus "
                    f"unit's ALARM_BOUNDS) is not this unit's bar to move")


def section_arousal(out: dict) -> None:
    head("[4/7] arousal is REQUEST-ONLY (#20): the relay never writes tau")
    records = out["report"].records
    pairs = [
        (records[index].tau_ms, cadence_ms(list(records[index - 1].load), records[index].safety))
        for index in range(1, len(records))
    ]
    worst = max(abs(tau - expected) for tau, expected in pairs)
    measured(f"worst |tau_ms - cadence_ms(prev load, safety)| = {worst:.2e} over "
             f"{len(pairs)} tick(s) of a wired session")
    require(worst < 1e-6, "the composed cadence is the gate's own map: the thalamus actuated nothing")


# --------------------------------------------------------------------------- #
# 5. the early wake
# --------------------------------------------------------------------------- #


def section_wake() -> None:
    head("[5/7] the early wake (#20): the flag decides, the maintenance always runs")

    def run(vital: bool) -> dict:
        with tempfile.TemporaryDirectory(prefix="aion-world-wake-") as directory:
            thalamus = Thalamus(vital=vital)
            world = World(SimConfig(ticks=6, level=LEVEL), state_dir=directory,
                          thalamus=thalamus)
            try:
                report = asyncio.run(world.wake(6))
                # An event that arrives AT the sleep boundary, which is the case the
                # vital class exists for: the mask is on, the queue holds it.
                thalamus.submit(Event(id="ev-vital-human", cls=EventClass.EXTERNAL,
                                      text="human says: stop now", tick=6, vital=True))
                pending_before = thalamus.vital_pending()
                sleep = world.sleep()
                return {
                    "admitted": report.admitted,
                    "woke_early": world.woke_early,
                    "reason": world.wake_reason,
                    "pending": pending_before is not None,
                    "residue": sleep.residue_after,
                    "epoch": (sleep.epoch_before, sleep.epoch_after),
                    "tables": sleep.tables_before,
                }
            finally:
                world.close()

    off = run(vital=False)
    on = run(vital=True)
    measured(f"flag OFF: vital pending {off['pending']}, woke_early {off['woke_early']}, "
             f"cycle residue {off['residue']}, epoch {off['epoch']}")
    measured(f"flag ON:  vital pending {on['pending']}, woke_early {on['woke_early']}, "
             f"cycle residue {on['residue']}, epoch {on['epoch']}")
    require(off["pending"] and not off["woke_early"],
            "OFF: the vital event queues and the mask holds (the default is protected)")
    require(on["pending"] and on["woke_early"],
            "ON: the vital event ends the quiet early")
    require(off["residue"] == 0 and on["residue"] == 0 and on["epoch"][1] > on["epoch"][0],
            "either way the maintenance pass ran (the wake shortens the quiet, never the cycle)")
    interpretation("the world has no masked tick window of its own (the cycle's mask is "
                   "internal), so what it owns is the consultation and its record; the "
                   "masked SPAN is the relay's own sleep_window")


# --------------------------------------------------------------------------- #
# 6. the effector subscription and the bounded journal
# --------------------------------------------------------------------------- #

#: The flood the subscription claim is proved on. The claim is about a CHANNEL and a
#: SUBSCRIPTION, not about what the loop happens to emit, so the traffic is the
#: gate's own: > JOURNAL_CAPACITY so the ring wraps, twice so the counter climbs.
FLOOD = 300


def _cmd(sexpr: str, *, id: str) -> object:
    return build_envelope(
        kind=Kind.CMD, payload={"sexpr": sexpr}, src=Node.CEN, dst=Node.EFFECTOR,
        id=id, ts=0.0, epoch=0, producer="world.gate",
    )


def _flood(world: World, count: int, *, tag: str) -> None:
    """Publish ``count`` real CMD envelopes on the channel the loop owns.

    They go through the bus, so the World's own seam (``_forward_cmd``) is what
    hands them to a supplied executor -- the publish path, not a direct call.
    """

    async def run() -> None:
        for index in range(count):
            await world.bus.publish(
                "cen_out", _cmd(f"(emit slot-{index})", id=f"{tag}-{index}"))

    asyncio.run(run())


def subscription_probe() -> dict:
    """The subscription claim (#17), AMENDED: proved on its own traffic.

    The old claim was "a supplied executor consumes THE LOOP'S OWN Cmd publish". The
    loop's Cmd was a fake -- a ``(emit slot-N)`` shape no whitelist intersects,
    refused by design, one refusal per admitted tick with no action underneath it --
    and the human's ruling ("remove it, if the agent doesnt do anything on a tick,
    thats fine") took it out. The SOURCE of the traffic changes; the INVARIANT does
    not: a supplied executor is SUBSCRIBED to the edge, refuses what the whitelist
    does not admit, executes what it does, and its journal ring stays bounded under a
    flood. An UNSUBSCRIBED executor ignores the very same publish -- that pair is
    the claim, and it is what a filter abusing the name "subscription" would fail.
    """

    directory = tempfile.mkdtemp(prefix="aion-world-subscription-")
    root = Path(directory) / "effect"
    root.mkdir()
    (root / "note.txt").write_text("hello", encoding="utf-8")
    probe: dict = {}

    # (a) SUBSCRIBED: the live loop is silent, the edge still carries.
    executor = Executor(ExecutorConfig(root=root))
    with World(SimConfig(ticks=4, level=LEVEL), state_dir=Path(directory) / "state",
               executor=executor) as world:
        asyncio.run(world.wake(4))
        probe["loop_refusals"] = executor.refused
        _flood(world, FLOOD, tag="first")
        probe["refused_first"] = executor.refused
        probe["journal_first"] = len(executor.journal)
        probe["reasons"] = tuple(executor.reasons())
        accepted = executor.execute(_cmd('(read-file "note.txt")', id="env-read"))
        probe["accepted"] = accepted is not None
        probe["executed"] = executor.executed
        probe["workspace"] = len(executor.workspace)
        _flood(world, FLOOD, tag="second")
        probe["refused_second"] = executor.refused
        probe["journal_second"] = len(executor.journal)
        probe["journal_last"] = executor.journal[-1].envelope_id if executor.journal else ""

    # (b) UNSUBSCRIBED: the same publishes reach nothing at all.
    idle = Executor(ExecutorConfig(root=root))
    with World(SimConfig(ticks=4, level=LEVEL), state_dir=Path(directory) / "idle") as world:
        asyncio.run(world.wake(4))
        _flood(world, FLOOD, tag="idle")
    probe["idle"] = (idle.refused, len(idle.journal), idle.executed)
    return probe


def section_effector(out: dict) -> None:
    head("[6/7] the effector subscription (#17) and the BOUNDED journal (P33/P34)")
    first, second = out["journal"]
    refused_first, refused_second = out["refused"]
    measured(f"the LIVE loop's own traffic: {refused_first} refusal(s) after session 1, "
             f"{refused_second} after session 2, journal {first} then {second} -- the loop "
             f"publishes no Cmd (a tick with no action is the honest outcome)")
    require(refused_first == 0 and refused_second == 0,
            "the subscribed executor is SILENT on a live tick (the loop emits no Cmd)")

    probe = subscription_probe()
    measured(f"subscription probe, {FLOOD} synthetic CMD envelopes per flood through the "
             f"World's own `cen_out` seam: {probe['refused_first']} refused / ring "
             f"{probe['journal_first']} after flood 1, {probe['refused_second']} refused / "
             f"ring {probe['journal_second']} after flood 2 (capacity {JOURNAL_CAPACITY}); "
             f"an accepted (read-file \"note.txt\") executed {probe['executed']}, workspace "
             f"{probe['workspace']}; an UNSUBSCRIBED executor: refused {probe['idle'][0]}, "
             f"ring {probe['idle'][1]}, executed {probe['idle'][2]}")
    require(probe["refused_first"] == FLOOD and probe["journal_first"] > 0,
            "a supplied executor is SUBSCRIBED: the synthetic CMD publish reaches it "
            "through the World's own seam, shape by shape")
    require(probe["accepted"] and probe["executed"] == 1,
            "a whitelisted shape on the same edge EXECUTES (the door is an interpreter, "
            "not a filter)")
    require(probe["journal_first"] == JOURNAL_CAPACITY
            and probe["journal_second"] == JOURNAL_CAPACITY,
            "the journal ring stays BOUNDED at JOURNAL_CAPACITY under a flood (P33)")
    require(probe["journal_last"].startswith("second-"),
            "the ring keeps the NEWEST refusals (what a diagnosis reads)")
    require(probe["refused_second"] > probe["refused_first"],
            "the refusal COUNTER is monotone while the ring stays bounded (P34)")
    require(all("emit" in reason for reason in probe["reasons"]),
            "every refusal names the Cmd shape it refused (the whitelist does not "
            "intersect it)")
    require(probe["idle"] == (0, 0, 0),
            "an UNSUBSCRIBED executor ignores the very same publish: nothing lands")
    interpretation("AMENDED claim (#17): 'a supplied executor consumes THE LOOP'S OWN Cmd "
                   "publish' -> 'a supplied executor consumes CMD envelopes on the loop's "
                   "channel and an unsubscribed one does not; the loop itself publishes none "
                   "on a tick'. The source of the traffic changed with the ruling, the "
                   "invariant did not -- and the loop's silence is asserted, so this cannot "
                   "drift back into a fake action unnoticed")


# --------------------------------------------------------------------------- #
# 7. the load vector's provenance
# --------------------------------------------------------------------------- #


def section_provenance() -> None:
    head("[7/7] the load vector's provenance (#25): traced, printed, and the docstring fixed")
    with tempfile.TemporaryDirectory(prefix="aion-world-load-") as directory:
        with World(SimConfig(ticks=4, level=LEVEL), state_dir=directory) as world:
            a = world._load_vector(goal="(holds tick-1 ?what)", inferences=32,
                                   goal_size=24, pending=2)
            b = world._load_vector(goal="(holds tick-1 ?what)", inferences=32,
                                   goal_size=24, pending=2)
            unseen = world._load_vector(goal="(holds tick-1 ?what)", inferences=0,
                                        goal_size=0, pending=0)
            world._sent_goals.add("(holds tick-1 ?what)")
            seen = world._load_vector(goal="(holds tick-1 ?what)", inferences=0,
                                      goal_size=0, pending=0)
            source = inspect.getsource(type(world)._load_vector)
    measured(f"_load_vector(pending=2, inferences=32, goal_size=24) = {a}")
    require(a == b, "the load vector is a pure function of its four arguments")
    require(a == [0.5, 1.0, 0.5, 1.0], "the four channels are the documented scalings")
    require(unseen[1] == 1.0,
            "a goal the loop has never asked is a MISS (the channel reads the loop's own set)")
    require(seen == [0.0, 0.0, 0.0, 0.0],
            "a goal the loop has already asked misses nothing and loads nothing")
    require("time." not in source and "monotonic" not in source,
            "no wall clock is read in the load path (the CPU tier stays reproducible)")
    measured("channel       source                                        real?")
    measured("queue_depth   0 if admitted else 1  (the tick's admission)     loop counter")
    measured("miss          goal not in _sent_goals (the loop's own set)     loop counter")
    measured("solver_steps  reduction.result.inferences (the ENGINE)        REAL telemetry")
    measured("translate_ms  len(goal) -- the goal's SIZE                     loop counter")
    interpretation("3 of the 4 channels are the loop's own counters and ONE is the Prolog "
                   "engine's measured work; the old docstring's claim that the real tier "
                   "'measures the endpoint' was FALSE -- the live tier drives this same tick, "
                   "so both tiers feed the same provenance. Wiring the CEN's measured latency "
                   "into translate_ms would move F on the live tier: a re-derivation question "
                   "for a pre-registered run, recorded and NOT retuned here")


# --------------------------------------------------------------------------- #
# the default path
# --------------------------------------------------------------------------- #


def section_default() -> None:
    head("[0/7] the default path: no kwarg, no corpus, no relay -- and the DRIVEN DMN")
    # THE ONE THING THIS UNIT CHANGED ABOUT THE DEFAULT, stated where a reader meets
    # it first: an unwired world now runs the DRIVEN DMN (ledger #1125 -- the fixed
    # cycle is a workload, never a default). Its invariants are unchanged (no
    # executor, no corpus, one sensory envelope per tick, no image on the wire), and
    # its BEHAVIOUR changed by design: emission is a decision, so a world with
    # nothing to think about is silent and a world with material admits. Both halves
    # are asserted, because "the default loop still runs" is now two claims.
    with tempfile.TemporaryDirectory(prefix="aion-world-default-") as directory:
        config = SimConfig(ticks=6)
        require((config.image_period, config.cmd_deferral) == (0, 0),
                "SimConfig's two new fields default to the old behaviour")
        with World(config, state_dir=directory) as world:
            payloads: list[dict] = []

            def capture(envelope) -> None:
                if envelope.kind is Kind.SENSORY:
                    payloads.append(dict(envelope.payload.payload))

            world.bus.subscribe("sensory", capture)
            report = asyncio.run(world.wake(6))
    require(getattr(world.seeded_dmn, "driven", False),
            "the default DMN is the DRIVEN one (the workload must be asked for)")
    require(world.executor is None and world.image_corpus == (),
            "an unwired world has no executor and no corpus")
    require(report.images_admitted == 0 and report.images_refused == 0,
            "no reference is admitted or refused when no corpus is configured")
    require(all("image" not in payload for payload in payloads),
            "the sensory payload's shape is unchanged when no image rides it")
    require(all(row["image"] is None for row in world.day),
            "no day row carries a reference")
    require(len(world.day) == 6, "the default loop ticks once per tick")
    measured(f"an empty-store default world: {len(report.records)} tick(s), "
             f"{sum(1 for row in world.day if row['candidate'] is not None)} "
             f"emission(s), {report.admitted} admitted -- nothing to think about, so "
             f"nothing was said (design §2)")
    require(report.admitted == 0 and not any(
        row["candidate"] is not None for row in world.day),
        "an empty pool is SILENT (silence is lawful; there was no subject)")

    # AND WITH SOMETHING TO THINK ABOUT IT RUNS AND ADMITS: the same default path,
    # the L2 store ingested, sixty ticks -- the layer-2 session every gate drives.
    with tempfile.TemporaryDirectory(prefix="aion-world-default-l2-") as directory:
        with World(SimConfig(ticks=60, level=2), state_dir=directory) as world:
            world.curriculum.ingest(world.store, level=2, epoch=0)
            report = asyncio.run(world.wake(60))
            spoken = [row for row in world.day if row["candidate"] is not None]
            require(report.admitted > 0,
                    f"the default loop runs and admits on its own store "
                    f"({report.admitted} tick(s) admitted)")
            require(len(spoken) >= 60 // 8,
                    f"the driven DMN speaks at its cadence floor on a quiet stretch "
                    f"({len(spoken)} emission(s) in 60 ticks)")
            measured(f"level-2 default world: {len(spoken)} emission(s) in 60 ticks, "
                     f"{report.admitted} admitted, arousal {world.arousal:.4f}, "
                     f"{len(world.seeded_dmn.subjects)} subject(s) held")
            print("\n".join(world.seeded_dmn.as_lines()))

            # THE DEFAULT'S SHAPE MOVED BY DESIGN (the SN switch, #1140): the loop's
            # own words are INNER SPEECH now -- telemetry, not speech -- and only a
            # REPLY reaches a human. The numbers below are the section's whole point,
            # so they are PRINTED and then asserted: a quiet healthy run settles
            # external at a = 0.000 with the collapse guard silent, nothing is spoken
            # aloud (nobody spoke first), and the narration really exists on the
            # telemetry sink (so "no voice" is a routing fact, not silence).
            switch = world.sn.summary()
            modes = {record.mode for record in report.records}
            require(modes == {"external"},
                    f"the healthy default stays in the EXTERNAL mode on every tick "
                    f"({sorted(modes)})")
            require(max(r.attention for r in report.records) == 0.0,
                    "attention is 0.000 on the healthy diet: the drive is the EXCESS "
                    "over the healthy own-tail share (sn.py D1), so rest is rest")
            require(switch["c_max"] == 0.0 and switch["trips"] == 0,
                    "the collapse guard is ARMED and never tripped on the healthy "
                    "default (the floor holds the threshold, it does not gate)")
            require(world.renderer.rendered == 0,
                    "nothing is spoken ALOUD on a quiet run: the loop's own words are "
                    "inner speech, and inner speech is telemetry (#1139)")
            require(world.renderer.inner_said > 0,
                    "the loop DID narrate itself (on the telemetry sink), so the "
                    "silent aloud stream is a ROUTING fact and not silence")
            measured(
                f"the SN switch on the healthy default: mode {'/'.join(sorted(modes))} "
                f"at the close, a {switch['a']:.4f} (max "
                f"{max(r.attention for r in report.records):.4f}), S {switch['S']:.4f}, "
                f"c {switch['c']:.4f} (floor {switch['floor']:.2f} vs Theta "
                f"{switch['theta']:.2f}), own-tail "
                f"{report.records[-1].own_tail:.3f}; aloud {world.renderer.rendered} "
                f"line(s), inner speech {world.renderer.inner_said} line(s), "
                f"{switch['internal_ticks']} internal tick(s) -- what the default prints "
                f"changed because the loop's own words are telemetry now (#1139)")


def main() -> int:
    section_default()
    section_image()
    out = wired_session()
    section_timer(out)
    section_alarm(out)
    section_arousal(out)
    section_wake()
    section_effector(out)
    section_provenance()

    print()
    if FAILURES:
        print(f"GATE world: FAIL ({len(FAILURES)} claim(s))")
        for failure in FAILURES:
            print(f"  - {failure}")
        return 1
    print("GATE world: PASS (every claim held; the alarm flood and the load provenance "
          "are reported, not gated)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
