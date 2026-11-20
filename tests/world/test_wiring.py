"""The world-wiring unit at unit grain: the four pieces, one claim per test.

Every session here is SHORT (12-30 ticks) because the driver
(``tests/world/gate.py``) is what runs the long one; these are the claims, at the
smallest size that still measures them.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import tempfile
from pathlib import Path

import pytest

from aion.bus.envelope import Kind, Node
from aion.dmn.generator import DmnConfig, DmnError, FixtureDmn, VllmDmn
from aion.effect.executor import JOURNAL_CAPACITY, Executor, ExecutorConfig
from aion.guard.tags import build_envelope
from aion.interface.sensory import (
    ImageRef,
    SensoryEncoder,
    SensoryError,
    load_corpus,
)
from aion.interface.thalamus import Event, EventClass, Thalamus
from aion.sim.world import SimConfig, World
from aion.telemetry.log import TelemetryLog

CORPUS = Path(__file__).resolve().parents[2] / "fixtures" / "vision"


@pytest.fixture(scope="module")
def refs() -> tuple[ImageRef, ...]:
    return load_corpus(CORPUS)


def cmd(sexpr: str, *, id: str = "env-cmd") -> object:
    return build_envelope(
        kind=Kind.CMD, payload={"sexpr": sexpr}, src=Node.CEN, dst=Node.EFFECTOR,
        id=id, ts=0.0, epoch=0, producer="test",
    )


# --------------------------------------------------------------------------- #
# 1. the image reference and the corpus
# --------------------------------------------------------------------------- #


def test_the_corpus_is_byte_equal_to_its_generator(refs: tuple[ImageRef, ...]) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("vision_fixture", CORPUS / "generate.py")
    vision_generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vision_generator)

    files = vision_generator.generate()
    assert {name: (CORPUS / name).read_bytes() for name in files} == files
    manifest = json.loads((CORPUS / "manifest.json").read_text(encoding="utf-8"))
    assert manifest == vision_generator.manifest(files)
    assert len(refs) == manifest["count"]


def test_a_reference_rides_alongside_the_vector(refs: tuple[ImageRef, ...]) -> None:
    encoder = SensoryEncoder()
    bare = encoder.encode({"tick": 1, "text": "a line"})
    dressed = encoder.encode({"tick": 1, "text": "a line"}, image=refs[0])
    assert dressed.vector == bare.vector, "the 8-dim vector is law: an image never moves it"
    assert len(dressed.vector) == 8
    assert dressed.as_payload()["payload"]["image"] == refs[0].as_dict()
    assert "image" not in bare.as_payload()["payload"]


def test_a_reference_is_corpus_relative_and_digest_verified(
    refs: tuple[ImageRef, ...], tmp_path: Path
) -> None:
    with pytest.raises(SensoryError, match="corpus-relative"):
        ImageRef(id="x", path=str(CORPUS / "gradient.png"))
    # A corpus file edited under the manifest is refused, not rendered.
    copy = tmp_path / "corpus"
    copy.mkdir()
    (copy / refs[0].path).write_bytes(b"not the bytes the manifest names")
    with pytest.raises(SensoryError, match="moved under the manifest"):
        refs[0].b64(copy)


def test_an_image_rides_a_burst_once(refs: tuple[ImageRef, ...]) -> None:
    from aion.interface.sensory import combine

    encoder = SensoryEncoder()
    plain = encoder.encode("first")
    dressed = encoder.encode("second", image=refs[1])
    burst = combine([plain, dressed])
    assert burst.image is refs[1], "the burst carries the member that has a reference"
    assert burst.as_payload()["payload"]["image"]["id"] == refs[1].id


# --------------------------------------------------------------------------- #
# 2. the generators
# --------------------------------------------------------------------------- #


def test_both_generators_declare_the_image_capability() -> None:
    assert FixtureDmn.accepts_image is True
    assert VllmDmn.accepts_image is True


def test_the_fixture_records_an_image_and_does_not_render_it(
    refs: tuple[ImageRef, ...]
) -> None:
    with_image = FixtureDmn(DmnConfig(seed=3)).emit(0, image=refs[0])
    without = FixtureDmn(DmnConfig(seed=3)).emit(0)
    assert with_image.payload.text == without.payload.text, (
        "the CPU tier stays deterministic: the reference is recorded, not rendered")
    dmn = FixtureDmn(DmnConfig(seed=3))
    dmn.emit(0, image=refs[0])
    dmn.emit(1)
    dmn.emit(2, image=refs[1])
    assert dmn.images == [refs[0].id, refs[1].id]


def test_the_live_body_renders_the_image(refs: tuple[ImageRef, ...]) -> None:
    dmn = VllmDmn(DmnConfig(seed=0, image_root=str(CORPUS)))
    body = dmn.request_body("prompt", (), refs[0].b64(CORPUS), ())
    parts = body["messages"][1]["content"]
    assert isinstance(parts, list)
    assert parts[0]["type"] == "text"
    assert parts[1]["type"] == "image_url"
    assert parts[1]["image_url"]["url"].startswith("data:image/png;base64,")


def test_a_live_emit_without_a_corpus_root_refuses(refs: tuple[ImageRef, ...]) -> None:
    dmn = VllmDmn(DmnConfig(seed=0, endpoint="http://127.0.0.1:9"))
    with pytest.raises(DmnError, match="image_root"):
        dmn.emit(0, image=refs[0])


# --------------------------------------------------------------------------- #
# 3. the world's image latch
# --------------------------------------------------------------------------- #


def _image_session(ticks: int, *, period: int, thalamus: Thalamus | None = None,
                   directory: str | None = None, events: int = 0) -> dict:
    directory = directory or tempfile.mkdtemp(prefix="aion-wiring-")
    world = World(
        SimConfig(ticks=ticks, level=2, image_period=period), state_dir=directory,
        seeded_dmn=FixtureDmn(DmnConfig(seed=0)), thalamus=thalamus,
        image_corpus=CORPUS,
    )
    payloads: list[dict] = []

    def capture(envelope) -> None:
        if envelope.kind is Kind.SENSORY:
            payloads.append(dict(envelope.payload.payload))

    world.bus.subscribe("sensory", capture)
    if thalamus is not None:
        for index in range(events):
            thalamus.submit(Event(id=f"e{index:02d}", cls=EventClass.EXTERNAL,
                                  text=f"human says: note {index}", tick=0))
    try:
        report = asyncio.run(world.wake(ticks))
        return {"world": world, "report": report, "day": list(world.day),
                "handed": list(world.seeded_dmn.images), "payloads": payloads}
    finally:
        world.close()


def test_only_an_admitted_image_reaches_the_dmn() -> None:
    out = _image_session(30, period=2)
    day = out["day"]
    carried = [row for row in day if row["image"] is not None]
    refused = [row for row in carried if not row["image_admitted"]]
    assert carried and refused, "the session must exercise both paths"
    assert out["handed"] == [row["dmn_image"] for row in day[:-1] if row["dmn_image"]]
    for index, row in enumerate(day[:-1]):
        if row["image"] is not None and not row["image_admitted"]:
            assert day[index + 1]["dmn_image"] == row["dmn_image"], (
                "a refused image leaves the latch where it was")
            assert row["image"]["id"] != day[index + 1]["dmn_image"]
    assert out["report"].images_admitted == sum(1 for row in carried if row["image_admitted"])
    assert out["report"].images_refused == len(refused)


def test_the_published_payload_carries_the_reference() -> None:
    out = _image_session(12, period=2)
    ids = {entry["image"]["id"] for entry in out["payloads"]
           if isinstance(entry.get("image"), dict)}
    carried = {row["image"]["id"] for row in out["day"] if row["image"] is not None}
    assert carried and carried <= ids


def test_the_default_world_carries_no_image() -> None:
    with tempfile.TemporaryDirectory(prefix="aion-wiring-") as directory:
        world = World(SimConfig(ticks=6), state_dir=directory)
        payloads: list[dict] = []
        world.bus.subscribe("sensory", lambda envelope: payloads.append(
            dict(envelope.payload.payload)) if envelope.kind is Kind.SENSORY else None)
        try:
            report = asyncio.run(world.wake(6))
        finally:
            world.close()
    assert report.images_admitted == report.images_refused == 0
    assert all("image" not in payload for payload in payloads)


def test_a_relay_carries_the_reference_on_its_burst() -> None:
    thalamus = Thalamus()
    out = _image_session(12, period=2, thalamus=thalamus, events=12)
    assert thalamus.crossed > 0, "the relay crossed, so the burst is the tick's stimulus"
    carried = [row for row in out["day"] if row["image"] is not None]
    assert carried, "with a relay crossing, the reference rides the burst"
    # The relay's own door carried it: the published payload names the reference.
    ids = {entry["image"]["id"] for entry in out["payloads"]
           if isinstance(entry.get("image"), dict)}
    assert {row["image"]["id"] for row in carried} <= ids


# --------------------------------------------------------------------------- #
# 4. the relay's intakes and the early wake
# --------------------------------------------------------------------------- #


def _wired(ticks: int, *, deferral: int = 0, telemetry: bool = False,
           directory: str | None = None) -> dict:
    directory = directory or tempfile.mkdtemp(prefix="aion-wiring-")
    thalamus = Thalamus()
    executor = Executor(ExecutorConfig(root=Path(directory)))
    config = SimConfig(ticks=ticks, level=2, cmd_deferral=deferral)
    log = TelemetryLog(Path(directory) / "telemetry.db") if telemetry else None
    if log is not None:
        log.__enter__()
    world = World(config, state_dir=Path(directory) / "state", telemetry=log,
                  thalamus=thalamus, executor=executor)
    try:
        for index in range(ticks):
            thalamus.submit(Event(id=f"e{index:02d}", cls=EventClass.EXTERNAL,
                                  text=f"human says: note {index}", tick=0))
        report = asyncio.run(world.wake(ticks))
        return {"world": world, "report": report, "thalamus": thalamus,
                "executor": executor, "log": log}
    finally:
        world.close()
        if log is not None:
            log.__exit__(None, None, None)


def test_a_deferred_cmd_becomes_a_timer_at_exactly_t_plus_n() -> None:
    out = _wired(16, deferral=2)
    thalamus: Thalamus = out["thalamus"]
    timers = [entry for entry in thalamus.admissions if entry.cls is EventClass.TIMER]
    assert timers, "the deferred Cmds became TIMER events that fired"
    scheduled = {event.id: event.scheduled_tick for event in thalamus.events
                 if event.scheduled_tick is not None}
    for entry in timers:
        assert entry.arrival - scheduled[entry.event_id] == 2, (
            "a timer fires at exactly its scheduled tick + the Cmd's delay")


def test_the_telemetry_row_raises_an_alarm() -> None:
    out = _wired(12, telemetry=True)
    alarms = [event for event in out["thalamus"].events if event.cls is EventClass.ALARM]
    assert alarms, "the tick's own telemetry row raised an alarm"
    assert all(event.payload["value"] > event.payload["bound"] for event in alarms)
    assert all("threshold" in event.payload for event in alarms)


def test_the_executor_is_subscribed_to_the_command_edge(tmp_path: Path) -> None:
    """RE-DERIVED under the human's ruling: subscribed on the gate's own traffic.

    The loop publishes no Cmd on a tick (an agent that does nothing is the honest
    outcome), so the publish that proves the SUBSCRIPTION is this test's -- and the
    test asserts the loop's silence in the same breath, so the two claims cannot
    drift apart. An unsubscribed world ignoring the same publish is the other half.
    """

    def flood(world: World, count: int, *, tag: str) -> None:
        async def run() -> None:
            for index in range(count):
                await world.bus.publish(
                    "cen_out", cmd(f"(emit slot-{index})", id=f"{tag}-{index}"))

        asyncio.run(run())

    def session(root: Path, *, subscribed: bool) -> Executor:
        root.mkdir()
        executor = Executor(ExecutorConfig(root=root))
        with World(SimConfig(ticks=4, level=2), state_dir=root / "state",
                   executor=executor if subscribed else None) as world:
            asyncio.run(world.wake(4))
            assert executor.refused == 0, "the live loop publishes no Cmd to refuse"
            flood(world, 8, tag="env")
        return executor

    subscribed = session(tmp_path / "subscribed", subscribed=True)
    assert subscribed.refused == 8, (
        "the synthetic CMD publish reached the SUBSCRIBED executor, shape by shape")
    assert all("emit" in reason for reason in subscribed.reasons())
    assert subscribed.executed == 0 and len(subscribed.workspace) == 0

    idle = session(tmp_path / "idle", subscribed=False)
    assert (idle.refused, len(idle.journal), idle.executed) == (0, 0, 0), (
        "an UNSUBSCRIBED executor ignores the very same publish")


def test_sleep_consults_the_vital_decision() -> None:
    def run(vital: bool) -> tuple[bool, bool, int, tuple[int, int]]:
        with tempfile.TemporaryDirectory(prefix="aion-wiring-") as directory:
            thalamus = Thalamus(vital=vital)
            world = World(SimConfig(ticks=4, level=2), state_dir=directory, thalamus=thalamus)
            try:
                asyncio.run(world.wake(4))
                thalamus.submit(Event(id="ev-vital", cls=EventClass.EXTERNAL,
                                      text="human says: stop now", tick=4, vital=True))
                pending = thalamus.vital_pending() is not None
                report = world.sleep()
                return world.woke_early, pending, report.residue_after, (
                    report.epoch_before, report.epoch_after)
            finally:
                world.close()

    off = run(vital=False)
    on = run(vital=True)
    assert off[1] and not off[0], "OFF: the vital event queues and nothing wakes"
    assert on[1] and on[0], "ON: the vital event ends the quiet early"
    for outcome in (off, on):
        assert outcome[2] == 0 and outcome[3][1] > outcome[3][0], (
            "the maintenance pass ran either way")


# --------------------------------------------------------------------------- #
# 5. the bounded journal, and the load vector's provenance
# --------------------------------------------------------------------------- #


def test_the_journal_is_bounded_and_the_counter_is_monotone(tmp_path: Path) -> None:
    executor = Executor(ExecutorConfig(root=tmp_path))
    total = JOURNAL_CAPACITY * 4
    for index in range(total):
        executor.execute(cmd(f"(emit slot-{index})", id=f"env-{index}"))
    assert executor.refused == total, "the counter counts every refusal"
    assert len(executor.journal) == JOURNAL_CAPACITY, "the ring is fixed-capacity"
    assert executor.journal[-1].envelope_id == f"env-{total - 1}", (
        "the ring keeps the NEWEST refusals")
    assert executor.journal[0].envelope_id == f"env-{total - JOURNAL_CAPACITY}"


def test_a_whitelisted_command_still_executes_after_many_refusals(tmp_path: Path) -> None:
    (tmp_path / "note.txt").write_text("hello", encoding="utf-8")
    executor = Executor(ExecutorConfig(root=tmp_path))
    for index in range(JOURNAL_CAPACITY * 2):
        executor.execute(cmd(f"(emit slot-{index})", id=f"env-{index}"))
    result = executor.execute(cmd('(read-file "note.txt")', id="env-good"))
    assert result is not None and executor.executed == 1
    assert executor.refused == JOURNAL_CAPACITY * 2


def test_the_load_vector_is_pure_and_reads_no_clock() -> None:
    with tempfile.TemporaryDirectory(prefix="aion-wiring-") as directory:
        with World(SimConfig(ticks=2, level=2), state_dir=directory) as world:
            first = world._load_vector(goal=None, inferences=0, goal_size=0, pending=1)
            second = world._load_vector(goal=None, inferences=0, goal_size=0, pending=1)
            source = inspect.getsource(type(world)._load_vector)
    assert first == second == [0.25, 1.0, 0.0, 0.0]
    assert "time." not in source and "monotonic" not in source


def test_the_default_config_keeps_the_old_behaviour() -> None:
    config = SimConfig()
    assert config.image_period == 0 and config.cmd_deferral == 0


def test_the_default_world_is_deterministic_and_unwired() -> None:
    def trace(directory: str) -> str:
        with World(SimConfig(ticks=8, level=2), state_dir=directory) as world:
            report = asyncio.run(world.wake(8))
            assert world.executor is None and world.image_corpus == ()
            return report.trace_hex

    first = trace(tempfile.mkdtemp(prefix="aion-wiring-"))
    second = trace(tempfile.mkdtemp(prefix="aion-wiring-"))
    assert first == second
