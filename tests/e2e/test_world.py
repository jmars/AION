"""The wired world: bus-level rules, determinism, residue, and the session numbers."""

from __future__ import annotations

import asyncio
import tempfile

import pytest

from aion.bus.bus import BusRefusal
from aion.bus.envelope import GuardTag, Kind, Node
from aion.guard.tags import build_envelope
from aion.sim.world import (
    H_NORM_LIMIT,
    RECURSION_BOUND,
    CoreGuard,
    SimConfig,
    World,
    monitor_divergences,
    recursion_bounded,
)
from aion.sleep.cycle import SensoryMask


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    directory = tmp_path_factory.mktemp("world")
    instance = World(SimConfig(ticks=40, level=2), state_dir=directory)
    try:
        yield instance
    finally:
        instance.close()


# --------------------------------------------------------------------------- #
# the two bus-level rules
# --------------------------------------------------------------------------- #


def test_the_macro_loop_invariant_may_not_re_enter_the_core_loop():
    guard = CoreGuard()
    for dst in (Node.CEN, Node.PROLOG, Node.KLAMBDA_INSERT):
        decision = guard.decide(GuardTag.INVARIANT, dst)
        assert not decision.allowed
        assert "macro-loop lock" in decision.reason
    assert guard.decide(GuardTag.INVARIANT, Node.DMN).allowed


def test_the_invariant_denial_is_a_publish_time_refusal(world):
    envelope = build_envelope(
        kind=Kind.PROLOG_QUERY, payload={"goal": "(holds tick-1 ?what)", "clauses": []},
        src=Node.CEN, dst=Node.PROLOG, id="x", ts=0.0, epoch=0, producer="test",
        declared=GuardTag.INVARIANT,
    )
    with pytest.raises(BusRefusal) as caught:
        asyncio.run(world.bus.publish("cen_out", envelope))
    assert "macro-loop lock" in str(caught.value)


def test_the_sleep_mask_is_enforced_by_the_bus(world):
    envelope = build_envelope(
        kind=Kind.SENSORY, payload={"stimulus": [0.0] * 8, "payload": "x"},
        src=Node.SENSORY, dst=Node.ODE, id="s", ts=0.0, epoch=0, producer="test",
        declared=GuardTag.EXTERNAL,
    )
    with SensoryMask(world.guard) as mask:
        assert mask.active
        with pytest.raises(BusRefusal) as caught:
            asyncio.run(world.bus.publish("sensory", envelope))
        assert "sensory mask" in str(caught.value)
    # and the mask really is off again: the same publish is admitted now
    asyncio.run(world.bus.publish("sensory", envelope))


def test_there_is_no_channel_into_the_function_table():
    from aion.bus.channels import CHANNELS

    for channel in CHANNELS.values():
        for _src, dst, _kind in channel.admits:
            assert dst is not Node.KLAMBDA_INSERT


# --------------------------------------------------------------------------- #
# a session
# --------------------------------------------------------------------------- #


def test_a_session_is_deterministic(tmp_path_factory):
    reports = []
    for index in range(2):
        directory = tmp_path_factory.mktemp(f"det-{index}")
        with World(SimConfig(ticks=30, level=2), state_dir=directory) as instance:
            reports.append(asyncio.run(instance.wake(30)))
    assert reports[0].trace_hex == reports[1].trace_hex
    assert reports[0].table_hits == reports[1].table_hits
    assert reports[0].depth_histogram == reports[1].depth_histogram


def test_a_session_leaves_no_residue_and_bounded_recursion(world):
    report = asyncio.run(world.wake(40))
    assert report.residue_max == 0
    assert report.max_depth <= RECURSION_BOUND
    bounded, why = recursion_bounded(report.depth_histogram)
    assert bounded, why
    assert not report.stale_serves
    assert not report.divergences, report.divergences


def test_the_tick_records_carry_the_telemetry_the_metrics_read(world):
    """Every record the metrics read is populated -- INCLUDING what was not said.

    An emission is a DECISION now (design §2), so a record can carry an EMPTY
    emission: the tick still has its gate, its cadence, its load and its cost, and
    the silence is reported as silence (``emission == ""`` exactly when
    ``emission_chars == 0``) rather than as a missing row. What the metrics read is
    present on every tick either way.
    """

    from aion.training.curriculum import Curriculum

    curriculum = Curriculum()
    with tempfile.TemporaryDirectory(prefix="aion-e2e-records-") as directory:
        with World(SimConfig(ticks=20, level=2), state_dir=directory,
                   curriculum=curriculum) as fed:
            fed.curriculum.ingest(fed.store, level=2, epoch=0)
            report = asyncio.run(fed.wake(20))
    spoken = 0
    for record in report.records:
        assert 0.0 <= record.g <= 1.0
        assert record.tau_ms > 0.0
        assert len(record.load) == 4
        assert isinstance(record.emission, str)
        assert bool(record.emission) == (record.emission_chars > 0), (
            f"tick {record.tick}: emission {record.emission!r} and "
            f"{record.emission_chars} char(s) disagree")
        spoken += 1 if record.emission else 0
    assert spoken > 0, "a driven session said nothing at all in twenty ticks"



# --------------------------------------------------------------------------- #
# the monitors have teeth
# --------------------------------------------------------------------------- #


def _synthetic(**overrides):
    from aion.sim.world import TickRecord

    base = dict(
        tick=0, load=(0.5,) * 4, g=0.5, tau_ms=500.0, route="CEN", mask=False,
        admitted=True, ok=True, goal="(holds tick-1 ?what)", rule="denied", residue=0,
        conf=0.8, novelty=0.5, relevance=0.5, safety=0.5, envelopes=6,
        emission_chars=20, depth=1, h_norm=1.0, table_hit=False, stale=False,
        inferences=1, invariant="(invariant denied x)", emission="e",
    )
    records = []
    for tick in range(40):
        row = dict(base)
        row.update(overrides)
        row["tick"] = tick
        if overrides.get("emission") == "unique":
            row["emission"] = f"e{tick}"
        records.append(TickRecord(**row))
    return records


def test_each_divergence_monitor_fires():
    assert monitor_divergences(_synthetic(emission="same"))
    assert monitor_divergences(_synthetic(tau_ms=10.0))
    assert monitor_divergences(_synthetic(admitted=False))
    assert monitor_divergences(_synthetic(h_norm=H_NORM_LIMIT * 2))
    assert not monitor_divergences(_synthetic(emission="unique"))


def test_the_depth_check_refuses_a_chain_past_the_cap():
    ok, why = recursion_bounded({1: 4, RECURSION_BOUND + 1: 1})
    assert not ok and "over the cap" in why
