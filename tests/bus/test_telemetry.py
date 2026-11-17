"""Telemetry: a SQLite sink per tick, backed by a tmp dir in tests."""

from __future__ import annotations

import asyncio

import pytest

from aion.bus.envelope import GateDecisionPayload, Route
from aion.sim.world import StubWorld, WorldConfig
from aion.telemetry.log import TelemetryLog


def _gate(g: float = 0.6) -> GateDecisionPayload:
    return GateDecisionPayload(
        g=g, tau_ms=50.0, route=Route.CEN, flush=[1], sensory_mask=False
    )


def test_records_and_reads_back(tmp_path):
    path = tmp_path / "nested" / "telemetry.db"
    with TelemetryLog(path) as log:
        log.record_tick(tick=0, channel_counts={"dmn_out": 1, "jev_out": 1}, gate=_gate(0.8))
        log.record_tick(tick=1, channel_counts={"dmn_out": 1, "jev_out": 1, "vertical": 0}, gate=_gate(0.2))
        log.record_tick(tick=2, channel_counts={"dmn_out": 2}, gate=None)

        ticks = log.ticks()
        assert [row["tick"] for row in ticks] == [0, 1, 2]
        assert ticks[0]["g"] == 0.8
        assert ticks[1]["route"] == "CEN"
        assert ticks[0]["flush"] == "[1]"
        assert ticks[2]["route"] is None
        assert ticks[2]["g"] is None

        assert log.channel_totals() == {
            "dmn_out": 4,
            "jev_out": 2,
            "vertical": 0,
        }
        assert log.channel_counts(1) == {"dmn_out": 1, "jev_out": 1, "vertical": 0}
        assert log.route_histogram() == {None: 1, "CEN": 2}

    assert path.exists()
    # A closed log refuses to be used.
    with pytest.raises(RuntimeError):
        log.ticks()


def test_reopening_the_same_file_keeps_rows(tmp_path):
    path = tmp_path / "telemetry.db"
    with TelemetryLog(path) as log:
        log.record_tick(tick=0, channel_counts={"dmn_out": 1}, gate=_gate())
    with TelemetryLog(path) as log:
        log.record_tick(tick=1, channel_counts={"dmn_out": 1}, gate=_gate())
        assert len(log.ticks()) == 2


def test_the_stub_world_records_what_the_bus_carried(tmp_path):
    path = tmp_path / "world.db"
    with TelemetryLog(path) as log:
        world = StubWorld(WorldConfig(ticks=40), telemetry=log)
        result = asyncio.run(world.run())
        totals = log.channel_totals()
        rows = log.ticks()

    assert len(rows) == 40
    assert rows[0]["tick"] == 0 and rows[-1]["tick"] == 39
    assert totals == result.counts
    assert sum(totals.values()) == result.envelopes
    assert result.refusals == 0
    assert set(log_route_values(rows)) <= {"DMN", "CEN"}


def log_route_values(rows):
    return {row["route"] for row in rows}
