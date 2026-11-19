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


def test_two_sessions_are_kept_apart_and_both_stay_readable(tmp_path):
    """C1: the tick number is session-local, so the KEY must carry the session.

    Before this, ``tick`` was the primary key, so a second session's tick 0
    REPLACED the first session's rows: a long multi-session run kept only its last
    session in the log (which is why the drain harness could only ever read cycle
    N). Two sessions of the same three tick numbers must both survive, be
    distinguishable, and still be readable after the file is closed and reopened.
    """

    path = tmp_path / "sessions.db"
    with TelemetryLog(path) as log:
        for session, g in ((7, 0.1), (8, 0.9)):
            for tick in range(3):
                log.record_tick(
                    tick=tick,
                    channel_counts={"dmn_out": tick + 1},
                    gate=_gate(g),
                    session=session,
                )

        rows = log.ticks()
        assert [row["session"] for row in rows] == [7, 7, 7, 8, 8, 8]
        assert [row["tick"] for row in rows] == [0, 1, 2, 0, 1, 2]
        assert log.sessions() == [7, 8]
        assert [row["g"] for row in log.ticks(session=7)] == [0.1, 0.1, 0.1]
        assert [row["g"] for row in log.ticks(session=8)] == [0.9, 0.9, 0.9]
        assert log.channel_counts(2, session=7) == {"dmn_out": 3}
        assert log.channel_counts(2, session=8) == {"dmn_out": 3}
        # the totals are the WHOLE log's, every session (a log, not a snapshot)
        assert log.channel_totals() == {"dmn_out": 12}

    with TelemetryLog(path) as log:
        assert log.sessions() == [7, 8]
        assert len(log.ticks()) == 6
