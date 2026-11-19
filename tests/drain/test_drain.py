"""The drain harness at unit grain: the checks, their teeth, and determinism.

The printed-and-asserted gate is ``tests/drain/gate.py``; this file is the same
checks at the smallest scale that can fail, plus the properties only a unit test
can state cleanly (the digest is a function of the numbers; the probe's
arithmetic; the env-driven shape).
"""

from __future__ import annotations

import dataclasses
import importlib.util
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from aion.training.drain import (
    AccessProbe,
    CycleSummary,
    DrainConfig,
    DrainSeries,
    short_config,
    run,
)

GATE_PATH = Path(__file__).with_name("gate.py")


def _gate():
    """Import the gate driver as a module (it is a script, not a package member)."""

    spec = importlib.util.spec_from_file_location("drain_gate", GATE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def synthetic(cycles: int = 6, **overrides: object) -> DrainSeries:
    """A series that passes every working-set check, built without running."""

    rows = []
    for index in range(cycles):
        fields: dict[str, object] = dict(
            cycle=index,
            ticks=100,
            epoch_before=index * 30,
            epoch_after=index * 30 + 25,
            epoch_delta=25,
            admitted=100,
            reductions=100,
            tables_tracked=16,
            tables_kept=16,
            tables_kept_alive=16,
            promoted_keep=7,
            store_slots=36,
            store_bytes=55296,
            decayed=36,
            envelopes_per_tick=5.5,
            log_bytes=98304,
            f_tail_mean=2.0,
            f_rho=-0.3,
            top_slots=("slot-a:9", "slot-b:4", "slot-c:1"),
            residue_max=0,
            residue_after_sleep=0,
        )
        fields.update(overrides)
        rows.append(CycleSummary(**fields))  # type: ignore[arg-type]
    return DrainSeries(config=DrainConfig(), cycles=tuple(rows), run_dir="/tmp/synthetic")


# --------------------------------------------------------------------------- #
# the checks and their teeth
# --------------------------------------------------------------------------- #


def test_a_clean_synthetic_series_passes_every_check():
    gate = _gate()
    series = synthetic()
    for check in (gate.check_store, gate.check_tables, gate.check_queue,
                  gate.check_free_energy, gate.check_residue_epoch):
        ok, detail = check(series)
        assert ok, f"{check.__name__} rejected a clean series: {detail}"


def test_every_gated_check_trips_on_a_series_broken_on_purpose():
    gate = _gate()
    series = synthetic()
    for name, tripped, _detail in gate.teeth(series):
        assert tripped, f"the check for '{name}' did not notice a broken series"


def test_the_store_check_needs_the_second_half_to_be_frozen():
    gate = _gate()
    series = synthetic()
    grown = list(series.cycles)
    grown[-1] = dataclasses.replace(grown[-1], store_slots=series.mid.store_slots + 1)
    broken = DrainSeries(config=series.config, cycles=tuple(grown))
    ok, detail = gate.check_store(broken)
    assert not ok and "store slots" in detail


def test_the_free_energy_check_rejects_a_ratchet_but_allows_a_plateau():
    gate = _gate()
    plateau = synthetic(f_tail_mean=2.0, f_rho=-0.3)
    assert gate.check_free_energy(plateau)[0]

    worse = list(plateau.cycles)
    worse[-1] = dataclasses.replace(worse[-1], f_tail_mean=2.4)
    assert not gate.check_free_energy(
        DrainSeries(config=plateau.config, cycles=tuple(worse))
    )[0]

    rising = synthetic(f_rho=0.6)
    assert not gate.check_free_energy(rising)[0]

    # a second half that creeps upward without ever being a new high
    creep = list(plateau.cycles)
    creep[-1] = dataclasses.replace(creep[-1], f_tail_mean=2.0 + 0.2)
    assert not gate.check_free_energy(
        DrainSeries(config=plateau.config, cycles=tuple(creep))
    )[0]

    # a second half that is uniformly dearer, where no single cycle is a new high:
    # only the halves clause can see this one (that is why it exists)
    heavy = list(plateau.cycles)
    for index in range(len(heavy) // 2, len(heavy)):
        heavy[index] = dataclasses.replace(heavy[index],
                                           f_tail_mean=2.0 + gate.F_NEW_HIGH_TOLERANCE + 0.05)
    heavy_series = DrainSeries(config=plateau.config, cycles=tuple(heavy))
    assert heavy_series.last.f_tail_mean <= max(
        heavy_series.field("f_tail_mean")[:-1]) + gate.F_NEW_HIGH_TOLERANCE
    assert not gate.check_free_energy(heavy_series)[0]

    # the level shift itself, past its cap (the first cycle far lower)
    shifted = list(plateau.cycles)
    shifted[0] = dataclasses.replace(shifted[0], f_tail_mean=1.0)
    assert not gate.check_free_energy(
        DrainSeries(config=plateau.config, cycles=tuple(shifted))
    )[0]


def test_the_epoch_check_is_structural_not_a_trend():
    gate = _gate()
    # The same total grow, reached over more cycles: still bounded by the work.
    slow = synthetic(cycles=6)
    fast = synthetic(cycles=6, epoch_delta=4 * 100 + 1)
    assert gate.check_residue_epoch(slow)[0]
    assert gate.check_residue_epoch(fast)[0]
    over = synthetic(cycles=6, epoch_delta=4 * 100 + 2)
    assert not gate.check_residue_epoch(over)[0]


# --------------------------------------------------------------------------- #
# the probe and the record
# --------------------------------------------------------------------------- #


def test_the_access_probe_measures_the_top_decile_share():
    probe = AccessProbe()
    world = SimpleNamespace(
        wm=SimpleNamespace(
            retrieve=lambda text, k: [("slot-a", 1.0), ("slot-b", 0.5)]
            if text.startswith("alpha") else [("slot-a", 1.0)]
        )
    )
    probe.bind(world)
    for _ in range(3):
        world.wm.retrieve("alpha", 2)
    world.wm.retrieve("beta", 1)
    assert probe.calls == 4
    assert dict(probe.counts) == {"slot-a": 4, "slot-b": 3}
    assert probe.accesses == 7
    _size, share = probe.top_decile()
    assert _size == 1 and share == pytest.approx(round(4 / 7, 6))


def test_the_digest_is_a_function_of_the_numbers_only():
    series = synthetic()
    same = synthetic()
    assert series.digest == same.digest

    moved = list(series.cycles)
    moved[2] = dataclasses.replace(moved[2], store_slots=37)
    assert DrainSeries(config=series.config, cycles=tuple(moved)).digest != series.digest

    row = series.cycles[0].as_dict()
    assert "elapsed" not in row and "run_dir" not in row
    assert series.digest not in series.cycles[0].as_dict().values()


def test_a_short_series_is_deterministic_across_two_runs():
    first = run(short_config(cycles=1, ticks=12),
                out_dir=tempfile.mkdtemp(prefix="aion-drain-t-"))
    second = run(short_config(cycles=1, ticks=12),
                 out_dir=tempfile.mkdtemp(prefix="aion-drain-t-"))
    assert first.digest == second.digest
    assert [c.digest for c in first.cycles] == [c.digest for c in second.cycles]


def test_a_short_series_passes_the_working_set_checks():
    gate = _gate()
    series = run(short_config(cycles=2, ticks=40),
                 out_dir=tempfile.mkdtemp(prefix="aion-drain-t-"))
    for check in (gate.check_store, gate.check_tables, gate.check_queue,
                  gate.check_residue_epoch):
        ok, detail = check(series)
        assert ok, f"{check.__name__} rejected a real short series: {detail}"
    assert all(cycle.residue_max == 0 for cycle in series.cycles)


def test_the_long_mode_is_an_env_shape_and_not_a_second_code_path(monkeypatch):
    monkeypatch.setenv("AION_DRAIN_CYCLES", "3")
    monkeypatch.setenv("AION_DRAIN_TICKS", "7")
    config = DrainConfig.from_env()
    assert (config.cycles, config.ticks) == (3, 7)

    monkeypatch.delenv("AION_DRAIN_CYCLES")
    monkeypatch.delenv("AION_DRAIN_TICKS")
    monkeypatch.setenv("AION_DRAIN_LONG", "1")
    long_config = DrainConfig.from_env()
    assert long_config.cycles > DrainConfig().cycles
    assert long_config.label == "long"


# --------------------------------------------------------------------------- #
# The two defects this gate found, at the grain that keeps them dead
# --------------------------------------------------------------------------- #


def _world(ticks: int, prefix: str):
    from aion.sim.world import SimConfig, World

    return World(SimConfig(ticks=ticks, level=2), state_dir=tempfile.mkdtemp(prefix=prefix))


def test_the_head_history_spans_exactly_one_session():
    """F1: the refit's states and its loads are reset at the SAME boundary.

    ``online_head_fit`` pairs ``_h_history`` with ``_load_history()``, and that is
    the CURRENT session's loads. A state history that outlives the session pairs
    session-N states with session-N+1 loads, and the ridge solve then fits
    misaligned pairs (the mispairing the drain gate measured). The invariant is
    structural and cheap: after a wake of N ticks BOTH histories hold N ticks, not
    N times the session count.
    """

    import asyncio

    with _world(24, "aion-head-pair-") as world:
        first = asyncio.run(world.wake(24))
        assert first.ticks == 24
        assert len(world._h_history) == 24, "the states were not the session's own"
        assert len(world.day) == 24
        fit = world.online_head_fit()
        assert fit["samples"] <= 24 - 1, f"the fit used {fit['samples']} pair(s)"

        asyncio.run(world.wake(24))
        assert len(world._h_history) == 24, (
            "the state history outlived the session: the next session's fit would "
            "pair old states with new loads"
        )
        assert len(world.day) == 24
        second = world.online_head_fit()
        assert second["samples"] <= 24 - 1
        assert second["fits"] > fit["fits"]


def test_the_access_clock_stamps_retrievals_and_the_decay_reads_it():
    """F2: ``Slot.last_access`` advances, so decay hits the UNACCESSED slots only.

    Before this, ``WorkingMemory.tick`` stayed 0 for the life of the process, so
    ``touch``'s "only advance when larger" guard never fired and ``decay_unaccessed``
    decayed every slot on every cycle. The clock is monotone across sessions on
    purpose: a session-local one would make the stamps future values next session.
    """

    import asyncio

    with _world(24, "aion-access-") as world:
        world.curriculum.ingest(world.store, level=2, epoch=0)
        asyncio.run(world.wake(24))
        assert world.wm.tick == world.access_clock == 24
        assert world.store.access_clock == world.access_clock, \
            "the store did not see the access clock: a slot written now is born stale"
        assert any(slot.last_access > 0 for slot in world.store), \
            "no retrieval stamped a slot: the decay is blind again"

        clock_after_first = world.access_clock
        asyncio.run(world.wake(24))
        assert world.access_clock == 2 * 24, "the access clock restarted with the session"
        assert world.access_clock > clock_after_first

        # The grace window is read AFTER the sleep: the replay step runs real
        # reductions, and its retrievals stamp slots too; decay never writes a stamp,
        # so the stamps read here are exactly the ones the decay measured.
        sleep = world.sleep()
        spared = [slot.id for slot in world.store
                  if world.access_clock - slot.last_access <= 4]
        assert spared, "nothing was accessed inside the grace window"
        assert sleep.decayed == len(world.store) - len(spared), (
            f"decayed {sleep.decayed} of {len(world.store)} with {len(spared)} slot(s) "
            f"inside the grace window: the decay is not reading the stamps"
        )
        assert sleep.decayed < len(world.store), "every slot still decayed at once"
        survivors = [slot for slot in world.store if slot.id in set(spared)]
        assert all(slot.priority == pytest.approx(1.0) for slot in survivors), \
            "a slot accessed inside the grace window was shrunk anyway"


def test_a_multi_session_run_keeps_every_session_in_the_telemetry_log():
    """C1, end to end: the run's log answers for ALL its cycles, not just the last.

    This is the regression the drain harness found: the tick number is
    session-local and was the primary key, so cycle 2's rows replaced cycle 1's and
    the database was only ever as big as one session. Reopened after the run, the
    log must hold one full tick series per cycle, keyed by the epoch each session
    began at.
    """

    from aion.telemetry.log import TelemetryLog

    series = run(short_config(), out_dir=tempfile.mkdtemp(prefix="aion-drain-log-"))
    path = Path(series.run_dir) / "telemetry.db"
    with TelemetryLog(path) as log:
        sessions = log.sessions()
        assert len(sessions) == series.config.cycles, (
            f"the log kept {len(sessions)} of {series.config.cycles} session(s): "
            "the session key is not keeping them apart"
        )
        assert sessions == sorted(sessions)
        for session in sessions:
            rows = log.ticks(session=session)
            assert [row["tick"] for row in rows] == list(range(series.config.ticks))
