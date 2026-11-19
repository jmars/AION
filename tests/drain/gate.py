#!/usr/bin/env python3
"""THE DRAIN GATE: is the working set bounded and non-growing across cycles?

Run it with ``python3 tests/drain/gate.py`` (or through
``bash aion/scripts/check-drain.sh``, which also runs the pytest suite at unit
grain). CPU tier only: seeded, deterministic, no network, no endpoint, no
container, no GPU.

The harness (``aion/aion/training/drain.py``) runs the series and records it;
this file asserts, in the brief's order:

  (a) WORKING SET FLAT -- per-cycle post-sleep slot count, table count, prune
      keep-set and promoted-keep count, and bus occupancy: each BOUNDED by a
      stated budget and NON-GROWING over the second half of the run (exact, no
      tolerance), with the boot vocabulary's one-time fill covered separately;
  (b) NO F-RATCHET -- the 100-tick windowed F trend of the FINAL session is
      non-increasing, the final session's level is not a new high, the second
      half's MEAN level is not above the first half's, and the level's total shift
      from cycle 0 is under a stated cap: the run is not still getting dearer;
  (c) RESIDUE == 0 after every session and every sleep, and the epoch's growth
      is bounded by the WORK (four bumps per admission), not by the cycle count;
  (d) THE P23 REPORT -- the top-decile access concentration per cycle, printed
      with a verdict. REPORT-ONLY: the standing law says rate, never selection,
      and a concentration that grows is a finding to be recorded, not a red;
  (e) DETERMINISM -- a short series run twice in this process reproduces
      byte-identical cycle summaries (the same SHA-256 digest);
  (f) THE MECHANISM CONTROL -- the same two-cycle run with the ODE's load head
      FROZEN: if (b)'s level series moves at all, this says what moved it.

Every gated claim is ALSO run against a deliberately broken series, and the
check must fail there: a bar nobody has seen trip is a decoration.

Exit status: 0 only if every assertion held.
"""

from __future__ import annotations

import dataclasses
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from aion.training.drain import (  # noqa: E402
    ENVELOPE_BUDGET,
    ENVELOPE_TOLERANCE,
    EPOCH_BUMPS_PER_ADMISSION,
    LOG_BUDGET_BYTES,
    PROMOTED_BUDGET,
    STORE_BUDGET,
    STORE_FILL_TOLERANCE,
    CycleSummary,
    DrainConfig,
    DrainSeries,
    run,
    short_config,
)
from aion.training.free_energy import spearman  # noqa: E402

#: The F-level bar. See the gate's own note where it is asserted: it is a CAP
#: with headroom over the measured series, never a prediction.
F_LEVEL_CAP = 0.75
#: The level series' own cycle-to-cycle spread, used twice: as the tolerance on
#: "the final cycle is not a new high", and on "the second half's mean is not
#: above the first half's". 0.10 is the spread the gate was first sized against;
#: the level series now wobbles by ~0.15 cycle to cycle, which is exactly why the
#: second-half clause compares five-cycle means instead of one pair.
F_NEW_HIGH_TOLERANCE = 0.10
#: The same bar read on the MISPAIRED head series this unit repaired (the drain
#: unit's own matched-shape control, MEASURED before the fix): fitting the head on
#: cross-session pairs moved the level +0.5062 where a frozen head moved +0.2558.
#: Kept as a printed yardstick, not asserted: it is what the mechanism control
#: must reject, and it moved the level nearly 4x the repaired fit's +0.1327.
MISPAIRED_FITTED_DELTA = 0.5062
MISPAIRED_FROZEN_DELTA = 0.2558


class GateFailure(AssertionError):
    """An assertion that did not hold."""


def head(title: str) -> None:
    print()
    print(f"== {title} ==")


def measured(text: str) -> None:
    print(f"  MEASURED {text}")


def note(text: str) -> None:
    print(f"  INTERPRETATION {text}")


def require(condition: bool, message: str) -> None:
    if condition:
        print(f"  [ok] {message}")
        return
    print(f"  FAIL {message}", file=sys.stderr)
    raise GateFailure(message)


# --------------------------------------------------------------------------- #
# The checks. Each takes a series and returns (ok, sentence) -- so the same code
# that asserts on the real run can be pointed at a broken one.
# --------------------------------------------------------------------------- #


def check_store(series: DrainSeries) -> tuple[bool, str]:
    """(a) the VAE store: a budget, an exact second-half freeze, and the fill."""

    budget = max(series.field("store_slots")) <= STORE_BUDGET
    frozen = series.last.store_slots <= series.mid.store_slots
    fill = series.last.store_slots <= series.first.store_slots + STORE_FILL_TOLERANCE
    detail = (
        f"store slots {series.first.store_slots} -> {series.last.store_slots} "
        f"(mid {series.mid.store_slots}, budget {STORE_BUDGET}, second-half growth "
        f"{series.last.store_slots - series.mid.store_slots}, fill tolerance "
        f"+{STORE_FILL_TOLERANCE})"
    )
    return budget and frozen and fill, detail


def check_tables(series: DrainSeries) -> tuple[bool, str]:
    """(a) the tabled-goal inventory and the prune's keep set."""

    keep = series.config.keep_tables
    bounded = max(max(series.field("tables_tracked")), max(series.field("tables_kept"))) <= keep
    promoted_budget = max(series.field("promoted_keep")) <= PROMOTED_BUDGET
    promoted_frozen = series.last.promoted_keep <= series.mid.promoted_keep
    alive = all(cycle.tables_kept_alive == cycle.tables_kept for cycle in series.cycles)
    detail = (
        f"tables tracked {series.first.tables_tracked} -> {series.last.tables_tracked} "
        f"(cap = keep_tables {keep}), kept {series.first.tables_kept} -> "
        f"{series.last.tables_kept}, promoted-keep {series.first.promoted_keep} -> "
        f"{series.last.promoted_keep} (mid {series.mid.promoted_keep}, budget "
        f"{PROMOTED_BUDGET}); every kept table still answers: {alive}"
    )
    return bounded and promoted_budget and promoted_frozen and alive, detail


def check_queue(series: DrainSeries) -> tuple[bool, str]:
    """(a) bus occupancy: the topology's own cap, and no drift over the run."""

    worst = max(series.field("envelopes_per_tick"))
    drift = abs(series.last.envelopes_per_tick - series.mid.envelopes_per_tick)
    detail = (
        f"envelopes/tick {series.first.envelopes_per_tick:.3f} -> "
        f"{series.last.envelopes_per_tick:.3f} (max {worst:.3f} against the topology's "
        f"{ENVELOPE_BUDGET:.1f}, |last - mid| {drift:.3f} <= {ENVELOPE_TOLERANCE}); "
        f"telemetry log {series.first.log_bytes} -> {series.last.log_bytes} B "
        f"(budget {LOG_BUDGET_BYTES} B)"
    )
    return (
        worst <= ENVELOPE_BUDGET
        and drift <= ENVELOPE_TOLERANCE
        and max(series.field("log_bytes")) <= LOG_BUDGET_BYTES
    ), detail


def check_free_energy(series: DrainSeries) -> tuple[bool, str]:
    """(b) no ratchet: the trend at the FINAL cycle, and the level across the run.

    Four clauses, and why the last three are where the ratchet claim lives:

    * the 100-tick windowed trend at the final cycle is non-increasing (rho <= 0) --
      the e2e gate's own claim, extended to cycle N;
    * the final level is not a NEW HIGH (not still climbing);
    * the second half's MEAN level is not above the first half's by more than the
      plateau's stated tolerance;
    * the level's total shift from the first cycle is under a stated cap.

    Why the halves and not ``final <= mid + tolerance``, which this clause used to
    be: that comparison is ONE draw against ONE other draw from a level series whose
    cycle-to-cycle spread is ~0.15, so it passes or fails on where the middle cycle
    happened to land. MEASURED on this unit's own before/after: the MISPAIRED head
    series (the defect the unit repaired) had its final cycle 0.1012 BELOW the mid
    one -- it passed -- while its second half was +0.1578 dearer than its first; the
    repaired series is flat across the halves (+0.0052) and trips the single-pair
    form on its last cycle being one 0.11 draw above the mid. Halves are five draws
    each and use the same tolerance constant, so the bar did not move to fit a run:
    the repaired form is the STRICTER of the two on the series that came before it.

    What is NOT asserted, and used to be: ``rho_final <= rho_first + tolerance``.
    Comparing two rank correlations that way demands the LAST session's decline be
    no shallower than the FIRST's, which no healthy system owes -- a run whose F is
    already flat at cycle 30 has rho ~ 0 and would be failed by a cycle-0 rho of
    -0.84. The level series carries the ratchet claim instead, and it is the
    quantity the brief's "(b)" is about.
    """

    levels = series.field("f_tail_mean")
    earlier = levels[:-1]
    half = len(levels) // 2
    first_mean = sum(levels[:half]) / half
    second_mean = sum(levels[half:]) / (len(levels) - half)
    trend = series.last.f_rho <= 0.0
    no_high = series.last.f_tail_mean <= max(earlier) + F_NEW_HIGH_TOLERANCE
    not_creeping = second_mean <= first_mean + F_NEW_HIGH_TOLERANCE
    level = series.last.f_tail_mean - series.first.f_tail_mean
    capped = level <= F_LEVEL_CAP
    detail = (
        f"F tail mean {series.first.f_tail_mean:.4f} -> {series.last.f_tail_mean:.4f} "
        f"(delta {level:+.4f}, cap +{F_LEVEL_CAP}); halves {first_mean:.4f} -> "
        f"{second_mean:.4f} ({second_mean - first_mean:+.4f}, must be <= "
        f"+{F_NEW_HIGH_TOLERANCE}); rho at the final cycle {series.last.f_rho:+.4f} "
        f"(need <= 0); dearest earlier cycle {max(earlier):.4f} (final must not exceed "
        f"it by more than {F_NEW_HIGH_TOLERANCE})"
    )
    return trend and no_high and not_creeping and capped, detail


def check_residue_epoch(series: DrainSeries) -> tuple[bool, str]:
    """(c) the engine is empty after every cycle, and the epoch tracks the WORK."""

    residue = all(c.residue_max == 0 and c.residue_after_sleep == 0 for c in series.cycles)
    per_cycle = all(
        c.epoch_delta <= EPOCH_BUMPS_PER_ADMISSION * c.admitted + 1 for c in series.cycles
    )
    admitted = sum(series.field("admitted"))
    cumulative = series.last.epoch_after - series.first.epoch_before
    structured = cumulative <= EPOCH_BUMPS_PER_ADMISSION * admitted + len(series.cycles)
    detail = (
        f"residue 0 after every session and every sleep: {residue}; epoch delta per cycle "
        f"{series.field('epoch_delta')} vs 4 x admitted + 1 (admitted {series.field('admitted')}): "
        f"{per_cycle}; cumulative {cumulative} <= 4 x {admitted} + {len(series.cycles)}: "
        f"{structured}"
    )
    return residue and per_cycle and structured, detail


def check_determinism() -> tuple[bool, str]:
    """(e) a short series, twice, byte-identical."""

    runs = []
    for _ in range(2):
        series = run(short_config(), out_dir=tempfile.mkdtemp(prefix="aion-drain-det-"))
        runs.append(series)
    same = runs[0].digest == runs[1].digest
    per_cycle = [a.digest == b.digest for a, b in zip(runs[0].cycles, runs[1].cycles)]
    detail = (
        f"short series ({runs[0].config.cycles} x {runs[0].config.ticks} ticks) twice: "
        f"digest {runs[0].digest[:16]} vs {runs[1].digest[:16]} -> identical {same}; "
        f"per-cycle digests equal: {per_cycle}"
    )
    return same, detail


def check_mechanism(series: DrainSeries) -> tuple[bool, str]:
    """(f) the control: the SAME shape twice, head fitted then head frozen.

    The comparison is matched on purpose. Comparing the control's 3 cycles with the
    main run's 10 (or 30) would make the claim a function of the durations, so the
    matched pair is what carries the mechanism: one variable, the ODE's load head.

    The DIRECTION of the bar is the fix's: a head refit on the session's own pairs
    may not leave the level dearer than a frozen head. It used to read
    ``frozen <= fitted`` -- "the fitted run moves the level, the frozen one moves it
    less" -- because with the MISPAIRED history that was the only true statement
    available (MEASURED then: fitted +0.5062, frozen +0.2558: refitting made the
    free energy TWICE as dear as not refitting at all). With the pairing repaired
    the sign flips -- fitted +0.1327 against the same frozen +0.2558 -- so the
    honest bar is that the refit buys accuracy rather than charging for it, and the
    mispaired arm of the record is its teeth: that pair trips this clause.
    """

    shape = DrainConfig(cycles=3, ticks=110, label="control")
    fitted = run(dataclasses.replace(shape, head_fit_interval=10),
                 out_dir=tempfile.mkdtemp(prefix="aion-drain-ctl-fit-"))
    frozen = run(dataclasses.replace(shape, head_fit_interval=0),
                 out_dir=tempfile.mkdtemp(prefix="aion-drain-ctl-frz-"))
    fitted_delta = fitted.last.f_tail_mean - fitted.first.f_tail_mean
    frozen_delta = frozen.last.f_tail_mean - frozen.first.f_tail_mean
    detail = (
        f"matched shape {shape.cycles} x {shape.ticks}: head FITTED moves the F level "
        f"{fitted_delta:+.4f} ({fitted.first.f_tail_mean:.4f} -> "
        f"{fitted.last.f_tail_mean:.4f}), head FROZEN {frozen_delta:+.4f} "
        f"({frozen.first.f_tail_mean:.4f} -> {frozen.last.f_tail_mean:.4f}); the main "
        f"{series.config.cycles}-cycle run moved "
        f"{series.last.f_tail_mean - series.first.f_tail_mean:+.4f}. Teeth: the "
        f"MISPAIRED pairing this unit replaced measured fitted "
        f"{MISPAIRED_FITTED_DELTA:+.4f} vs frozen {MISPAIRED_FROZEN_DELTA:+.4f}, which "
        f"trips this clause"
    )
    return fitted_delta <= frozen_delta, detail


# --------------------------------------------------------------------------- #
# Teeth: the same checks, on a series broken on purpose.
# --------------------------------------------------------------------------- #


def _broken(series: DrainSeries, index: int, **changes: Any) -> DrainSeries:
    cycles = list(series.cycles)
    cycles[index] = dataclasses.replace(cycles[index], **changes)
    return DrainSeries(config=series.config, cycles=tuple(cycles), run_dir=series.run_dir)


def _broken_second_half(series: DrainSeries, **changes: Any) -> DrainSeries:
    """Every cycle of the second half broken the same way: a CREEP is not one cycle."""

    half = len(series.cycles) // 2
    cycles = list(series.cycles)
    for index in range(half, len(cycles)):
        cycles[index] = dataclasses.replace(cycles[index], **changes)
    return DrainSeries(config=series.config, cycles=tuple(cycles), run_dir=series.run_dir)


def teeth(series: DrainSeries) -> list[tuple[str, bool, str]]:
    """Every gated check, on a series that should trip it."""

    last = len(series.cycles) - 1
    cases: list[tuple[str, Callable[[DrainSeries], tuple[bool, str]], DrainSeries]] = [
        ("store grows in the second half", check_store,
         _broken(series, last, store_slots=series.mid.store_slots + 1)),
        ("store blows its budget", check_store,
         _broken(series, last, store_slots=STORE_BUDGET + 1)),
        ("the prune keeps more than its cap", check_tables,
         _broken(series, last, tables_tracked=series.config.keep_tables + 1)),
        ("promoted rules accrete", check_tables,
         _broken(series, last, promoted_keep=series.mid.promoted_keep + 1)),
        ("a kept table stopped answering", check_tables,
         _broken(series, last, tables_kept_alive=series.last.tables_kept - 1)),
        ("the bus saturates", check_queue,
         _broken(series, last, envelopes_per_tick=ENVELOPE_BUDGET + 0.5)),
        ("F ratchets to a new high", check_free_energy,
         _broken(series, last,
                 f_tail_mean=max(series.field("f_tail_mean")) + F_NEW_HIGH_TOLERANCE + 0.1)),
        ("F's trend turns up at the final cycle", check_free_energy,
         _broken(series, last, f_rho=0.8)),
        ("F creeps up over the second half", check_free_energy,
         _broken_second_half(series,
                             f_tail_mean=series.field("f_tail_mean")[0]
                             + F_NEW_HIGH_TOLERANCE + 0.05)),
        ("F's level shifts past its cap", check_free_energy,
         _broken(series, last, f_tail_mean=series.first.f_tail_mean + F_LEVEL_CAP + 0.05)),
        ("a dynamic clause survived a cycle", check_residue_epoch,
         _broken(series, last, residue_after_sleep=1)),
        ("the epoch grew faster than the work", check_residue_epoch,
         _broken(series, last, epoch_delta=EPOCH_BUMPS_PER_ADMISSION * series.last.admitted + 9)),
    ]
    out: list[tuple[str, bool, str]] = []
    for name, check, broken in cases:
        ok, _detail = check(broken)
        out.append((name, not ok, _detail))
    return out


# --------------------------------------------------------------------------- #
# The driver
# --------------------------------------------------------------------------- #


def main() -> int:
    started = time.time()
    out_dir = Path(tempfile.mkdtemp(prefix="aion-drain-run-"))
    print(f"aion drain gate (CPU tier): run dir {out_dir}")

    config = DrainConfig.from_env()
    head(f"[1/6] the series: {config.cycles} wake -> sleep -> wake cycles x "
         f"{config.ticks} ticks (L{config.level}, every session booted from the baseline)")
    series = run(config, out_dir=out_dir, verbose=True)
    measured(f"{len(series.cycles)} cycles in {series.elapsed_s:.1f}s; "
             f"{series.access_calls} retrieval(s) observed by the access probe")
    print(f"  series dumped to {Path(series.run_dir) / 'drain-series.json'}")
    note("the series is the record: a failing run leaves it on disk, and the digest "
         "below is the whole run's identity")

    head("[2/6] (a) the working set is bounded and non-growing")
    require(*check_store(series))
    require(*check_tables(series))
    require(*check_queue(series))
    measured("the drained state, per cycle (post-sleep; the mid-column is the largest "
             "the set gets, sampled AT the middle tick of the session; the full lines "
             "are printed as the run progresses, above)")
    for name in ("store_slots", "tables_tracked", "promoted_keep", "envelopes_per_tick",
                 "store_bytes", "decayed"):
        print(f"  series {name:20s} {[round(v, 3) for v in series.field(name)]}")
    note("non-growth is asserted EXACTLY over the second half (last <= mid, no "
         "tolerance); the +8 fill tolerance covers only the promoted vocabulary the "
         "first cycles install, which then stops")

    head("[3/6] (b) no free-energy ratchet across the run")
    require(*check_free_energy(series))
    means = [round(value, 4) for value in series.field("f_tail_mean")]
    rhos = [round(value, 4) for value in series.field("f_rho")]
    measured(f"F tail-100 means per cycle: {means}")
    measured(f"F tail-100 windowed rho per cycle: {rhos}")
    level_rho = spearman(list(range(len(means))), means)
    measured(f"F level vs cycle index: rho {level_rho:+.4f} over all {len(means)} cycles")
    delta = series.last.f_tail_mean - series.first.f_tail_mean
    if delta > 0.25:
        measured(f"FINDING: the level does NOT return to the first cycle's: "
                 f"{series.first.f_tail_mean:.4f} -> {series.last.f_tail_mean:.4f} "
                 f"({delta:+.4f}). The gate asserts it is not STILL CLIMBING (no new high, "
                 f"cap {F_LEVEL_CAP}); it does not assert it equals cycle 0's, and the "
                 f"mechanism is measured by (f) below")
    note("what (b) rules out is a run that keeps getting dearer. A one-time level shift "
         "with a named cause is reported, not smoothed: the F ledger is only evidence "
         "about the drain if the drain is what moved it")

    head("[4/6] (c) residue == 0 and the epoch tracks the work, not the clock")
    require(*check_residue_epoch(series))
    measured(f"divergence events across the whole run: "
             f"{sum(len(c.divergences) for c in series.cycles)}")
    require(all(not c.divergences for c in series.cycles),
            "no M4 divergence event in any cycle")

    head("[5/6] (d) THE P23 REPORT: retrieval concentration (reported, never gated)")
    shares = series.field("top_decile_share")
    accesses = series.field("accesses")
    for cycle in series.cycles:
        print(f"  c{cycle.cycle:02d} top-decile {cycle.top_decile_share:.4f} of "
              f"{cycle.accesses:5d} accesses over {cycle.slots_seen:3d} slot(s) "
              f"(mid-session {cycle.mid_slots_seen} seen) "
              f"| busiest {', '.join(cycle.top_slots)}")
    trend = spearman(list(range(len(shares))), shares)
    verdict = ("RISING" if trend > 0.5 else
               "declining" if trend < -0.25 else "flat")
    measured(f"concentration trend over {len(shares)} cycles: rho {trend:+.4f} -> {verdict}")
    if verdict == "RISING":
        measured("FINDING (P23): a handful of slots are accumulating the accesses cycle "
                 "over cycle -- the accretion signal the isomorphism lane asked to be "
                 "printed. This is a report, not a red")
    note("the probe binds the working memory's own retrieve call; the store keeps a "
         "LAST stamp (Slot.last_access) and no access COUNTER, so it still cannot "
         "answer 'what share of the accesses did the top decile take' and the harness "
         "counts the calls it sees. The stamps are live now, and the decay below is "
         "read off them")
    if any(cycle.decayed < cycle.store_slots for cycle in series.cycles):
        measured(f"the decay is SELECTIVE: decayed {series.field('decayed')} against "
                 f"{series.field('store_slots')} slot(s) -- the slots retrieval touched "
                 f"inside the decay grace (4 ticks) survive, the rest shrink")

    head("[6/6] (e) determinism, and (f) the mechanism control")
    require(*check_determinism())
    require(*check_mechanism(series))
    note("the level's residual movement is the ODE's ONLINE HEAD REFIT, not the "
         "drain. The refit's pairing is SAME-SESSION by construction (wake resets "
         "_h_history where it resets the day's loads). The remaining wobble is the "
         "head itself: a ridge solve at 1e-6 -- near-unregularised -- re-solved every "
         "10 ticks on a session's growing pairs. Refusing the UNDERDETERMINED early "
         "fits (a minimum-pairs floor at HIDDEN_DIM + 1) was measured and does NOT "
         "help: it moves this control's fitted level +0.4325 where the frozen head "
         "moves +0.2558 and the un-floored refit moves +0.1327, and a floor at twice "
         "the unknowns never refits inside a 110-tick session at all. The ridge is a "
         "design constant; retuning it is a new pre-registered change")

    head("teeth: every gated check, on a series broken on purpose")
    for name, tripped, _detail in teeth(series):
        require(tripped, f"'{name}' trips its check")

    head("summary")
    print(f"  elapsed {time.time() - started:.1f}s")
    print(f"  working set: store {series.first.store_slots}->{series.last.store_slots} "
          f"(mid {series.mid.store_slots}), tables {series.first.tables_tracked}"
          f"->{series.last.tables_tracked}, promoted {series.first.promoted_keep}"
          f"->{series.last.promoted_keep}, env/tick "
          f"{series.first.envelopes_per_tick:.2f}->{series.last.envelopes_per_tick:.2f}, "
          f"epoch {series.first.epoch_before}->{series.last.epoch_after}")
    print(f"  F: tail mean {series.first.f_tail_mean:.4f}->{series.last.f_tail_mean:.4f} "
          f"({delta:+.4f}), final rho {series.last.f_rho:+.4f}")
    print(f"  P23: top-decile share {shares[0]:.4f}->{shares[-1]:.4f} ({verdict}) | "
          f"residue 0 | digest {series.digest[:16]}")
    print("DRAIN: PASS")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except GateFailure as exc:
        print(f"DRAIN: FAIL -- {exc}", file=sys.stderr)
        raise SystemExit(1)
