"""The flat-cost drain harness: is the working set BOUNDED and NON-GROWING?

The cross-lane law this module makes checkable (the isomorphism lane's P33/P34,
adopted into this lane's plan as standing design guidance): a system's self-cost
must be FLAT IN RUN LENGTH. The drain is the sleep cycle -- the table prune, the
VAE decay of unaccessed slots, the epoch bookkeeping -- and the failure it is
supposed to prevent is a working set that accretes: every cycle adds more than
the cycle forgets.

So the measurement is not "does one session look healthy" (the e2e gate owns
that) but "does the Nth cycle cost what the first one did". This module RUNS the
long series and records it; it asserts nothing. The gate
(``tests/drain/gate.py``) asserts, because a harness that decides what is
healthy is a harness whose bar moves with its data.

WHAT IS IN THE WORKING SET, and what is deliberately NOT
--------------------------------------------------------
The distinction the brief asks to be made explicit:

* the WORKING SET -- the store's slots, the tabled-goal inventory, the prune's
  keep set, the bus occupancy per tick. This is what must be flat. It is the
  thing a drain forgets from;
* the LOG -- the telemetry database, and the Prolog server's crash-replay state
  log. A log grows by design, so growth there is not the leak this harness is
  looking for; it is reported per cycle and bounded, never required to be
  constant.

Three per-cycle posts, all on the drained (post-sleep) state, plus one sample
MID-session (waking is when the working set is at its largest):

1. PROLOG side -- the table inventory the WORLD keeps (``TableLRU``: the goals it
   has asked, which one sleep keeps, which were promoted), the prune's kept and
   dropped sets, and the count of kept goals that still answer. SWI exposes no
   table iterator this project trusts, so the world's own bookkeeping is the
   inventory, and "still answers" is behaviour rather than introspection.
2. MEMORY side -- VAE slot count, slots decayed, and the retrieval concentration
   the P23 law asks about: the share of all accesses taken by the top decile of
   slots. A monotone handful of slots hoovering the accesses cycle over cycle is
   the accretion signal; it is PRINTED, never gated, because P23's ruling is
   report-only and a rate-shaped gravity looks exactly like a Polya urn until it
   is plotted.
3. QUEUE / OVERHEAD -- envelopes per tick (the bus's steady-state occupancy),
   the epoch's growth per cycle (a clock, so linear is expected: the assertion
   the gate makes is that it is not SUPER-linear, i.e. bounded by the work), and
   the telemetry database's size (the log).

And 4. FREE ENERGY -- the 100-tick windowed F trend of the LAST session, the
way the e2e gate reads one session, computed for EVERY cycle so a ratchet
shows up as a level series rather than as a single pass.

DETERMINISM. Every component here is a pure function of ``(seed, tick)`` and the
envelope it consumed, so a series is a property of the CODE. :meth:`DrainSeries.digest`
is the SHA-256 of the canonical JSON of every cycle's summary, and the gate
re-runs a short series twice and requires the two digests to be equal.

HONEST LIMITS, stated because a reader will look for them:

* the CPU tier is the tier this runs: fixture DMN, deterministic CEN, the Lean
  insertion guard, no network, no model endpoint, no GPU;
* ``Slot.last_access`` is stamped by the working memory's own ACCESS clock (one
  bump per waking tick, monotone across sessions: ``world.access_clock`` handed
  to ``WorkingMemory.retrieve``), so ``decay_unaccessed`` now shrinks only the
  slots nothing has touched inside the grace window -- the access-based drain the
  design states. At ``decay_grace=4`` against a 220-tick session that still leaves
  most slots outside the window (MEASURED: 8-22 of 29-36 per cycle), so the decay
  remains a broad shrink; the constant is the sleep cycle's, untouched here. The
  concentration measure stays the harness's because the store keeps a last stamp
  and no access COUNT;
* the telemetry log is keyed on ``(session, tick)``, where ``session`` is the epoch
  the session began at, so every cycle's rows survive: the database grows with the
  number of sessions, which is what a log by design does (MEASURED: 90 KB after
  cycle 0, then +47-57 KB per cycle, 561 KB at ten). The gate BOUNDS it (8 MiB) and
  does not require it to be flat -- the working set is the thing that must be.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from .free_energy import spearman, window_means

__all__ = [
    "AccessProbe",
    "CycleSummary",
    "DrainConfig",
    "DrainSeries",
    "EPOCH_BUMPS_PER_ADMISSION",
    "ENVELOPE_BUDGET",
    "ENVELOPE_TOLERANCE",
    "FE_WINDOW",
    "FE_WINDOW_SIZE",
    "LOG_BUDGET_BYTES",
    "PROMOTED_BUDGET",
    "STORE_BUDGET",
    "STORE_FILL_TOLERANCE",
    "run",
    "short_config",
]

#: The default long run: ten cycles of the e2e's per-cycle tick budget. Ten is
#: the bottom of the brief's 10-20 range and it is ten because the gate has a
#: 1-3 minute budget and one cycle costs ~13 s on this box (MEASURED).
DRAIN_CYCLES = 10
DRAIN_TICKS = 220
#: ``AION_DRAIN_LONG=1`` triples the cycles for the record (the gate's CI run
#: stays at the default).
DRAIN_LONG_CYCLES = 30

#: The free-energy window the plan names, and the window the trend is built from.
FE_WINDOW = 100
FE_WINDOW_SIZE = 10

# -- the stated budgets (the gate's bars; each is derived from the topology or
#    from the measured series, and `tests/drain/gate.py` prints which) --------- #
#: A slot budget: the L2 corpus the harness ingests is 29 slots and the promoted
#: vocabulary it adds is single-digit, so 256 is ~7x headroom on a bound, not a
#: prediction.
STORE_BUDGET = 256
#: The boot vocabulary's ONE-TIME fill: the promoted rules that exist by the end
#: of the first few cycles. Non-growth is asserted exactly (0 tolerance) over the
#: SECOND HALF of the run; this tolerance covers only the run's own fill-in.
STORE_FILL_TOLERANCE = 8
#: The prune's promoted-keep set: a budget, plus exact non-growth over the second
#: half.
PROMOTED_BUDGET = 64
#: The telemetry log's own budget (the LOG is allowed to grow; this is a cap).
LOG_BUDGET_BYTES = 8 * 1024 * 1024
#: The topology's maximum envelopes per tick -- the same constant the free-energy
#: meter normalises the channel-load term against.
ENVELOPE_BUDGET = 8.0
#: Bus occupancy is a mean over 220 ticks, so this tolerance is the noise of a
#: mean, not slack for growth: MEASURED cycle-to-cycle spread 0.46 envelopes/tick.
ENVELOPE_TOLERANCE = 1.0
#: The epoch's STRUCTURAL bound: one reduction asserts at most two assumptions
#: (the translator's, plus the memory terms its goal is about) and retracts each,
#: so at most four bumps per admission, plus one for the sleep cycle itself.
EPOCH_BUMPS_PER_ADMISSION = 4


@dataclass(frozen=True)
class DrainConfig:
    """Everything a series is a function of. No wall clock, no environment."""

    cycles: int = DRAIN_CYCLES
    ticks: int = DRAIN_TICKS
    level: int = 2
    seed: int = 20_261_117
    keep_tables: int = 16
    boot: bool = True
    head_fit_interval: int = 10
    label: str = "drain"

    @classmethod
    def from_env(cls) -> "DrainConfig":
        """The long mode, and the two overrides, read once here and nowhere else."""

        cycles = int(os.environ.get("AION_DRAIN_CYCLES", "0") or 0) or (
            DRAIN_LONG_CYCLES if os.environ.get("AION_DRAIN_LONG") == "1" else DRAIN_CYCLES
        )
        ticks = int(os.environ.get("AION_DRAIN_TICKS", "0") or 0) or DRAIN_TICKS
        return cls(
            cycles=cycles,
            ticks=ticks,
            keep_tables=int(os.environ.get("AION_DRAIN_KEEP_TABLES", "0") or 0) or 16,
            head_fit_interval=int(os.environ.get("AION_DRAIN_HEAD_FIT", "10")),
            label="long" if os.environ.get("AION_DRAIN_LONG") == "1" else "drain",
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "cycles": self.cycles,
            "ticks": self.ticks,
            "level": self.level,
            "seed": self.seed,
            "keep_tables": self.keep_tables,
            "boot": self.boot,
            "head_fit_interval": self.head_fit_interval,
            "label": self.label,
        }


def short_config(cycles: int = 2, ticks: int = 40, **kwargs: Any) -> DrainConfig:
    """The shape the determinism re-run and the unit tests use."""

    return DrainConfig(cycles=cycles, ticks=ticks, label="short", **kwargs)


# --------------------------------------------------------------------------- #
# The retrieval probe: the P23 concentration, measured from the calls the loop
# already makes (nothing in the world is edited for it).
# --------------------------------------------------------------------------- #


@dataclass
class AccessProbe:
    """Counts which SLOTS the working memory retrieves, by binding its own call.

    ``WorkingMemory.retrieve`` is a public method and the store's ``Slot`` carries
    no access counter that this build advances (see the module docstring), so the
    distribution P23 asks about has to be measured where the accesses happen. The
    binding is additive: the wrapped call returns exactly what the original did.
    """

    counts: Counter = field(default_factory=Counter)
    calls: int = 0
    bound: bool = False

    def bind(self, world: Any) -> "AccessProbe":
        retrieve = world.wm.retrieve

        def counted(text: str, k: int) -> Any:
            hits = retrieve(text, k)
            self.calls += 1
            for slot_id, _score in hits:
                self.counts[slot_id] += 1
            return hits

        world.wm.retrieve = counted
        self.bound = True
        return self

    @property
    def accesses(self) -> int:
        return int(sum(self.counts.values()))

    def top_decile(self) -> tuple[int, float]:
        """(how many slots the top decile is, its share of all accesses)."""

        values = sorted(self.counts.values(), reverse=True)
        if not values:
            return 0, 0.0
        size = max(1, len(values) // 10)
        return size, round(float(sum(values[:size]) / sum(values)), 6)

    def top_slots(self, n: int = 3) -> tuple[str, ...]:
        """The n most-accessed slots, as ``id:count`` -- the P23 report's names."""

        ranked = self.counts.most_common(n)
        return tuple(f"{slot_id}:{count}" for slot_id, count in ranked)

    def as_dict(self) -> dict[str, Any]:
        size, share = self.top_decile()
        return {
            "calls": int(self.calls),
            "slots_seen": len(self.counts),
            "accesses": self.accesses,
            "top_decile_slots": int(size),
            "top_decile_share": float(share),
            "top_slots": list(self.top_slots()),
        }


# --------------------------------------------------------------------------- #
# One cycle's record
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class CycleSummary:
    """One wake -> sleep cycle, on the drained state plus one mid-session sample."""

    cycle: int = 0
    ticks: int = 0
    # -- the prolog side --------------------------------------------------- #
    epoch_before: int = 0
    epoch_after: int = 0
    epoch_delta: int = 0
    admitted: int = 0
    reductions: int = 0
    queries: int = 0
    table_hits: int = 0
    hit_rate: float = 0.0
    residue_max: int = 0
    residue_after_sleep: int = 0
    divergences: tuple[str, ...] = ()
    tables_tracked: int = 0
    tables_kept: int = 0
    tables_dropped: int = 0
    tables_kept_alive: int = 0
    promoted_keep: int = 0
    promoted_this: int = 0
    replayed: int = 0
    replay_verified: int = 0
    # -- the memory side --------------------------------------------------- #
    store_slots: int = 0
    store_bytes: int = 0
    decayed: int = 0
    slots_seen: int = 0
    accesses: int = 0
    top_decile_share: float = 0.0
    top_slots: tuple[str, ...] = ()
    boot_promoted: int = 0
    boot_residue: int = 0
    # -- queue / overhead -------------------------------------------------- #
    envelopes: int = 0
    envelopes_per_tick: float = 0.0
    channels: tuple[tuple[str, int], ...] = ()
    refusals: int = 0
    log_bytes: int = 0
    # -- free energy ------------------------------------------------------- #
    f_mean: float = 0.0
    f_tail_mean: float = 0.0
    f_tail_first: float = 0.0
    f_tail_last: float = 0.0
    f_rho: float = 0.0
    # -- within-session samples (waking is when the set is largest) -------- #
    mid_tables: int = 0
    mid_store: int = 0
    mid_slots_seen: int = 0

    def as_dict(self) -> dict[str, Any]:
        row = {
            name: getattr(self, name) for name in (
                "cycle", "ticks", "epoch_before", "epoch_after", "epoch_delta",
                "admitted", "reductions", "queries", "table_hits", "hit_rate",
                "residue_max", "residue_after_sleep", "tables_tracked", "tables_kept",
                "tables_dropped", "tables_kept_alive", "promoted_keep", "promoted_this",
                "replayed", "replay_verified", "store_slots", "store_bytes", "decayed",
                "slots_seen", "accesses", "top_decile_share", "boot_promoted",
                "boot_residue", "envelopes", "envelopes_per_tick", "refusals",
                "log_bytes", "f_mean", "f_tail_mean", "f_tail_first", "f_tail_last",
                "f_rho", "mid_tables", "mid_store", "mid_slots_seen",
            )
        }
        row["divergences"] = list(self.divergences)
        row["channels"] = dict(self.channels)
        row["top_slots"] = list(self.top_slots)
        return row

    @property
    def digest(self) -> str:
        canonical = json.dumps(self.as_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def as_line(self) -> str:
        """One line, the numbers the brief asks for, in its order."""

        return (
            f"c{self.cycle:02d} store {self.store_slots:3d} ({self.store_bytes:6d} B) "
            f"tables {self.tables_tracked:2d}/{self.tables_kept:2d} kept "
            f"promoted {self.promoted_keep:2d} decayed {self.decayed:3d} "
            f"| env/tick {self.envelopes_per_tick:5.2f} epoch {self.epoch_before}->"
            f"{self.epoch_after} (+{self.epoch_delta}) log {self.log_bytes:6d} B "
            f"| F tail {self.f_tail_mean:6.4f} rho {self.f_rho:+.4f} "
            f"| P23 top-decile {self.top_decile_share:.4f} of {self.accesses} access(es) "
            f"| mid store {self.mid_store} tables {self.mid_tables} "
            f"| residue {self.residue_max}/{self.residue_after_sleep}"
        )


# --------------------------------------------------------------------------- #
# The series
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class DrainSeries:
    """Every cycle's summary, in order, plus what the run was."""

    config: DrainConfig
    cycles: tuple[CycleSummary, ...] = ()
    run_dir: str = ""
    elapsed_s: float = 0.0
    access_calls: int = 0

    def field(self, name: str) -> list[Any]:
        return [getattr(cycle, name) for cycle in self.cycles]

    # -- the three posts the assertions compare ---------------------------- #
    @property
    def first(self) -> CycleSummary:
        return self.cycles[0]

    @property
    def last(self) -> CycleSummary:
        return self.cycles[-1]

    @property
    def mid(self) -> CycleSummary:
        """The middle cycle: the second half starts here when the run is even."""

        return self.cycles[len(self.cycles) // 2]

    @property
    def second_half(self) -> tuple[CycleSummary, ...]:
        return self.cycles[len(self.cycles) // 2 :]

    @property
    def digest(self) -> str:
        """The run's identity: SHA-256 over every cycle summary, in order."""

        parts = [cycle.digest for cycle in self.cycles]
        return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()

    def as_dict(self) -> dict[str, Any]:
        return {
            "config": self.config.as_dict(),
            "run_dir": self.run_dir,
            "digest": self.digest,
            "cycles": [cycle.as_dict() for cycle in self.cycles],
        }

    def write(self, path: str | os.PathLike | None = None) -> Path:
        """Dump the series as JSON -- the record a failing run leaves behind."""

        target = Path(path) if path is not None else Path(self.run_dir) / "drain-series.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.as_dict(), indent=2, sort_keys=True) + "\n")
        return target


# --------------------------------------------------------------------------- #
# The run
# --------------------------------------------------------------------------- #


def run(config: DrainConfig | None = None, *, out_dir: str | os.PathLike | None = None,
        verbose: bool = False) -> DrainSeries:
    """Run the wake -> sleep -> wake series and record every cycle.

    Nothing here decides pass or fail: it measures, records, and returns. The
    caller (the gate) asserts.
    """

    from ..sim.world import SimConfig, World
    from ..telemetry.log import TelemetryLog
    from ..training.curriculum import Curriculum

    cfg = config or DrainConfig.from_env()
    if cfg.cycles < 1 or cfg.ticks < 1:
        raise ValueError("a drain series needs at least one cycle of at least one tick")
    run_dir = Path(out_dir) if out_dir is not None else Path(
        tempfile.mkdtemp(prefix="aion-drain-")
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    state_dir = run_dir / "state"
    telemetry_path = run_dir / "telemetry.db"
    started = time.time()
    curriculum = Curriculum()
    probe = AccessProbe()
    cycles: list[CycleSummary] = []

    with TelemetryLog(telemetry_path) as telemetry:
        # THE FIXTURE WORKLOAD, ASKED FOR EXPLICITLY (#1125). This series measures the
        # DRAIN -- the store, the tables, the envelopes per tick, the F ledger -- and
        # its bands are PRE-REGISTERED on the deterministic workload (design
        # ``real/dmn-driven-DESIGN.md`` §7: a driven-DMN drain series is run 5's fresh
        # protocol, not a silent re-derivation here). MEASURED on the driven DMN, the
        # same series moves the F halves +0.0110 -> +0.1298 against a +0.1 tolerance:
        # the driven DMN asks about the store's own subjects, and a question about an
        # arbitrary subject fails the core's proofs more often than the workload's
        # core-vocabulary questions do -- a real reading, of a different thing.
        from ..dmn.generator import DmnConfig, FixtureDmn
        from .curriculum import FixtureDmnWorkload

        world = World(
            SimConfig(
                ticks=cfg.ticks, level=cfg.level, seed=cfg.seed,
                judge_seed=cfg.seed, ode_seed=cfg.seed, dmn_seed=0,
                head_fit_interval=cfg.head_fit_interval,
            ),
            telemetry=telemetry, state_dir=state_dir, curriculum=curriculum,
            seeded_dmn=FixtureDmnWorkload(FixtureDmn(DmnConfig(seed=0)), curriculum,
                                          level=cfg.level),
        )
        try:
            world.curriculum.ingest(world.store, level=cfg.level, epoch=0)
            probe.bind(world)
            for index in range(cfg.cycles):
                boot_promoted, boot_residue = (_boot(world, state_dir) if cfg.boot and index
                                               else (0, 0))
                sample: dict[str, int] = {}
                began = len(world.meter.history)
                report = _wake(world, cfg.ticks, cfg.ticks // 2, sample, probe)
                session = world.meter.values()[began:]
                tail = session[-FE_WINDOW:]
                means = window_means(tail, FE_WINDOW_SIZE)
                rho = spearman(list(range(len(means))), means)
                sleep = world.sleep(keep_tables=cfg.keep_tables)
                cycle = _summarize(
                    index, cfg, world, report, sleep, session, tail, means, rho,
                    probe, sample, boot_promoted, boot_residue,
                    telemetry_path.stat().st_size if telemetry_path.exists() else 0,
                )
                cycles.append(cycle)
                if verbose:
                    print("  " + cycle.as_line(), flush=True)
        finally:
            world.close()

    series = DrainSeries(
        config=cfg,
        cycles=tuple(cycles),
        run_dir=str(run_dir),
        elapsed_s=round(time.time() - started, 3),
        access_calls=int(probe.calls),
    )
    series.write()
    return series


def _boot(world: Any, state_dir: Path) -> tuple[int, int]:
    """The shipped session-start path: read permanence, leave the engine empty."""

    from ..sleep.cycle import SessionBootstrap

    bootstrap = SessionBootstrap(state_dir, store=world.store)
    baseline = bootstrap.load()
    residue = bootstrap.verify_engine_empty(world.wm)
    return (len(baseline.promoted) if baseline is not None else 0), int(residue)


def _wake(world: Any, ticks: int, mid: int, sample: dict[str, int],
          probe: AccessProbe) -> Any:
    """``world.wake`` with ONE mid-session sample, on the world's own seam.

    ``wake`` drives the loop by calling ``self.tick``, so an instance-level
    wrapper sees every tick and the session's bookkeeping is untouched. The
    sample is the working set at its largest: mid-wake, not post-sleep.
    """

    import asyncio

    original = world.tick

    async def instrumented(tick: int) -> Any:
        record = await original(tick)
        if tick == mid:
            sample["tables"] = len(world.tables)
            sample["store"] = len(world.store)
            sample["slots_seen"] = len(probe.counts)
        return record

    world.tick = instrumented
    try:
        return asyncio.run(world.wake(ticks))
    finally:
        del world.tick          # drop the instance attribute: the class's is back


def _summarize(index: int, cfg: DrainConfig, world: Any, report: Any, sleep: Any,
               session: Sequence[float], tail: Sequence[float], means: Sequence[float],
               rho: float, probe: AccessProbe, sample: dict[str, int],
               boot_promoted: int, boot_residue: int, log_bytes: int) -> CycleSummary:
    _size, share = probe.top_decile()
    return CycleSummary(
        cycle=index,
        ticks=cfg.ticks,
        epoch_before=int(sleep.epoch_before),
        epoch_after=int(sleep.epoch_after),
        epoch_delta=int(sleep.epoch_after) - int(sleep.epoch_before),
        admitted=int(report.admitted),
        reductions=int(report.reductions),
        queries=int(report.queries),
        table_hits=int(report.table_hits),
        hit_rate=round(float(report.table_hit_rate), 6),
        residue_max=int(report.residue_max),
        residue_after_sleep=int(sleep.residue_after),
        divergences=tuple(report.divergences),
        tables_tracked=len(world.tables),
        tables_kept=len(sleep.tables_kept),
        tables_dropped=len(sleep.tables_dropped),
        tables_kept_alive=int(sleep.tables_kept_alive),
        promoted_keep=len(world.tables.promoted),
        promoted_this=len(sleep.promoted),
        replayed=int(sleep.replayed),
        replay_verified=int(sleep.replay_verified),
        store_slots=len(world.store),
        store_bytes=int(sum(slot.key.nbytes + slot.value.nbytes for slot in world.store)),
        decayed=int(sleep.decayed),
        slots_seen=len(probe.counts),
        accesses=probe.accesses,
        top_decile_share=float(share),
        top_slots=probe.top_slots(),
        boot_promoted=int(boot_promoted),
        boot_residue=int(boot_residue),
        envelopes=int(report.envelopes),
        envelopes_per_tick=round(report.envelopes / max(1, cfg.ticks), 6),
        channels=tuple(sorted(dict(world.trace.counts).items())),
        refusals=int(world.bus.refused),
        log_bytes=int(log_bytes),
        f_mean=round(float(sum(session) / len(session)), 6) if session else 0.0,
        f_tail_mean=round(float(sum(tail) / len(tail)), 6) if tail else 0.0,
        f_tail_first=round(float(tail[0]), 6) if tail else 0.0,
        f_tail_last=round(float(tail[-1]), 6) if tail else 0.0,
        f_rho=round(float(rho), 6),
        mid_tables=int(sample.get("tables", 0)),
        mid_store=int(sample.get("store", 0)),
        mid_slots_seen=int(sample.get("slots_seen", 0)),
    )
