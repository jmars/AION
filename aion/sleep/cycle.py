"""The sleep cycle: the session's maintenance pass, and where permanence lives.

Seven jobs, in the order they must happen:

1. **the sensory mask goes ON, and the BUS enforces it** -- not this module. The
   mask is a publish-time denial in the bus's admission step (the guard the bus
   consults), so an attempt to hand the sleeping system an input raises
   ``BusRefusal`` instead of being filtered by a well-meaning caller.
2. **the Prolog tables are pruned** -- LRU over the day's goals, keeping the ones
   that were promoted, and the kept ones are proved to still answer afterwards.
3. **the day's unresolved terms are replayed through the (fake) CEN offline** --
   a reduction that failed during waking gets a second reading with no gate and
   no residue cost.
4. **the day's material is replayed through the DMN with thinking ON** -- the
   dream (``dmn/dream.py``), and the half this cycle was missing. Its emissions
   are CANDIDATES: they enter memory ONLY through the same verify-and-promote door
   job 3 uses, a dream that fails verification is recorded and dropped, the dream
   writes no slot, and the tabled subgoals it created are dropped unless the day
   asked the same goal. ``dream=None`` (the default) leaves this job out
   entirely, so an unwired sleep is byte-identical to what it was.
5. **verified rules are promoted to the VAE store AND to a next-boot baseline
   file** the loader consults at session start (plan D5). Permanence lives in
   files and in the VAE, NEVER in the running engine: the assertions that carried
   a replay are retracted like every other reduction's, and the cycle ends by
   proving the engine is empty again.
6. **the VAE decays unaccessed slots**, and the adapter regularisation runs.
   The regularisation is a CPU stub -- a proximal weight-decay step on the heads
   the CPU tier actually has -- and it says so, because pretrained LoRA adapters
   are the real tier and are not what this code touches.
7. **h(t0) is reset and the day's load statistics recalibrate the operating
   point**, and the epoch is bumped and persisted.

The reset and the recalibration are separate claims and M5 measures them
separately: ``||h_after - h_baseline||`` is the state claim, and the probe
responses are the behavioural one. A cycle that resets h but leaves the system
answering differently has cleared the state and kept the hysteresis.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import numpy as np


__all__ = [
    "BASELINE_FILENAME",
    "Baseline",
    "PromotedRule",
    "Recalibration",
    "SensoryMask",
    "SessionBootstrap",
    "SleepContext",
    "SleepCycle",
    "SleepError",
    "SleepReport",
    "TableLRU",
    "load_baseline",
    "load_baseline_of",
    "promoted_slot_id",
]

#: The fraction of a session the gate should keep open -- the operating point the
#: recalibration aims at. 0.65 is the plan's admission regime (open more often than
#: not, so the CEN does work), not a tuned constant.
TARGET_OPEN = 0.65

#: The next-boot baseline file the loader consults (D5: permanence in files).
BASELINE_FILENAME = "baseline.json"

#: The attribute the bus-consulted guard exposes for the sleep mask. The mask is
#: a property of the ADMISSION STEP, so sleep flips it on the guard the bus
#: already holds rather than intercepting a call.
SENSORY_MASK_ATTR = "sleeping"


class SleepError(RuntimeError):
    """The cycle refused to run: a precondition about the engine is not true."""


@dataclass(frozen=True)
class PromotedRule:
    """One rule the cycle promoted out of the ephemeral engine into permanence."""

    goal: str
    support: str
    epoch: int
    verified_by: str = "replay"

    def as_dict(self) -> dict[str, Any]:
        return {
            "goal": self.goal,
            "support": self.support,
            "epoch": int(self.epoch),
            "verified_by": self.verified_by,
        }


def promoted_slot_id(goal: str) -> str:
    """The store id a promoted goal becomes at the next boot.

    ONE rule in ONE place: :class:`SessionBootstrap` writes this id, and the dream
    asks it whether a goal it just verified is ALREADY permanent -- a dream that
    re-derived yesterday's rule must not promote it a second time (permanence is a
    set, and a store that accreted one slot per dream would be the working set the
    drain gate exists to keep flat).
    """

    return "promoted-" + hashlib.sha256(goal.encode("utf-8")).hexdigest()[:12]


@dataclass(frozen=True)
class Recalibration:
    """The day's load statistics, as the next session's operating point.

    The day's load statistics (median and spread of the load vector's mean) and,
    from them, the ADMISSION BAR the next session opens with: the quantile of the
    day's ``g`` that kept the gate open for :data:`TARGET_OPEN` of the ticks. The
    load itself is NOT rescaled -- measured: rescaling it by the day's spread
    (0.12 wide) amplified ordinary variation into saturation and closed the gate
    for the whole of the next session, which is the opposite of recalibrating.

    Nothing in ``regulator/gate.py`` moves: its maps stay the monotone functions
    their owner proved, and this moves where on them the session operates.
    """

    center: float
    scale: float
    p10: float
    p50: float
    p90: float
    admission_bar: float = 0.5

    def as_dict(self) -> dict[str, float]:
        return {
            "center": round(self.center, 9),
            "scale": round(self.scale, 9),
            "p10": round(self.p10, 9),
            "p50": round(self.p50, 9),
            "p90": round(self.p90, 9),
            "admission_bar": round(self.admission_bar, 9),
        }

    @classmethod
    def from_session(
        cls,
        loads: Sequence[Sequence[float]],
        gates: Sequence[float] = (),
        *,
        target_open: float = TARGET_OPEN,
    ) -> "Recalibration":
        """Fit from a day's load vectors and the ``g`` values it produced."""

        if not loads:
            return cls(center=0.5, scale=1.0, p10=0.5, p50=0.5, p90=0.5, admission_bar=0.5)
        means = np.asarray([float(np.mean(row)) for row in loads], dtype=float)
        p10, p50, p90 = (float(v) for v in np.percentile(means, [10, 50, 90]))
        scale = max(0.05, float(p90 - p10) / 2.5631)  # p10..p90 of a normal is 2.5631 sigma
        gates = [float(value) for value in gates if value is not None]
        bar = float(np.percentile(gates, 100.0 * (1.0 - target_open))) if gates else 0.5
        return cls(
            center=p50, scale=scale, p10=p10, p50=p50, p90=p90,
            admission_bar=min(0.95, max(0.05, bar)),
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Recalibration":
        return cls(
            center=float(data["center"]),
            scale=float(data["scale"]),
            p10=float(data["p10"]),
            p50=float(data["p50"]),
            p90=float(data["p90"]),
            admission_bar=float(data.get("admission_bar", 0.5)),
        )


def load_baseline(regulator: Any, batch: int = 1) -> Any:
    """The regulator's own baseline state -- its initial state, not a guess."""

    return regulator.initial_state(batch)


def load_baseline_of(h: Any) -> list[float]:
    return [round(float(value), 9) for value in np.asarray(h, dtype=float).reshape(-1)]


@dataclass(frozen=True)
class Baseline:
    """What the loader reads at session start.  Everything durable, nothing live."""

    version: int
    cycle: int
    epoch: int
    promoted: tuple[PromotedRule, ...]
    load_baseline: tuple[float, ...]
    recalibration: Recalibration
    vae_slots: int
    h_baseline: tuple[float, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "cycle": self.cycle,
            "epoch": self.epoch,
            "promoted": [rule.as_dict() for rule in self.promoted],
            "load_baseline": [round(v, 9) for v in self.load_baseline],
            "recalibration": self.recalibration.as_dict(),
            "vae_slots": int(self.vae_slots),
            "h_baseline": [round(v, 9) for v in self.h_baseline],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Baseline":
        return cls(
            version=int(data.get("version", 1)),
            cycle=int(data.get("cycle", 0)),
            epoch=int(data.get("epoch", 0)),
            promoted=tuple(
                PromotedRule(
                    goal=str(row["goal"]),
                    support=str(row.get("support", "")),
                    epoch=int(row.get("epoch", 0)),
                    verified_by=str(row.get("verified_by", "replay")),
                )
                for row in data.get("promoted", [])
            ),
            load_baseline=tuple(float(v) for v in data.get("load_baseline", [])),
            recalibration=Recalibration.from_dict(
                data.get("recalibration", {"center": 0.5, "scale": 1.0, "p10": 0.5, "p50": 0.5, "p90": 0.5})
            ),
            vae_slots=int(data.get("vae_slots", 0)),
            h_baseline=tuple(float(v) for v in data.get("h_baseline", [])),
        )


def write_baseline(state_dir: str | os.PathLike, baseline: Baseline) -> Path:
    """Persist the baseline atomically (a torn baseline is a torn session)."""

    directory = Path(state_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / BASELINE_FILENAME
    payload = json.dumps(baseline.as_dict(), sort_keys=True, indent=2)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    return path


def read_baseline(state_dir: str | os.PathLike) -> Optional[Baseline]:
    path = Path(state_dir) / BASELINE_FILENAME
    if not path.exists():
        return None
    return Baseline.from_dict(json.loads(path.read_text(encoding="utf-8")))


@dataclass
class SessionBootstrap:
    """What the loader does at session start: read permanence, touch no engine.

    The promoted rules become VAE slots (so the CEN can retrieve them) and the
    baseline supplies the epoch, the h reset value and the operating point. The
    Prolog engine is NOT consulted with them: that is D5's whole point, and
    :meth:`verify_engine_empty` is the check that the loader did not quietly put
    permanence where it does not belong.
    """

    state_dir: str | os.PathLike
    store: Any = None
    baseline: Optional[Baseline] = None

    def load(self) -> Optional[Baseline]:
        from ..memory.search import hashing_embed
        from ..memory.store import KEY_DIM, VALUE_DIM, Slot

        self.baseline = read_baseline(self.state_dir)
        if self.baseline is None:
            return None
        if self.store is not None:
            for rule in self.baseline.promoted:
                slot_id = promoted_slot_id(rule.goal)
                if slot_id in self.store:
                    continue
                self.store.add(
                    Slot(
                        id=slot_id,
                        key=_fold_vector(hashing_embed(rule.goal), KEY_DIM),
                        value=_fold_vector(hashing_embed(rule.goal), VALUE_DIM),
                        epoch=int(rule.epoch),
                        provenance=[f"promoted:{rule.verified_by}"],
                        text=rule.goal,
                    )
                )
        return self.baseline

    def verify_engine_empty(self, working_memory: Any) -> int:
        """The engine must hold no dynamic clause after a boot. Returns the count."""

        residue = int(working_memory.dynamic_clause_count())
        if residue != 0:
            raise SleepError(
                f"the loader left {residue} dynamic clause(s) in the engine: permanence "
                f"belongs in the VAE and the baseline file, never in a running engine"
            )
        return residue


def _fold_vector(vector: Any, dim: int) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    blocks = [float(np.sum(vector[start : start + 8])) for start in range(0, len(vector), 8)]
    out = np.zeros(dim, dtype=np.float32)
    for index, value in enumerate(blocks[:dim]):
        out[index] = value
    norm = float(np.linalg.norm(out))
    return out if norm == 0.0 else out / norm


def _dream_refusal(reduction: Any) -> str:
    """Why a dream did not become a permanent rule -- one sentence, for the record."""

    if reduction.declined:
        return f"declined: {reduction.translation.detail or 'no canonical reading'}"
    if reduction.status != "ok":
        return f"the engine answered {reduction.status}"
    return "not a ground closed fact"


@dataclass
class SensoryMask:
    """Flip the bus's own admission rule; the denial happens at publish time."""

    guard: Any
    active: bool = False

    def __enter__(self) -> "SensoryMask":
        if not hasattr(self.guard, SENSORY_MASK_ATTR):
            raise SleepError(
                f"the guard the bus consults exposes no {SENSORY_MASK_ATTR!r} switch, so "
                f"the sensory mask could not be enforced by the bus"
            )
        setattr(self.guard, SENSORY_MASK_ATTR, True)
        self.active = True
        return self

    def __exit__(self, *exc: object) -> None:
        setattr(self.guard, SENSORY_MASK_ATTR, False)
        self.active = False


@dataclass
class TableLRU:
    """The day's tabled goals, by recency and by hit count.

    SWI exposes no table iterator this project relies on, so the bookkeeping is
    the WORLD's (it is the only thing that asks), and what sleep does with it is
    an explicit ``abolish_table_subgoals`` per cold goal. Keeping a goal means not
    invalidating it; the check that a kept goal still answers is a fresh query
    afterwards, which is behaviour, not introspection.
    """

    last_seen: dict[str, int] = field(default_factory=dict)
    hits: dict[str, int] = field(default_factory=dict)
    promoted: set[str] = field(default_factory=set)

    def note(self, goal: str, tick: int, *, hit: bool = False) -> None:
        self.last_seen[goal] = int(tick)
        if hit:
            self.hits[goal] = self.hits.get(goal, 0) + 1

    def promote(self, goal: str) -> None:
        self.promoted.add(goal)

    def prune(self, *, keep: int, now: int) -> tuple[list[str], list[str]]:
        """(kept, dropped): promoted goals first, then the most recently seen."""

        ranked = sorted(self.last_seen, key=lambda g: (g in self.promoted, self.last_seen[g]), reverse=True)
        kept, dropped = ranked[:keep], ranked[keep:]
        for goal in list(self.dropped_tables(dropped)):
            self.last_seen.pop(goal, None)
        return kept, dropped

    @staticmethod
    def dropped_tables(dropped: Iterable[str]) -> Iterable[str]:
        return dropped

    def __len__(self) -> int:
        return len(self.last_seen)


@dataclass
class SleepReport:
    """Everything the cycle did, for the gate to print and assert on."""

    cycle: int
    epoch_before: int
    epoch_after: int
    masked: bool
    tables_before: int
    tables_kept: list[str] = field(default_factory=list)
    tables_dropped: list[str] = field(default_factory=list)
    tables_kept_alive: int = 0
    replayed: int = 0
    replay_verified: int = 0
    promoted: tuple[PromotedRule, ...] = ()
    decayed: int = 0
    regularisation: dict[str, Any] = field(default_factory=dict)
    h_norm_before: float = 0.0
    h_norm_after: float = 0.0
    h_reset_delta: float = 0.0
    recalibration: Optional[Recalibration] = None
    residue_after: int = 0
    baseline_path: str = ""
    unbalanced: tuple[str, ...] = ()
    #: The dream pass's own report (``dmn/dream.py``), or None when the cycle ran
    #: unwired. Additive: every construction site that predates the dream keeps
    #: working, and an unwired sleep carries no dream line at all.
    dream: Any = None

    def as_lines(self) -> list[str]:
        lines = [
            f"sleep cycle {self.cycle}: epoch {self.epoch_before} -> {self.epoch_after} "
            f"(persisted), sensory mask enforced by the bus: {self.masked}",
            f"  tables: {self.tables_before} tabled goals, {len(self.tables_kept)} kept "
            f"(promoted first), {len(self.tables_dropped)} dropped, "
            f"{self.tables_kept_alive}/{len(self.tables_kept)} kept goals still answer",
            f"  replay: {self.replayed} unresolved term(s), {self.replay_verified} verified, "
            f"{len(self.promoted)} promoted to the VAE + baseline file",
            f"  VAE: {self.decayed} slot(s) decayed; regularisation {self.regularisation.get('note', '')}",
            f"  h: |h| {self.h_norm_before:.4f} -> {self.h_norm_after:.4f}, "
            f"reset delta {self.h_reset_delta:.6f}",
            f"  residue after the cycle: {self.residue_after} dynamic clause(s)",
        ]
        if self.dream is not None:
            lines.extend(self.dream.as_lines())
        if self.recalibration is not None:
            lines.append(
                f"  recalibration: center {self.recalibration.center:.4f} "
                f"scale {self.recalibration.scale:.4f} "
                f"admission bar {self.recalibration.admission_bar:.4f} "
                f"(p10 {self.recalibration.p10:.4f} p50 {self.recalibration.p50:.4f} "
                f"p90 {self.recalibration.p90:.4f})"
            )
        lines.append(f"  baseline file: {self.baseline_path}")
        return lines


@dataclass
class SleepContext:
    """What the cycle needs from the world. All duck-typed, so sleep imports no sim.

    ``day`` is a list of dicts, one per waking tick: ``{"tick", "candidate",
    "load", "ok", "residue", "goal"}``. The cycle reads it; nothing else does.
    """

    guard: Any
    working_memory: Any
    server: Any
    book: Any
    clock: Any
    store: Any
    judge: Any
    regulator: Any
    day: Sequence[dict[str, Any]] = ()
    tables: TableLRU = field(default_factory=TableLRU)
    #: The memory feed the waking loop used (``dmn/feed.py``). The dream retrieves
    #: and reconsolidates through THIS one when it is supplied, which is what makes
    #: the R4 per-slot rate limit ONE budget across waking and dreaming instead of
    #: two independent ones. None means the dream builds its own over ``store``.
    feed: Any = None
    state_dir: str | os.PathLike = "."
    cycle: int = 0
    tick: int = 0
    h: Any = None
    backend: Any = None
    regularisation_lr: float = 1e-3


class SleepCycle:
    """The maintenance pass. One call per sleep; it never touches the bus's topology."""

    def __init__(self, *, keep_tables: int = 16, decay_grace: int = 4,
                 decay_factor: float = 0.9, replay_limit: int = 24,
                 dream: Any = None, dreamer: Any = None) -> None:
        self.keep_tables = int(keep_tables)
        self.decay_grace = int(decay_grace)
        self.decay_factor = float(decay_factor)
        self.replay_limit = int(replay_limit)
        #: The dream, and the seam it plugs into. ``dream=None`` -- the default --
        #: is an unwired sleep: job 4 does not run, no dream report is built, and
        #: every number the cycle produced before this unit is unchanged.
        self.dream = dream
        self.dreamer = dreamer

    # -- the pass ---------------------------------------------------------- #
    def run(self, ctx: SleepContext) -> SleepReport:
        epoch_before = int(ctx.book.clock.epoch)
        h_before = np.asarray(ctx.h if ctx.h is not None else load_baseline(ctx.regulator), dtype=float)

        with SensoryMask(ctx.guard) as mask:
            reported_masked = bool(mask.active)
            # 2. table prune -- while masked, so no new goal arrives mid-prune
            tables_before = len(ctx.tables)
            kept, dropped = ctx.tables.prune(keep=self.keep_tables, now=ctx.tick)
            for goal in dropped:
                ctx.server.invalidate(goal)
            kept_alive = sum(
                1
                for goal in kept
                if ctx.server.query(goal).status in ("ok", "fail")
            )

            # 3. replay the day's unresolved terms; job 5 promotes what verifies
            promoted, replayed, verified = self._replay(ctx)

            # 4. THE DREAM. The day's material -- text, the feed's association
            # material, and the image references the ODE admitted -- replayed
            # through the DMN with thinking ON, after the consolidation and BEFORE
            # the decay (the slots the dream touches are then ACCESSED, and the
            # decay must see that: a dream is use, not neglect). Its emissions are
            # candidates, and the CEN's reduction is their only door.
            dream = None
            if self.dream is not None:
                dream, dream_rules = self._dream(ctx, promoted)
                promoted.extend(dream_rules)

            # 6. decay + regularisation
            # The clock is the working memory's ACCESS clock (one bump per waking
            # tick, monotone across sessions), not ``ctx.tick``: that one is the
            # day index and restarts every session, so measuring a slot's stamp
            # against it is meaningless after the first cycle -- and with no stamp
            # ever taken it decayed every slot every cycle.
            decayed = ctx.store.decay_unaccessed(
                int(ctx.working_memory.tick), grace=self.decay_grace,
                factor=self.decay_factor,
            )
            regularisation = self._regularise(ctx)

            # 7. h reset + recalibration + epoch bump
            baseline_h = load_baseline(ctx.regulator)
            reset_delta = float(np.linalg.norm(np.asarray(baseline_h, dtype=float) - h_before))
            recalibration = Recalibration.from_session(
                [row.get("load", []) for row in ctx.day if row.get("load")],
                [row.get("g") for row in ctx.day if row.get("g") is not None],
            )
            epoch_after = int(ctx.book.clock.next(f"sleep:{ctx.cycle}"))

        residue_after = int(ctx.working_memory.dynamic_clause_count())
        if residue_after != 0:
            raise SleepError(
                f"the sleep cycle left {residue_after} dynamic clause(s) in the engine: "
                f"permanence must live in the VAE and the baseline file"
            )

        loads = [row.get("load") for row in ctx.day if row.get("load")]
        mean_load = (
            [round(float(v), 9) for v in np.mean(np.asarray(loads, dtype=float), axis=0)]
            if loads
            else [0.5, 0.5, 0.5, 0.5]
        )
        baseline = Baseline(
            version=1,
            cycle=int(ctx.cycle) + 1,
            epoch=epoch_after,
            promoted=tuple(promoted),
            load_baseline=tuple(mean_load),
            recalibration=recalibration,
            vae_slots=int(len(ctx.store)),
            h_baseline=tuple(load_baseline_of(baseline_h)),
        )
        path = write_baseline(ctx.state_dir, baseline)

        return SleepReport(
            cycle=int(ctx.cycle),
            epoch_before=epoch_before,
            epoch_after=epoch_after,
            masked=reported_masked,
            tables_before=tables_before,
            tables_kept=list(kept),
            tables_dropped=list(dropped),
            tables_kept_alive=int(kept_alive),
            replayed=replayed,
            replay_verified=verified,
            promoted=tuple(promoted),
            decayed=len(decayed),
            regularisation=regularisation,
            h_norm_before=round(float(np.linalg.norm(h_before)), 9),
            h_norm_after=round(float(np.linalg.norm(np.asarray(baseline_h, dtype=float))), 9),
            h_reset_delta=round(reset_delta, 9),
            recalibration=recalibration,
            residue_after=residue_after,
            baseline_path=str(path),
            dream=dream,
        )

    # -- pieces ------------------------------------------------------------- #
    def _replay(self, ctx: SleepContext) -> tuple[list[PromotedRule], int, int]:
        """Re-read the day's failed/declined candidates offline, and promote."""

        unresolved = [
            row for row in ctx.day
            if not row.get("ok", False) and row.get("candidate") is not None
        ][: self.replay_limit]
        promoted: list[PromotedRule] = []
        verified = 0
        for row in unresolved:
            candidate = row["candidate"]
            try:
                reduction = ctx.working_memory.reduce(
                    candidate, ctx.backend, candidate_id=f"replay-{row.get('tick', 0)}"
                )
            except Exception:
                # A replay that cannot run is not a promotion and must not become
                # a crash: the day's unresolved terms are hypotheses, not proofs.
                continue
            if reduction.status != "ok" or reduction.goal is None:
                continue
            verified += 1
            goal = self._verifiable(reduction)
            if goal is None or goal in {rule.goal for rule in promoted}:
                continue  # a promoted fact is promoted ONCE: permanence is a set
            support = None
            for term, slot_id in reduction.support.items():
                if term and slot_id:
                    support = term
                    break
            promoted.append(
                PromotedRule(
                    goal=goal,
                    support=support or "translator",
                    epoch=int(reduction.assertion_epochs.get(support, ctx.book.write_epoch))
                    if support
                    else int(ctx.book.write_epoch),
                )
            )
            ctx.tables.promote(goal)
        return promoted, len(unresolved), verified

    # -- the dream ---------------------------------------------------------- #
    def _dream(self, ctx: SleepContext,
               already: Sequence[PromotedRule]) -> tuple[Any, list[PromotedRule]]:
        """Replay the day through the DMN with thinking ON, and verify every dream.

        The order inside one memory is the law of this unit:

        1. RETRIEVE by the memory's own context key, through the waking feed (cosine
           only -- P23's selection ban binds here as it does in the day);
        2. DREAM: the seam emits ONE candidate about this memory;
        3. VERIFY: the working memory reduces it -- assert, tabled solve, retract,
           residue == 0 -- and ONLY a ground goal the engine answered ``ok`` may be
           promoted, through :meth:`_verifiable`, the SAME door the term replay uses.
           A dream that fails is recorded with its reason and dropped: no slot, no
           baseline row, no payload pointer (plan D5);
        4. RECONSOLIDATE what the dream USED with the dream's context, under the R4
           guards -- the richest blend a slot gets, and the one most likely to drift,
           which is why the guards and not a promise decide.

        Nothing here is caught. A reduction that RAISES is not a refused dream, it
        is a broken engine (the residue leak raises inside ``WorkingMemory.reduce``
        and must stop the cycle, not be counted as a dream outcome).

        Returns the report and the rules to promote. The report's ``promoted`` is
        the goal list; the rules carry the epoch and the support.
        """

        from ..dmn.dream import DreamReport, make_dreamer, replay_corpus

        dreamer = self.dreamer if self.dreamer is not None else make_dreamer(self.dream)
        corpus = replay_corpus(ctx.day, limit=int(self.dream.replay_limit))
        feed = ctx.feed
        if feed is None:
            from ..dmn.feed import MemoryFeed

            feed = MemoryFeed(store=ctx.store, k=int(self.dream.k))
        before = dict(getattr(feed, "stats", {}) or {})
        access_tick = int(ctx.working_memory.tick)
        write_epoch = int(ctx.book.write_epoch)

        report = DreamReport(thinking=bool(getattr(dreamer, "thinking", False)),
                             model=str(getattr(dreamer, "model", "")),
                             replayed=len(corpus),
                             images=sum(1 for item in corpus if item.image_id),
                             slots_before=len(ctx.store))
        rules: list[PromotedRule] = []
        promoted_goals: list[str] = []
        refused: list[tuple[int, str]] = []
        asked: list[str] = []
        permanent = {rule.goal for rule in already}
        for item in corpus:
            context = item.context()
            retrieval = feed.retrieve(context) if len(ctx.store) else None
            envelope = dreamer.dream(item, tick=item.tick, epoch=write_epoch,
                                     context=item.association)
            report.emitted += 1
            reduction = ctx.working_memory.reduce(
                envelope.payload, ctx.backend, candidate_id=f"dream-{item.tick}"
            )
            if reduction.goal is not None:
                asked.append(reduction.goal)
            goal = self._verifiable(reduction)
            if goal is None:
                refused.append((item.tick, _dream_refusal(reduction)))
            elif goal in permanent or goal in promoted_goals or \
                    promoted_slot_id(goal) in ctx.store:
                refused.append((item.tick, f"already permanent: {goal}"))
            else:
                support = next((term for term, slot_id in reduction.support.items()
                                if term and slot_id), "")
                rules.append(PromotedRule(
                    goal=goal,
                    support=support or f"dream:{item.tick}",
                    epoch=int(reduction.assertion_epochs.get(support, write_epoch))
                    if support else write_epoch,
                    verified_by="dream",
                ))
                promoted_goals.append(goal)
                permanent.add(goal)
                report.verified += 1
                ctx.tables.promote(goal)
            if retrieval is not None:
                feed.reconsolidate(retrieval, f"{context}\n{envelope.payload.text}",
                                   access_tick, book=ctx.book)

        # THE DREAM LEAVES NO WORKING SET. The subgoals it created are dropped --
        # unless the DAY asked the same goal, which is the day's muscle memory and
        # not the dream's to evict (dropping it would take the measured hit rate
        # with it, and M6 is a waking claim).
        for goal in dict.fromkeys(asked):
            if goal in ctx.tables.last_seen:
                continue
            ctx.server.invalidate(goal)
            report.tables_dropped += 1

        report.promoted = tuple(promoted_goals)
        report.refused = tuple(refused)
        report.slots_after = len(ctx.store)
        report.residue_after = int(ctx.working_memory.dynamic_clause_count())
        after = dict(getattr(feed, "stats", {}) or {})
        report.retrievals = int(after.get("retrievals", 0)) - int(before.get("retrievals", 0))
        report.blends_accepted = int(after.get("blends_accepted", 0)) - int(before.get("blends_accepted", 0))
        report.blends_rate_limited = int(after.get("blends_rate_limited", 0)) - int(before.get("blends_rate_limited", 0))
        report.blends_snr_rejected = int(after.get("blends_snr_rejected", 0)) - int(before.get("blends_snr_rejected", 0))
        diversity_n = int(after.get("diversity_n", 0)) - int(before.get("diversity_n", 0))
        diversity_sum = float(after.get("diversity_sum", 0.0)) - float(before.get("diversity_sum", 0.0))
        report.diversity = round(diversity_sum / diversity_n, 6) if diversity_n else 0.0
        snr_sum = float(after.get("snr_sum", 0.0)) - float(before.get("snr_sum", 0.0))
        report.mean_snr = round(snr_sum / report.blends_accepted, 6) if report.blends_accepted else 0.0
        return report, rules

    @staticmethod
    def _verifiable(reduction: Any) -> Optional[str]:
        """A goal becomes a promoted rule only when it is a GROUND, closed fact.

        A goal with variables is a query, not a fact; promoting it would write a
        question into permanence and every later session would retrieve it as
        knowledge.
        """

        goal = reduction.goal
        if goal is None:
            return None
        if "?" in goal or any(ch.isupper() for ch in goal.split("(")[0]):
            return None
        if not reduction.result or reduction.result.status != "ok":
            return None
        return goal

    def _regularise(self, ctx: SleepContext) -> dict[str, Any]:
        """CPU stub of the LoRA regularisation pass, clearly labelled as a stub.

        What it really does: one proximal weight-decay step on the heads the CPU
        tier owns (the Judge's MLP and the regulator's field), and the L2 norm
        before and after. What it replaces: an L2-SP penalty toward the base
        model's weights, which needs adapters this tier does not have.
        """

        import torch

        norms: dict[str, float] = {}
        with torch.no_grad():
            for name, module in (("judge", getattr(ctx.judge, "net", None)),
                                 ("regulator", getattr(ctx.regulator, "field", None))):
                if module is None:
                    continue
                total = 0.0
                for parameter in module.parameters():
                    total += float(torch.sum(parameter.detach() ** 2))
                    parameter.mul_(1.0 - ctx.regularisation_lr)
                norms[f"{name}_l2"] = round(float(np.sqrt(total)), 9)
        return {
            "kind": "proximal weight decay (CPU stub for LoRA L2-SP)",
            "lr": ctx.regularisation_lr,
            **norms,
            "note": "CPU stub: a real tier regularises pretrained adapters",
        }
