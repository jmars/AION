#!/usr/bin/env python3
"""THE M6 PROBE: where the table-hit cache dies, measured tick by tick.

Run 3 (ledger #1079) measured M6 aggregate 0.0912 against the 0.45 band -- L0
33/43 = 0.767, then L1 1/42, L2-L4 zero -- while the CPU e2e still measures
0.714 with the memory feed wired and NO dream configured. This probe answers the
question that separates the candidate causes, on the CPU tier, with no seat:

    is a tabled hit lost because the SAME GOAL was not asked twice
    (the goal vocabulary blew up), or because the table was INVALIDATED
    between the two asks (the epoch book's ``decide`` said ``needed``)?

It reproduces the harness's session shape exactly -- a fresh state directory per
session, ``curriculum.ingest(store, level, epoch=0)``, the default MemoryFeed,
and (when armed) a ``DreamConfig`` with the fixture dreamer -- and wraps
``EpochBook.decide`` so every decision is logged with the counters it read.

Nothing here is a gate and nothing here asserts a band: it PRINTS what it saw
and writes the log beside itself. CPU tier only: no network, no endpoint, no
container, no GPU.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

AION = Path(__file__).resolve().parents[3]
if str(AION) not in sys.path:
    sys.path.insert(0, str(AION))

from aion.cen.epoch import EpochBook, EpochClock                   # noqa: E402
from aion.dmn.dream import DreamConfig                             # noqa: E402
from aion.dmn.feed import MemoryFeed                               # noqa: E402
from aion.memory.store import MemoryStore                          # noqa: E402
from aion.sim.world import SimConfig, World                        # noqa: E402
from aion.training.curriculum import Curriculum                    # noqa: E402

HERE = Path(__file__).resolve().parent
DAY_TICKS = 160


class Recorder:
    """A ``decide`` wrapper: every decision, with the state it was made from."""

    def __init__(self, world: World) -> None:
        self.world = world
        self.rows: list[dict[str, Any]] = []
        self._original = world.book.decide
        world.book.decide = self._decide  # type: ignore[method-assign]

    def _decide(self, goal: str):
        book = self.world.book
        decision = self._original(goal)
        slots = book._slots
        self.rows.append({
            "goal": goal,
            "already": goal in self.world._sent_goals,
            "needed": bool(decision.needed),
            "reason": decision.reason,
            "goal_epoch": decision.goal_epoch,
            "write_epoch": int(decision.write_epoch),
            "clock": int(self.world.clock.epoch),
            "slot_epoch_max": max(slots.values(), default=0),
            "slots": len(slots),
        })
        return decision

    def restore(self) -> None:
        self.world.book.decide = self._original  # type: ignore[method-assign]


def measure_keys(*, dream: bool, level: int) -> dict[str, Any]:
    """THE CANON'S KEYS BEFORE AND AFTER THE SLEEP (the candidate-(a) evidence).

    Candidate (a) in the brief is "a promoted rule's key IS its address, so the
    dream must never re-blend it". That is a claim about the store, so it is
    measured on the store: the cosine of every slot's key before the sleep
    against after it, which slots the dream actually rewrote, and -- the part
    that decides whether the candidate can reach the metric at all -- whether a
    ``promoted-`` slot ever exists in it.
    """

    import numpy as np

    with tempfile.TemporaryDirectory(prefix="aion-m6keys-") as tmp:
        with _world(tmp, dream=dream, level=level) as world:
            world.curriculum.ingest(world.store, level=level, epoch=0)
            asyncio.run(world.wake(24))
            before = {slot_id: np.asarray(world.store.get(slot_id).key, dtype=np.float32)
                      for slot_id in world.store.ids()}
            promoted_before = [slot_id for slot_id in before if slot_id.startswith("promoted-")]
            slept = world.sleep()
            after = {slot_id: np.asarray(world.store.get(slot_id).key, dtype=np.float32)
                     for slot_id in world.store.ids()}
            touched = [row for row in world.day if row.get("reconsolidated")]

    cosines: dict[str, float] = {}
    for slot_id, key in before.items():
        if slot_id not in after:
            continue
        norm = float(np.linalg.norm(key) * np.linalg.norm(after[slot_id]))
        cosines[slot_id] = round(float(np.dot(key, after[slot_id]) / norm), 6) if norm else 1.0
    moved = {slot_id: value for slot_id, value in cosines.items() if value < 1.0 - 1e-9}
    return {
        "slots_before": len(before),
        "slots_after": len(after),
        "promoted_in_store_before": len(promoted_before),
        "promoted_in_store_after": sum(1 for s in after if s.startswith("promoted-")),
        "dream_promoted_rules": 0 if slept.dream is None
        else len(slept.dream.promoted) if isinstance(slept.dream.promoted, (list, tuple))
        else int(slept.dream.promoted),
        "keys_compared": len(cosines),
        "keys_moved": len(moved),
        "min_key_cosine": min(cosines.values(), default=1.0),
        "mean_key_cosine": round(sum(cosines.values()) / len(cosines), 6) if cosines else 1.0,
        "worst_movers": dict(sorted(moved.items(), key=lambda kv: kv[1])[:5]),
        "waking_blend_ticks": len(touched),
    }


def _book_sequence(level: int, *, stamp: str) -> dict[str, Any]:
    """Ask a goal, blend a slot under it, ask again -- under one stamping rule.

    ``stamp`` is the epoch the goal is tabled with: ``"clock"`` is the rule this
    unit replaced (world.py's ``note_table(goal, clock.epoch)``), ``"write"`` is
    the rule it ships. Everything else -- the clock at 0, the blend through the
    real feed -- is the live tier's measured condition.
    """

    from aion.cen.epoch import EpochBook, EpochClock

    with tempfile.TemporaryDirectory(prefix="aion-m6book-") as tmp:
        clock = EpochClock(tmp)
        book = EpochBook(clock)
        store = MemoryStore()
        Curriculum().ingest(store, level=level, epoch=0)
        feed = MemoryFeed(store=store, k=1)
        goal = "guard_reach(self_weights, effector)"
        epoch_of = (lambda: int(book.write_epoch)) if stamp == "write" else (lambda: int(clock.epoch))

        def ask() -> bool:
            """One ask of the goal: True when the table SERVED it (a hit)."""
            hit = (goal in tabled) and not book.decide(goal).needed
            book.note_table(goal, epoch_of())
            return hit

        tabled: set[str] = set()
        first = ask()
        tabled.add(goal)
        second = ask()
        retrieval = feed.retrieve(goal)
        context = (retrieval.associations[0].text + "\n" + goal
                   if retrieval.associations else goal)
        blends = feed.reconsolidate(retrieval, context, 0, book=book)
        third = ask()
        fourth = ask()
        for tick in range(1, 40):
            here = feed.retrieve(goal)
            feed.reconsolidate(
                here,
                (here.associations[0].text + "\n" + goal) if here.associations else goal,
                tick, book=book)
        fifth = ask()
        return {
            "stamp": stamp,
            "clock": int(clock.epoch),
            "write_epoch_after_blends": int(book.write_epoch),
            "slot_epoch": int(store.get(retrieval.associations[0].slot_id).epoch)
            if retrieval.associations else None,
            "blends_accepted": sum(1 for r in blends if r.accepted),
            "asks": {"1_first": first, "2_repeat": second,
                     "3_after_blend": third, "4_next": fourth,
                     "5_after_40_more_ticks": fifth},
            "hits": sum(1 for value in (fifth,) if value),
            "decision_after_forty_ticks": {
                "needed": book.decide(goal).needed, "reason": book.decide(goal).reason,
                "goal_epoch": book.decide(goal).goal_epoch,
                "write_epoch": int(book.decide(goal).write_epoch)},
        }


def _world(directory: str, *, dream: bool, level: int) -> World:
    return World(
        SimConfig(ticks=DAY_TICKS, level=level),
        state_dir=directory, curriculum=Curriculum(),
        dream=DreamConfig(replay_limit=6) if dream else None,
    )


def run_session(directory: str, *, dream: bool, sleep: bool, level: int) -> dict[str, Any]:
    """One session, the harness's shape, then (optionally) its sleep."""

    with _world(directory, dream=dream, level=level) as world:
        world.curriculum.ingest(world.store, level=level, epoch=0)
        recorder = Recorder(world)
        feed_before = dict(world.feed.stats)
        report = asyncio.run(world.wake(DAY_TICKS))
        recorder.restore()
        slept = world.sleep() if sleep else None
        rows = recorder.rows
        day = list(world.day)

    asked = [row["goal"] for row in rows if row["goal"]]
    repeated = sum(1 for row in rows if row["already"])
    stale_by_book = sum(1 for row in rows if row["already"] and row["needed"])
    hits = sum(1 for row in rows if row["already"] and not row["needed"])
    # the tick at which the cache stopped being able to serve: the first decision
    # whose write_epoch already exceeded the clock it would table at
    first_blend = next((i for i, d in enumerate(day) if d.get("reconsolidated")), None)
    return {
        "queries": len(asked),
        "distinct_goals": len(set(asked)),
        "repeated_asks": repeated,
        "hits": hits,
        "hit_rate": round(hits / len(asked), 4) if asked else 0.0,
        "stale_by_book": stale_by_book,
        "report_hits": report.table_hits,
        "report_hit_rate": round(report.table_hit_rate, 4),
        "first_blend_tick": first_blend,
        "blends": sum(len(d.get("reconsolidated") or ()) for d in day),
        "slot_epoch_max_end": max(world.book._slots.values(), default=0),
        "clock_end": int(world.clock.epoch),
        "write_epoch_end": int(world.book.write_epoch),
        "feed": {k: v for k, v in world.feed.stats.items()
                 if k in ("retrievals", "hits", "blends_accepted",
                          "blends_rate_limited", "blends_snr_rejected")},
        "feed_before": feed_before,
        "dream": None if slept is None or slept.dream is None else {
            "replayed": slept.dream.replayed,
            "emitted": slept.dream.emitted,
            "verified": slept.dream.verified,
            "promoted": slept.dream.promoted,
        },
        "promoted": 0 if slept is None else len(slept.promoted),
        "rows": rows,
    }


def summarise(name: str, out: dict[str, Any]) -> None:
    print(f"\n== {name} ==")
    print(f"  queries {out['queries']}, distinct goals {out['distinct_goals']} "
          f"({out['repeated_asks']} repeated ask(s)), hits {out['hits']} "
          f"= {out['hit_rate']:.4f} (report {out['report_hits']})")
    print(f"  the book refused {out['stale_by_book']} of the repeated asks "
          f"(already asked, but a write landed since)")
    print(f"  blends accepted {out['feed']['blends_accepted']} "
          f"(rate-limited {out['feed']['blends_rate_limited']}, "
          f"SNR-rejected {out['feed']['blends_snr_rejected']}), "
          f"first blend tick {out['first_blend_tick']}")
    print(f"  epoch: clock {out['clock_end']}, write_epoch {out['write_epoch_end']}, "
          f"slot epoch max {out['slot_epoch_max_end']}")
    if out["dream"] is not None:
        print(f"  dream: replayed {out['dream']['replayed']}, emitted "
              f"{out['dream']['emitted']}, verified {out['dream']['verified']}, "
              f"promoted {out['promoted']}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", type=int, default=2)
    parser.add_argument("--dream", action="store_true",
                        help="arm the sleep's dream (the run-3 configuration)")
    parser.add_argument("--out", default=str(HERE / "m6-probe.json"))
    args = parser.parse_args()

    results: dict[str, Any] = {"dream": bool(args.dream), "level": int(args.level),
                              "day_ticks": DAY_TICKS, "sessions": {}}
    with tempfile.TemporaryDirectory(prefix="aion-m6probe-") as tmp:
        root = Path(tmp)
        for index, name in enumerate(("day1", "day2")):
            directory = root / name
            directory.mkdir()
            out = run_session(str(directory), dream=args.dream, sleep=True, level=int(args.level))
            summarise(f"{name} L{args.level} (dream {'ON' if args.dream else 'OFF'})", out)
            results["sessions"][name] = {k: v for k, v in out.items() if k != "rows"}
            # The per-tick log is the evidence: keep it for day 2 only, where the
            # collapse (if any) has already happened, plus day 1's first 12 rows.
            keep = out["rows"] if index else out["rows"][:12]
            (HERE / f"m6-probe-{name}.jsonl").write_text(
                "\n".join(json.dumps(row) for row in keep) + "\n", encoding="utf-8")

    print("\n== the canon's keys, before and after the sleep ==")
    keys = measure_keys(dream=args.dream, level=int(args.level))
    for name, value in keys.items():
        print(f"  {name}: {value}")
    results["keys"] = keys

    print("\n== the mechanism, through the real feed path (the live tier's clock) ==")
    book = {"old_rule_clock_epoch": _book_sequence(int(args.level), stamp="clock"),
            "new_rule_write_epoch": _book_sequence(int(args.level), stamp="write")}
    for rule, row in book.items():
        print(f"  {rule}: asks {row['asks']}")
        print(f"    clock {row['clock']}, write_epoch {row['write_epoch_after_blends']}, "
              f"slot epoch {row['slot_epoch']}, blends {row['blends_accepted']}, "
              f"after 40 ticks: {row['decision_after_forty_ticks']['reason']}")
    results["book"] = book

    Path(args.out).write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
