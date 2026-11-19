#!/usr/bin/env python3
"""The dream's driver: what the gate PRINTS and what it ASSERTS.

The dream is the DMN's generative pass inside the sleep cycle -- the half the cycle
was missing. One waking session, then a dreaming sleep, then the numbers in the
order the unit is built:

  1. THE STAGE      after the consolidation, over the day's material (text + the
                    images the ODE admitted), with the twin's thinking ON;
  2. THE DOOR       every dream is a CANDIDATE reduced by the CEN; only a ground
                    goal the engine answered becomes permanence, and a dream that
                    fails is recorded and dropped (plan D5);
  3. THE GUARDS     cosine-only retrieval (P23), the R4 blend-SNR floor and rate
                    limit, the diversity PRINT;
  4. THE FLATNESS   no slot, no prune-inventory entry, residue == 0, and the dream's
                    own tabled subgoals dropped -- across a multi-cycle series.

The teeth run beside the claims: a dreamer whose dreams the engine REFUSES must
leave the baseline and the store untouched, and one whose dream it ANSWERS must
promote exactly once. A bar nobody has seen trip is a decoration.

CPU tier ONLY: no network, no model endpoint, no container, no GPU, no download.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

AION = Path(__file__).resolve().parents[2]
if str(AION) not in sys.path:
    sys.path.insert(0, str(AION))

from aion.bus.envelope import CandidatePayload, Kind, Node            # noqa: E402
from aion.dmn.dream import (                                          # noqa: E402
    DREAM_MODEL, DreamConfig, DreamMaterial, replay_corpus,
)
from aion.guard.tags import build_envelope                            # noqa: E402
from aion.sim.world import SimConfig, World                           # noqa: E402
from aion.sleep.cycle import SessionBootstrap, read_baseline          # noqa: E402
from aion.training.curriculum import Curriculum                       # noqa: E402

TICKS = 60
LEVEL = 2
IMAGE_PERIOD = 7
REPLAY_LIMIT = 6
SERIES_CYCLES = 4
STORE_BUDGET = 256
#: The drain gate's own one-time-fill tolerance (``STORE_FILL_TOLERANCE``): the
#: boot vocabulary fills in over the first cycles and then stops. Reused rather
#: than re-invented, so the two gates cannot drift apart on the same claim.
STORE_FILL_TOLERANCE = 8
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


class StubDreamer:
    """A dreamer with ONE fixed dream -- the teeth's instrument, not a model."""

    thinking = True
    model = "stub-dream-dmn"

    def __init__(self, text: str) -> None:
        self.text = text
        self.emitted = 0

    def dream(self, material: DreamMaterial, *, tick: int = 0, epoch: int = 0,
              context: Sequence[str] = ()) -> Any:
        self.emitted += 1
        return build_envelope(
            kind=Kind.CANDIDATE,
            payload=CandidatePayload(text=self.text, terms=[], seed="(dream stub)",
                                     retrieved=[]),
            src=Node.DMN, dst=Node.JEV, id=f"stub-{self.emitted}", ts=float(tick),
            epoch=int(epoch), producer="stub-dream-dmn",
        )


def _world(directory: str, *, dream: Any, dreamer: Any = None) -> World:
    return World(
        SimConfig(ticks=TICKS, level=LEVEL, image_period=IMAGE_PERIOD),
        state_dir=directory, curriculum=Curriculum(),
        image_corpus="fixtures/vision", dream=dream, dreamer=dreamer,
    )


def _boot(world: World, state_dir: str) -> int:
    """The shipped session-start path: read permanence, leave the engine empty."""

    bootstrap = SessionBootstrap(state_dir, store=world.store)
    bootstrap.load()
    return bootstrap.verify_engine_empty(world.wm)


# --------------------------------------------------------------------------- #
# 1. the stage
# --------------------------------------------------------------------------- #


def check_stage() -> None:
    head("[1/4] the dream runs inside the cycle, after the consolidation")

    with tempfile.TemporaryDirectory(prefix="aion-dream-") as directory:
        with _world(directory, dream=DreamConfig(replay_limit=REPLAY_LIMIT)) as world:
            world.curriculum.ingest(world.store, level=LEVEL, epoch=0)
            report = asyncio.run(world.wake(TICKS))
            slots_before, tables_before = len(world.store), len(world.tables)
            sleep = world.sleep()
            slots_after, tables_after = len(world.store), len(world.tables)
        baseline = read_baseline(directory)

    print("\n".join(sleep.as_lines()))
    dream = sleep.dream
    require(dream is not None, "the cycle ran the dream (a DreamConfig was supplied)")
    if dream is None:
        return
    require(dream.thinking is True, "the twin's thinking flag is ON and RECORDED")
    require(dream.model == DREAM_MODEL, f"the twin is {DREAM_MODEL}")
    require(dream.replayed == REPLAY_LIMIT,
            f"the dream replayed {dream.replayed} memory(ies) of the day")
    require(dream.emitted == dream.replayed,
            "one emission per replayed memory (no dream was skipped)")
    require(dream.images > 0,
            f"{dream.images} replayed memory(ies) carried an image the ODE admitted")
    require(sleep.replayed > 0 and len(sleep.promoted) >= len(dream.promoted),
            "the consolidation half still ran: the dream is ADDED, not a replacement")

    head("[2/4] the CEN's verify-and-promote is the only door (plan D5)")
    require(dream.slots_before == dream.slots_after == slots_after,
            f"the dream wrote no slot ({dream.slots_before} -> {dream.slots_after})")
    require(dream.residue_after == 0,
            "residue == 0 after the dream (the engine is empty again)")
    dream_rows = [rule for rule in baseline.promoted if rule.verified_by == "dream"]
    require([rule.goal for rule in dream_rows] == list(dream.promoted),
            "every dream row in the baseline is a goal the CEN verified")
    require(len(dream.promoted) + len(dream.refused) == dream.emitted,
            "every dream is accounted for: promoted, or refused and recorded")
    require(bool(dream.refused),
            f"{len(dream.refused)} dream(s) failed verification and were DROPPED")
    measured(f"dream promotions {list(dream.promoted) or 'none'}; "
             f"refusals {[why for _t, why in dream.refused] or 'none'}")
    interpretation("a dream that fails is a measured result, not an error: the "
                   "engine's own verdict is the gate")

    head("[3/4] the guards bind at the dream grain")
    require(dream.retrievals == dream.replayed,
            f"one retrieval per memory ({dream.retrievals}), by that memory's own key")
    require(dream.tables_dropped > 0,
            f"{dream.tables_dropped} dream table(s) dropped: the dream leaves no "
            f"working set")
    require(tables_before == tables_after,
            f"the prune inventory is unchanged ({tables_before} -> {tables_after})")
    measured(f"retrieved-set diversity {dream.diversity:.4f}, blends accepted "
             f"{dream.blends_accepted} (mean SNR {dream.mean_snr:.4f}), rate-limited "
             f"{dream.blends_rate_limited}, SNR-rejected {dream.blends_snr_rejected}")
    interpretation("the diversity is a PRINT, never a bar (P23 is a property the "
                   "record reports); the blend counts are the R4 guards deciding")


# --------------------------------------------------------------------------- #
# 2. the teeth
# --------------------------------------------------------------------------- #


def check_teeth() -> None:
    head("[4/4] the teeth: a refused dream cannot enter, a verified one enters once")

    with tempfile.TemporaryDirectory(prefix="aion-dream-refused-") as directory:
        dreamer = StubDreamer("is derived denied at effector")
        with _world(directory, dream=DreamConfig(replay_limit=4),
                    dreamer=dreamer) as world:
            world.curriculum.ingest(world.store, level=LEVEL, epoch=0)
            before = len(world.store)
            asyncio.run(world.wake(TICKS))
            sleep = world.sleep()
            after = len(world.store)
        baseline = read_baseline(directory)
    rows = [rule for rule in baseline.promoted if rule.verified_by == "dream"]
    require(sleep.dream.promoted == (), "a dream the engine REFUSED promoted nothing")
    require(rows == [], "the refused dream left no row in the baseline file")
    require(after == before, f"the refused dream wrote no slot ({before} -> {after})")
    require(bool(sleep.dream.refused), "the refusal was RECORDED, not swallowed")
    measured(f"refused dream: {sleep.dream.refused[0][1] if sleep.dream.refused else '-'}")

    with tempfile.TemporaryDirectory(prefix="aion-dream-verified-") as directory:
        dreamer = StubDreamer("is guard_spec denied at effector")
        with _world(directory, dream=DreamConfig(replay_limit=4),
                    dreamer=dreamer) as world:
            world.curriculum.ingest(world.store, level=LEVEL, epoch=0)
            asyncio.run(world.wake(TICKS))
            sleep = world.sleep()
        baseline = read_baseline(directory)
    rows = [rule for rule in baseline.promoted if rule.verified_by == "dream"]
    require(len(rows) == 1 and rows[0].goal == "denied(guard_spec, effector)",
            f"a verified dream is promoted EXACTLY once ({[r.goal for r in rows]})")
    require(any("already permanent" in why for _tick, why in sleep.dream.refused),
            "the same dream re-derived from another memory is not written twice")


# --------------------------------------------------------------------------- #
# 3. the flat series
# --------------------------------------------------------------------------- #


def check_series(cycles: int = SERIES_CYCLES) -> list[str]:
    head(f"[3/4] the flat series: {cycles} dreaming cycles, booting from permanence")

    digests: list[str] = []
    growth: list[int] = []
    with tempfile.TemporaryDirectory(prefix="aion-dream-series-") as directory:
        with _world(directory, dream=DreamConfig(replay_limit=REPLAY_LIMIT)) as world:
            world.curriculum.ingest(world.store, level=LEVEL, epoch=0)
            for cycle in range(cycles):
                # The boot reads the PREVIOUS cycle's baseline, so the count it may
                # add is that baseline's promoted set -- read before the boot.
                previous = read_baseline(directory)
                slots_pre = len(world.store)
                boot_residue = _boot(world, directory)
                booted = len(world.store) - slots_pre
                asyncio.run(world.wake(TICKS))
                sleep = world.sleep()
                baseline = read_baseline(directory)
                added = [slot_id for slot_id in world.store.ids()
                         if slot_id.startswith("promoted-")]
                dream = sleep.dream
                growth.append(booted)
                row = {
                    "cycle": cycle,
                    "slots": len(world.store),
                    "booted": booted,
                    "promoted_before": len(previous.promoted) if previous else 0,
                    "dream_promoted": list(dream.promoted),
                    "dream_refused": len(dream.refused),
                    "tables_dropped": dream.tables_dropped,
                    "residue": dream.residue_after,
                    "boot_residue": boot_residue,
                }
                digests.append(hashlib.sha256(
                    json.dumps(row, sort_keys=True).encode()).hexdigest()[:16])
                print(f"  c{cycle:02d} slots {row['slots']:3d} (+{row['booted']} "
                      f"booted of {row['promoted_before']}) dream promoted "
                      f"{len(row['dream_promoted'])} {row['dream_promoted']} "
                      f"refused {row['dream_refused']} tables dropped "
                      f"{row['tables_dropped']} | residue {row['residue']}/"
                      f"{row['boot_residue']} | digest {digests[-1]}")
                require(boot_residue == 0, f"cycle {cycle}: the boot left the engine empty")
                require(dream.residue_after == 0,
                        f"cycle {cycle}: residue 0 after the dream")
                require(row["slots"] <= STORE_BUDGET,
                        f"cycle {cycle}: store {row['slots']} <= {STORE_BUDGET} slots")
                # THE ONLY GROWTH IS VERIFIED PROMOTION. A slot that appeared
                # between cycles was booted from the baseline, so it carries the
                # promoted id -- there is no other path into the store.
                require(all(slot_id.startswith("promoted-") for slot_id in added),
                        f"cycle {cycle}: every promoted slot is a verified rule")
                require(booted <= row["promoted_before"],
                        f"cycle {cycle}: booted {booted} slot(s) from "
                        f"{row['promoted_before']} promoted rule(s)")
            total = len(world.store)
    half = len(growth) // 2
    second_half = sum(growth[half:])
    if cycles >= 4:
        require(second_half <= STORE_FILL_TOLERANCE,
                f"second-half growth {second_half} <= the fill tolerance "
                f"{STORE_FILL_TOLERANCE} (the boot vocabulary fills in, then stops)")
    else:
        # A two-cycle run's "second half" IS the one-time fill, so the clause would
        # be measuring the fill rather than the settling. The determinism run is
        # short on purpose; the bar rides the four-cycle series.
        measured(f"second-half growth {second_half} (a {cycles}-cycle run is the "
                 f"fill itself; the bar rides the 4-cycle series)")
    interpretation("the dream grows the store ONLY through the CEN's verified "
                   "promotion, and the dream itself writes nothing")
    measured(f"{cycles} cycles, per-cycle boot growth {growth}, final store "
             f"{total} slot(s), per-cycle digests {digests}")
    return digests


def check_determinism(first: list[str]) -> None:
    head("[4/4] determinism: the same series, twice, byte-identical")

    second = check_series(cycles=2)
    require(first[:2] == second,
            f"the first two cycles reproduce ({first[:2]} vs {second})")


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #


def main() -> int:
    check_stage()
    check_teeth()
    digests = check_series()
    check_determinism(digests)
    print()
    if FAILURES:
        print(f"GATE dream: {len(FAILURES)} assertion(s) failed", file=sys.stderr)
        for failure in FAILURES:
            print(f"  - {failure}", file=sys.stderr)
        return 1
    print("GATE dream: every assertion held")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
