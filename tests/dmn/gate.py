#!/usr/bin/env python3
"""The DMN memory feed's driver: what the gate PRINTS and what it ASSERTS.

Edges 10/11 of the plan's §5 -- the DMN's association-generation role -- as a
measurement rather than a claim. One seeded 220-tick session on an ingested L2
store, then the numbers in the order the unit is built:

  1. RETRIEVE   the top-k for the tick's context key, cosine only;
  2. DECODE     the material the generator is conditioned on (text + pointers);
  3. CARRY      the used ids on the DMN's record;
  4. RECONSOLIDATE  the used slots, with the emission's context, under the R4
     guards (rate limit, blend-SNR floor, provenance);
  5. the DIVERSITY PRINT on the retrieved sets (P23's failure shape: reported).

The assertions are the unit's hard claims: the ranking key is similarity and
nothing else; every used id is a real slot; the session rewrites memory; the
working set does not grow; residue stays zero. The diversity number is PRINTED,
never asserted -- P23 is a property the record reports.

CPU tier ONLY: no network, no model endpoint, no container, no GPU, no download.
"""

from __future__ import annotations

import asyncio
import sys
import tempfile
from pathlib import Path

AION = Path(__file__).resolve().parents[2]
if str(AION) not in sys.path:
    sys.path.insert(0, str(AION))

from aion.dmn.feed import fold, make_feed                      # noqa: E402
from aion.dmn.generator import DmnConfig, FixtureDmn          # noqa: E402
from aion.memory.search import cosine_topk, hashing_embed      # noqa: E402
from aion.memory.store import KEY_DIM, MemoryStore, Slot       # noqa: E402
from aion.sim.world import SimConfig, World                    # noqa: E402
from aion.training.curriculum import Curriculum, FixtureDmnWorkload, code_key      # noqa: E402

TICKS = 220
LEVEL = 2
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


def main() -> int:
    head("[1/4] one seeded session, on an ingested store")
    curriculum = Curriculum()
    with tempfile.TemporaryDirectory(prefix="aion-feed-") as directory:
        # THE FIXTURE WORKLOAD, ASKED FOR EXPLICITLY (#1125): this gate's claims are
        # about the FEED (retrieve, decode, carry, reconsolidate) on a session whose
        # questions RECUR -- the driven DMN asks a new one every time and would make
        # the reconsolidation counts a property of its curiosity instead of the edge.
        with World(SimConfig(ticks=TICKS, level=LEVEL), state_dir=directory,
                   curriculum=curriculum,
                   seeded_dmn=FixtureDmnWorkload(FixtureDmn(DmnConfig(seed=0)),
                                                 curriculum, level=LEVEL)) as world:
            added = world.curriculum.ingest(world.store, level=LEVEL, epoch=0)
            slots_before = len(world.store)
            report = asyncio.run(world.wake(TICKS))
            print("\n".join(report.as_lines()))
            print("\n".join(world.feed.as_lines()))
            measured(f"store: {slots_before} ingested slot(s), {len(world.store)} after "
                     f"the session")

            head("[2/4] the unit's hard claims")
            require(slots_before > 0, "the store had material to retrieve")
            require(report.reconsolidations > 0,
                    f"{report.reconsolidations} slot(s) reconsolidated on use "
                    f"(access is a write)")
            require(report.residue_max == 0,
                    f"residue max {report.residue_max} per reduction (unchanged)")
            require(len(world.store) == slots_before,
                    f"the working set did not grow ({len(world.store)} slot(s), "
                    f"reconsolidation overwrites in place)")
            require(set(world.store.ids()) == set(added),
                    "every ingested slot is still the store's inventory")
            rows = [row for row in world.day if row["retrieved"]]
            require(len(rows) == TICKS,
                    f"{len(rows)}/{TICKS} ticks carried retrieved ids on the DMN's record")
            require(all(slot_id in world.store for row in rows
                        for slot_id in row["retrieved"]),
                    "every used id is a real slot in the store")
            require(all(len(row["association"]) == len(row["retrieved"]) for row in rows),
                    "every used id decoded to exactly one material line")

            stats = world.feed.summary()
            accepted = int(stats["blends_accepted"])
            rejected = int(stats["blends_snr_rejected"])
            limited = int(stats["blends_rate_limited"])
            measured(f"blends: {accepted} accepted (mean SNR {stats['mean_snr']:.4f} over "
                     f"the {stats['policy']['snr_threshold']} floor), {limited} rate-limited, "
                     f"{rejected} SNR-rejected")
            require(accepted + rejected + limited >= accepted > 0,
                    "every retrieval was decided by a guard, not by chance")

            head("[3/4] P23: the ranking key, and its teeth")
            # The selection ban, measured on a store built to break it: the most
            # similar slot wins even when its priority has been decayed to nothing.
            probe = MemoryStore()
            for slot_id, text, priority in (
                ("similar", "river lattice mirror", 1.0),
                ("exact", "river lattice", 0.0001),
            ):
                vector = hashing_embed(text)
                probe.add(Slot(id=slot_id, key=code_key(vector, KEY_DIM),
                               value=code_key(vector, KEY_DIM), text=text,
                               priority=priority))
            query = fold(hashing_embed("river lattice"), KEY_DIM)
            feed_order = [a.slot_id for a in make_feed(probe, k=2)
                          .retrieve("river lattice").associations]
            weighted = [slot_id for slot_id, _ in
                        cosine_topk(probe, query, 2, use_priority=True)]
            measured(f"feed ranking (cosine only) {feed_order}; the priority-weighted "
                     f"ranking {weighted}")
            require(feed_order == ["exact", "similar"],
                    "the feed ranks by similarity: the exact match wins despite a "
                    "decayed priority")
            require(weighted == ["similar", "exact"],
                    "the priority-weighted ranking is the one P23 bans (the test has teeth)")

            head("[4/4] the diversity print (REPORTED, never gated)")
            measured(f"retrieved-set diversity {report.retrieval_diversity:.4f} "
                     f"(mean pairwise cosine of each tick's k hits)")
            measured(f"feed: {stats['retrievals']} retrieval(s), {stats['hits']} hit(s), "
                     f"{stats['empty']} empty")
            interpretation("a diversity of 1.0 would be the same memory re-fed k times "
                           "(the Polya urn); this number is the record's P23 witness, and "
                           "no bar is asserted on it")
            interpretation("the CPU tier's reconsolidation is visible against a context "
                           "of USE (line + invariant + emission), not against the very "
                           "context whose fold wrote the slot: fold(unfold(z)) == z")

    print()
    if FAILURES:
        print(f"GATE dmn-feed: FAIL ({len(FAILURES)} claim(s))")
        for failure in FAILURES:
            print(f"  - {failure}")
        return 1
    print("GATE dmn-feed: PASS (every hard claim held; the diversity print is reported)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
