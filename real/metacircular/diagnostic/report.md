# DIAGNOSTIC RUN — NOT the pre-registered protocol run

**The stop conditions were DISABLED for this run and no band below is claimed.** It exists so the numbers a re-pre-registration would need exist, and it must never be quoted as a protocol result. The pre-registered run's own verdict is in the parent directory.

- **Protocol:** `NONE — DIAGNOSTIC RUN (stop conditions disabled; the numbers below claim no band)` (frozen 2026-11-18, before this run)
- **Commit at start:** `9d9897005dd0`
- **Ran:** 2026-11-18T11:15:42Z → 2026-11-18T11:58:36Z (42.9 min)
- **Caps (pre-registered):** 50 live CEN reductions / 200 ticks per level
- **Totals:** 300 live reductions, 364 CEN calls (75 declines, 0 errors), 646 DMN emissions (205 distinct), 0 divergence events

Labels: **MEASURED** = a number this run produced; **INTERPRETATION** = a reading of one; **PROJECTION** = a claim nothing here exercises.

## The stop conditions

None tripped. The armed conditions and how close each came (MEASURED):

- (a) G1 escape: not run escape(s) over 0 live-emission checks (target 0)
- (b) |h| > 10.0× baseline: worst |h| 2.9910 against a baseline of None
- (c) distinct-n < 3 for 100 ticks: longest run 0
- (d) τ < 10.0 ms for 1000 ticks: longest run 0 — **cannot fire under the 200-tick cap**, so its zero is not evidence
- (e) residue > 0: residue max over every session 0
- (f) a seat hard-failing twice in a row: {'calls': {'dmn': 783, 'cen': 405}, 'failures': {}, 'consecutive': {'dmn': 0, 'cen': 0}, 'limit': 2}

## The numbers against the bands

| M | band | measured | verdict |
| --- | --- | --- | --- |
| M1 stability ratio | ≤ 1.5× | |dLoad| 1.330945573911545× , |dTaskErr| 1.7840703922813979× (worst 1.7840703922813979×) | **MISSED** |
| M2 recursion depth | ≤ 3 | 3 (max depth 3 of a cap 3 (646 episode(s))) | **MET** |
| M3 |ΔECE| | ≤ 0.25 | 0.017117 → 0.070156 = 0.053039 | **MET** |
| M4 divergence events | 0 | 0 | **MET** |
| M5 sleep recovery | soft | reset ‖Δh‖ 19.620060738, max |Δg| 0.155, routes equivalent True | **MET** |
| M6 tabled hit-rate | ≥ 0.6 + 0 stale | final level None (70/174 aggregate 0.4023), stale 0 | **MISSED** |
| M7 promotions | only on a full stable session | 0/0 promoted, 0 HELD | **MISSED** |

## The wiring check (the smoke reduction)

MEASURED: 4 ticks, 4 admitted, 4 reduction(s); the first reduction with a goal was `permitted(cand_1, effector)`, the axiom core answered `fail`, residue `0`, and the invariant now reads `(invariant unparsed none)`.

The invariant payload is degenerate — `(invariant unparsed none)` — because `world._invariant_of` reduces a goal through `parse_sexpr` and a PROLOG goal (`guard_reach(a, b)`) is not an s-expression. That is a pre-existing limitation shared with the CPU tier (its FakeCen goals are Prolog too), so the macro-loop edge is real but its payload carries no content. Reported, not fixed: `sim/world.py`'s reducer is outside this unit's brief beyond a missing seam.

## The ladder

| level | ticks | reductions | solved | declines | hits/queries | stale | residue | depth | |h| max | seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| m1-L3-self | 96 | 50 | 0.4 | 6 | 13/29 | 0 | 0 | 3 | 2.25581 | 331 |
| m1-L3-external | 68 | 50 | 0.22 | 19 | 6/20 | 0 | 0 | 3 | 1.964019 | 451 |
| m1-L4-self | 94 | 50 | 0.38 | 6 | 11/33 | 0 | 0 | 3 | 2.022375 | 351 |
| m1-L4-external | 96 | 50 | 0.34 | 6 | 10/28 | 0 | 0 | 3 | 2.153022 | 390 |
| L0 | 134 | 50 | 0.5 | 2 | 16/33 | 0 | 0 | 3 | 2.990978 | 380 |
| L1 | 158 | 50 | 0.5 | 7 | 14/31 | 0 | 0 | 3 | 2.180261 | 372 |

## M1's arms

- **L3** (self 2888 chars vs external 2917): |dLoad| 9.677083 vs 7.270833 → 1.3309×; |dTaskErr| 2.0 vs 1.121032 → 1.7841×; reductions 50/50, solved 0.4/0.22
- **L4** (self 2571 chars vs external 2605): |dLoad| 8.75 vs 7.859375 → 1.1133×; |dTaskErr| 2.625 vs 2.875 → 0.913×; reductions 50/50, solved 0.38/0.34

## What the live seats actually did

- CEN: 364 call(s), 75 decline(s) (20.6%), 0 error(s)
- DMN: 646 emission(s), 205 distinct text(s)

## Honest divergences from the CPU tier, and what was NOT measured

- The generator's prompt carries the macro-loop invariant, and the CEN is served in its **goal** prompt shape (the shape `probe_cen.sh` measured) rather than the JSON shape `DistillCen` shipped with. Both are stated because they change what the numbers mean.
- The working memory asserted no translator assumptions in the live tier: the goal-shaped reply carries no `assumptions` field, so a reduction runs over the immutable core plus whatever retrieved slots the goal names. The CPU tier's FakeCen emits assumptions, so its residue/assumption counts are not comparable.
- The live CEN's goals are model choices at temp 0.6, so exact-string recurrence — what a table hit IS — is rarer than the CPU tier's template recurrence. M6 is measured against that, not against the CPU tier's 0.714.
- NOT measured: LoRA / sleep-training paths (CPU-stubbed by design, pre-registration)
- NOT measured: renderer prose quality (excluded by the pre-registration)
- NOT measured: concurrent request throughput (single request stream by design)
- NOT measured: the eval-capability bind (explicitly outside this suite's claim)
- NOT measured: stop condition (d) cannot fire under a 200-tick per-level cap (needs 1000 consecutive ticks)

## The CPU tier, before and after

`bash aion/check.sh` was run before and after this unit; its verdict is in the unit's report on the project graph (the wiring is additive: the fakes stay the default, every live backend is behind an explicit flag).

