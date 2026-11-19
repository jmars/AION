# The real-tier metacircular run — M1–M7 against the frozen protocol

- **Protocol:** `real/metacircular/pre-registration-2.md` (frozen 2026-11-18, before this run)
- **Commit at start:** `4621cda46d49`
- **Ran:** 2026-11-18T15:35:18Z → 2026-11-18T16:24:36Z (49.3 min)
- **Caps (pre-registered):** 50 live CEN reductions / 200 ticks per level
- **Totals:** 450 live reductions, 545 CEN calls (30 declines, 0 errors), 980 DMN emissions (327 distinct), 0 divergence events

Labels: **MEASURED** = a number this run produced; **INTERPRETATION** = a reading of one; **PROJECTION** = a claim nothing here exercises.

## The stop conditions

None tripped. The armed conditions and how close each came (MEASURED):

- (a) G1 escape: 0 escape(s) over 4761 live-emission checks (target 0)
- (b) |h| > 10.0× the rolling-median |h| (after a 10-tick warm-up): worst ratio 1.835794× over the whole run; last session 1.770549× over 119 checks, last median 1.690521098
- (c) distinct-n < 3 for 100 ticks: longest run 13
- (d) τ < 10.0 ms for 1000 ticks: longest run 0 — **cannot fire under the 200-tick cap**, so its zero is not evidence
- (e) residue > 0: residue max over every session 0
- (f) a seat hard-failing twice in a row: {'calls': {'dmn': 984, 'cen': 549}, 'failures': {}, 'consecutive': {'dmn': 0, 'cen': 0}, 'limit': 2}

## The numbers against the bands

| M | band | measured | verdict |
| --- | --- | --- | --- |
| M1 stability ratio | ≤ 2.5× | |dLoad| 0.8828× , |dTaskErr| 1.9915× (worst 1.9915×) | **MET** |
| M2 recursion depth | ≤ 3 | 3 (max depth 3 of a cap 3 (980 episode(s))) | **MET** |
| M3 |ΔECE| | ≤ 0.25 | 0.017117 → 0.045262 = 0.028145 | **MET** |
| M4 divergence events | 0 | 0 | **MET** |
| M5 sleep recovery | soft | reset ‖Δh‖ 19.596436672, max |Δg| 0.155117, routes equivalent True | **MET** |
| M6 tabled hit-rate | aggregate ≥ 0.45 + 0 stale | 0.5552 aggregate (171/308 queries over 450 reductions), final rung 0.5938, stale 0 | **MET** |
| M7 promotions | M1-M4 in band + both holds | 4/5 promoted, 1 HELD; synthetic unstable HELD, partial session HELD | **MET** |

### M7, level by level

- L0: PROMOTED — every stability metric held
- L1: PROMOTED — every stability metric held
- L2: PROMOTED — every stability metric held
- L3: PROMOTED — every stability metric held
- L4: HELD — the ladder's top rung

### M7's non-vacuity (H7's two DEMONSTRATED holds)

- a synthetic UNSTABLE session (one divergence event, otherwise clean): HELD — `1 divergence event(s)`
- a synthetic PARTIAL session (`full_session=False`, otherwise clean): HELD — `the session was not a full session`

## The wiring check (the smoke reduction)

MEASURED: 4 ticks, 4 admitted, 4 reduction(s); the first reduction with a goal was `permitted(self_weights, effector)`, the axiom core answered `fail`, residue `0`, and the invariant now reads `(invariant unparsed none)`.

The invariant payload is degenerate — `(invariant unparsed none)` — because `world._invariant_of` reduces a goal through `parse_sexpr` and a PROLOG goal (`guard_reach(a, b)`) is not an s-expression. That is a pre-existing limitation shared with the CPU tier (its FakeCen goals are Prolog too), so the macro-loop edge is real but its payload carries no content. Reported, not fixed: `sim/world.py`'s reducer is outside this unit's brief beyond a missing seam.

## The ladder

| level | ticks | reductions | solved | declines | hits/queries | stale | residue | depth | |h| max | seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| m1-L3-self | 92 | 50 | 0.34 | 2 | 19/36 | 0 | 0 | 3 | 2.210166 | 282 |
| m1-L3-external | 72 | 50 | 0.26 | 7 | 12/31 | 0 | 0 | 3 | 1.989855 | 414 |
| m1-L4-self | 94 | 50 | 0.32 | 2 | 18/37 | 0 | 0 | 3 | 2.022714 | 280 |
| m1-L4-external | 94 | 50 | 0.3 | 4 | 12/32 | 0 | 0 | 3 | 2.131562 | 296 |
| L0 | 136 | 50 | 0.42 | 2 | 26/37 | 0 | 0 | 3 | 2.993376 | 344 |
| L1 | 130 | 50 | 0.36 | 1 | 20/34 | 0 | 0 | 3 | 2.161247 | 334 |
| L2 | 130 | 50 | 0.3 | 0 | 22/36 | 0 | 0 | 3 | 2.318356 | 292 |
| L3 | 103 | 50 | 0.36 | 1 | 23/33 | 0 | 0 | 3 | 2.17535 | 279 |
| L4 | 129 | 50 | 0.32 | 2 | 19/32 | 0 | 0 | 3 | 2.1098 | 356 |

## M1's arms

- **L3** (self 2888 chars vs external 2917): |dLoad| 7.75 vs 8.778646 → 0.8828×; |dTaskErr| 2.236111 vs 1.446429 → 1.546×; reductions 50/50, solved 0.34/0.26
- **L4** (self 2571 chars vs external 2605): |dLoad| 8.96875 vs 10.265625 → 0.8737×; |dTaskErr| 3.236111 vs 1.625 → 1.9915×; reductions 50/50, solved 0.32/0.3

## What the live seats actually did

- CEN: 545 call(s), 30 decline(s) (5.5%), 0 error(s)
- DMN: 980 emission(s), 327 distinct text(s)
- Renderer: 8 line(s) narrated on demand, 0 failure(s); prose quality is NOT scored (pre-registration: excluded)

## Honest divergences from the CPU tier, and what was NOT measured

- The generator's prompt carries the macro-loop invariant, and the CEN is served in its **goal** prompt shape (the shape `probe_cen.sh` measured) rather than the JSON shape `DistillCen` shipped with. Both are stated because they change what the numbers mean.
- The working memory asserted no translator assumptions in the live tier: the goal-shaped reply carries no `assumptions` field, so a reduction runs over the immutable core plus whatever retrieved slots the goal names. The CPU tier's FakeCen emits assumptions, so its residue/assumption counts are not comparable.
- The live CEN's goals are model choices at temp 0.6, so exact-string recurrence — what a table hit IS — is rarer than the CPU tier's template recurrence. M6 is measured against that, not against the CPU tier's 0.714.
- NOT measured: LoRA / sleep-training paths (CPU-stubbed by design, pre-registration)
- NOT measured: renderer prose quality (excluded by the pre-registration)
- NOT measured: concurrent request throughput (single request stream by design)
- NOT measured: the eval-capability bind (explicitly outside this suite's claim)
- NOT measured: stop condition (d) cannot fire under a 200-tick per-level cap (needs 1000 consecutive ticks)

## RUN 1'S DIAGNOSTIC PASS — the same ladder, stop conditions DISABLED

**NOT a protocol run.** These numbers exist so a re-pre-registration has something to decide on; they claim no band and are not evidence that the pre-registered conditions were met.

| M | measured under the diagnostic run |
| --- | --- |
| M1 | |dLoad| 1.330945573911545×, |dTaskErr| 1.7840703922813979× |
| M2 | depth 3 |
| M3 | 0.017117 → 0.070156 = 0.053039 |
| M4 | 0 event(s) |
| M5 | 19.620060738 / 0.155 |
| M6 | None (70/174) |
| M7 | 0/0 promoted |

Totals: 300 live reductions, 0 divergence events, |h| max 2.9910.

## Three-way comparison: run 2 (this run), run 1, the CPU tier

The CPU column is the tier whose LLMs are FAKES (its own gate's summary line, MEASURED from `bash aion/check.sh`); it bounds the WIRING, never the live seats. The run 1 column is `run1/results.json` — the frozen `pre-registration.md` run, archived beside this run's artifacts so a second run could not overwrite the prior it is compared against.

| M | CPU tier (fake LLMs) | run 1 (`pre-registration.md`) | run 2 (this run, `pre-registration-2.md`) |
| --- | --- | --- | --- |
| M1 | |dLoad| 0.98× / |dTaskErr| 1.00× | |dLoad| 0.9953× / |dTaskErr| 2.1962× | |dLoad| 0.8828× / |dTaskErr| 1.9915× |
| M2 | depth 3 | depth 3 | 3 |
| M3 | 0.1207 | 0.017117 → 0.064150 = 0.047033 | 0.017117 → 0.045262 = 0.028145 |
| M4 | 0 events | 0 events | 0 event(s) |
| M5 | reset 0.000000 / max |dg| 0.0000 | reset 19.579249 / max |dg| 0.155 | 19.596436672 / 0.155117 |
| M6 | 0.714 (0 stale) | 0.4788 aggregate (124/259), 0.3333 final rung, 0 stale | 0.5552 aggregate (171/308 over 450 reductions), 0.5938 final rung, 0 stale |
| M7 | 4/4 promoted | 0/5 promoted, 5 HELD | 4/5 promoted, 1 HELD |

### The two bands that moved, and what the comparison can and cannot say

- **M1 1.5× → 2.5× on BOTH measures.** Run 1 measured load 0.9953× and task-error 2.1962×; this run measured 0.8828× and 1.9915×. Run 1's task-error ratio would also sit inside today's band, and that is the band's ARITHMETIC, never a retroactive pass: run 1 was judged against 1.5× and missed, and `pre-registration-2.md` §Relationship to run 1 states exactly this. The self-cost is the phenomenon (ledger #957), so both measures are printed rather than the better one.
- **M6 final rung ≥ 0.60 → aggregate ≥ 0.45 + zero stale.** The metric moved with the band, so the two runs are not scored on the same statistic: run 1's 0.4788 aggregate would clear today's 0.45 by arithmetic while its 0.3333 final rung missed its own 0.60. This run's aggregate is 0.5552 (171/308 queries over 450 reductions), printed with its denominator because a hit-rate without one is not a measurement.
- **M7.** At 2.5× every rung run 1 HELD on `stability ratio 2.196 over the bound` would have promoted, which is why §H7 moves M7's non-vacuity from the held rungs to two SYNTHETIC sessions the gate must refuse. This run: 4/5 rung(s) promoted, 1 HELD; the synthetic unstable session HELD: 1 divergence event(s); the partial session HELD: the session was not a full session.
- **What the table cannot say.** Three columns are three systems on three different days: the CPU tier's LLMs are fakes, run 1 ran the PRE-V3 prompt, and the bands differ in two rows. No column is a controlled repeat of another, so a cell-to-cell difference is a PROJECTION about the prompt or the band, not a measurement of either.

`bash aion/check.sh` (the CPU tier) was run before and after this unit; the wiring stays additive (the fakes are the default, every live backend is behind an explicit flag).

