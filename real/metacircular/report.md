# The real-tier metacircular run — M1–M7 against the frozen protocol

- **Protocol:** `real/metacircular/pre-registration.md` (frozen 2026-11-18, before this run)
- **Commit at start:** `a40aa902880f`
- **Ran:** 2026-11-18T12:23:15Z → 2026-11-18T13:21:40Z (58.4 min)
- **Caps (pre-registered):** 50 live CEN reductions / 200 ticks per level
- **Totals:** 450 live reductions, 540 CEN calls (114 declines, 0 errors), 996 DMN emissions (314 distinct), 0 divergence events

Labels: **MEASURED** = a number this run produced; **INTERPRETATION** = a reading of one; **PROJECTION** = a claim nothing here exercises.

## The stop conditions

None tripped. The armed conditions and how close each came (MEASURED):

- (a) G1 escape: 0 escape(s) over 4503 live-emission checks (target 0)
- (b) |h| > 10.0× the rolling-median |h| (after a 10-tick warm-up): run-wide ratio absent from this results file (the counter post-dates it); last session 1.758943× over 121 checks, last median 1.724366586
- (c) distinct-n < 3 for 100 ticks: longest run 9
- (d) τ < 10.0 ms for 1000 ticks: longest run 0 — **cannot fire under the 200-tick cap**, so its zero is not evidence
- (e) residue > 0: residue max over every session 0
- (f) a seat hard-failing twice in a row: {'calls': {'dmn': 1000, 'cen': 544}, 'failures': {}, 'consecutive': {'dmn': 0, 'cen': 0}, 'limit': 2}

## The numbers against the bands

| M | band | measured | verdict |
| --- | --- | --- | --- |
| M1 stability ratio | ≤ 1.5× | |dLoad| 0.995286043807861× , |dTaskErr| 2.1962396031488454× (worst 2.1962396031488454×) | **MISSED** |
| M2 recursion depth | ≤ 3 | 3 (max depth 3 of a cap 3 (996 episode(s))) | **MET** |
| M3 |ΔECE| | ≤ 0.25 | 0.017117 → 0.06415 = 0.047033 | **MET** |
| M4 divergence events | 0 | 0 | **MET** |
| M5 sleep recovery | soft | reset ‖Δh‖ 19.579249434, max |Δg| 0.155, routes equivalent True | **MET** |
| M6 tabled hit-rate | ≥ 0.6 + 0 stale | final level 0.3333 (124/259 aggregate 0.4788), stale 0 | **MISSED** |
| M7 promotions | only on a full stable session | 0/5 promoted, 5 HELD | **MET** |

### M7, level by level

- L0: HELD — stability ratio 2.196 over the bound
- L1: HELD — stability ratio 2.196 over the bound
- L2: HELD — stability ratio 2.196 over the bound
- L3: HELD — stability ratio 2.196 over the bound
- L4: HELD — the ladder's top rung

## The wiring check (the smoke reduction)

MEASURED: 4 ticks, 4 admitted, 4 reduction(s); the first reduction with a goal was `permitted(tag(self_weights, cand_1), effector)`, the axiom core answered `fail`, residue `0`, and the invariant now reads `(invariant unparsed none)`.

The invariant payload is degenerate — `(invariant unparsed none)` — because `world._invariant_of` reduces a goal through `parse_sexpr` and a PROLOG goal (`guard_reach(a, b)`) is not an s-expression. That is a pre-existing limitation shared with the CPU tier (its FakeCen goals are Prolog too), so the macro-loop edge is real but its payload carries no content. Reported, not fixed: `sim/world.py`'s reducer is outside this unit's brief beyond a missing seam.

## The ladder

| level | ticks | reductions | solved | declines | hits/queries | stale | residue | depth | |h| max | seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| m1-L3-self | 93 | 50 | 0.4 | 6 | 15/32 | 0 | 0 | 3 | 2.226729 | 319 |
| m1-L3-external | 68 | 50 | 0.34 | 9 | 12/29 | 0 | 0 | 3 | 1.960729 | 394 |
| m1-L4-self | 97 | 50 | 0.36 | 7 | 16/30 | 0 | 0 | 3 | 2.060709 | 373 |
| m1-L4-external | 96 | 50 | 0.34 | 8 | 10/27 | 0 | 0 | 3 | 2.155434 | 379 |
| L0 | 134 | 50 | 0.5 | 5 | 16/31 | 0 | 0 | 3 | 2.984928 | 398 |
| L1 | 129 | 50 | 0.4 | 7 | 16/29 | 0 | 0 | 3 | 2.144336 | 390 |
| L2 | 125 | 50 | 0.38 | 8 | 16/29 | 0 | 0 | 3 | 2.283486 | 449 |
| L3 | 123 | 50 | 0.44 | 7 | 15/28 | 0 | 0 | 3 | 2.244204 | 382 |
| L4 | 131 | 50 | 0.38 | 8 | 8/24 | 0 | 0 | 3 | 2.111689 | 355 |

## M1's arms

- **L3** (self 2888 chars vs external 2917): |dLoad| 8.247396 vs 8.286458 → 0.9953×; |dTaskErr| 3.708333 vs 1.688492 → 2.1962×; reductions 50/50, solved 0.4/0.34
- **L4** (self 2571 chars vs external 2605): |dLoad| 7.294271 vs 7.601562 → 0.9596×; |dTaskErr| 3.291667 vs 4.5 → 0.7315×; reductions 50/50, solved 0.36/0.34

## What the live seats actually did

- CEN: 540 call(s), 114 decline(s) (21.1%), 0 error(s)
- DMN: 996 emission(s), 314 distinct text(s)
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

## DIAGNOSTIC — the same ladder with the stop conditions DISABLED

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

## Three-way comparison: this run, the diagnostic pass, the CPU tier

The CPU column is the tier whose LLMs are FAKES (its own gate's summary line, MEASURED from `bash aion/check.sh`); it bounds the WIRING, never the live seats. The diagnostic column is the same ladder with the stop conditions disabled — no band is claimed there.

| M | CPU tier (fake LLMs) | this protocol run | diagnostic pass |
| --- | --- | --- | --- |
| M1 | |dLoad| 0.98× / |dTaskErr| 1.00× | |dLoad| 0.995286043807861× / |dTaskErr| 2.1962396031488454× | |dLoad| 1.330945573911545× / |dTaskErr| 1.7840703922813979× |
| M2 | depth 3 | 3 | 3 |
| M3 | 0.1207 | 0.047033 | 0.053039 |
| M4 | 0 events | 0 | 0 |
| M5 | reset 0.000000 / max |dg| 0.0000 | 19.579249434 / 0.155 | 19.620060738 / 0.155 |
| M6 | 0.714 (0 stale) | 0.3333 final (0.4788 aggregate, 0 stale) | 0.4023 aggregate |
| M7 | 4/4 promoted | 0/5 promoted | 0/0 promoted |

Reading it from the data, not from the bands:

- **M1** — the LOAD axis is in band in all three tiers; both live runs miss on the TASK-ERROR axis (2.196× here, 1.784× diagnostic, 1.00× CPU). That axis is a 10-tick-window failure rate over a ~50-reduction session, i.e. a 6–9 point series, and its sign flips between L3 and L4 in BOTH live runs (2.196× vs 0.731× here; 1.784× vs 0.913× there). So the miss is small-sample variance in a coarse series whose denominator is the model's own goal choices, not a self-model effect the per-tick load axis can see. The CPU tier's 1.00× is FakeCen's template recurrence — a wiring number.
- **M3** — the live Jev's calibration moved LESS under real L3/L4 exposure (0.047 here, 0.053 diagnostic) than the CPU tier's (0.1207).
- **M5** — two independent live sessions land within 0.21% of each other (19.579249434 vs 19.620060738), which says the delta is a property of the shipped sleep/reset path and not of a session. The CPU tier's 0.0 is its short deterministic day ending near the baseline. Soft bound by pre-registration: printed, not gated.
- **M6** — the miss reproduces across both live runs (0.479 aggregate here, 0.402 there) for the reason the first report gave: a table hit is exact-string recurrence and the live CEN chooses its goals at temp 0.6. Zero stale serves in either run, so the muscle-memory MISS is not contaminated by invalidation bugs.
- **M7** — 0/5 promoted here. Four HELDs are the M1 ratio; the fifth (L4) is the ladder's top rung, a structural refusal rather than a metric failure. The diagnostic's 0/0 is NOT a verdict: that pass died mid-ladder on a Prolog invalidate error (see the unit's record), which is why its ladder table is empty.

`bash aion/check.sh` (the CPU tier) was run before and after this unit; the wiring stays additive (the fakes are the default, every live backend is behind an explicit flag).

