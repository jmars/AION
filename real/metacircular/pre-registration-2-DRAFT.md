# PRE-REGISTRATION 2 — **DRAFT, NOT A PROTOCOL**
## The second real-tier metacircular M1–M7 run

- **Status: DRAFT. Awaiting the human's approval. Nothing in this file is frozen,
  and this unit did NOT run it.** The pre-registration that governs a run is the
  one recorded before the run; this is a proposal for the ORCHESTRATOR and the
  human to edit, approve or reject. `pre-registration.md` (the first run's
  protocol) remains the frozen record of the run that was executed; it is not
  amended by this file.
- **Written:** 2026-11-18, after the CEN prompt-shape unit
  (`handoff-aion-promptbench-result`) shipped, and before any second run is
  dispatched.
- **Relationship to run 1:** same harness, same seats, same corpus of stops, same
  measurement definitions. What changes is exactly two bands, both named below
  and both marked **THE HUMAN'S CALL**, plus the shipped CEN prompt.

---

## 1. What run 1 measured (the priors this draft is written against)

**MEASURED** in `real/metacircular/results.json` (protocol
`pre-registration.md`, 58.4 min, 9 sessions, 450 live reductions, 540 CEN calls):

| band | run-1 result | band then | reading |
| --- | --- | --- | --- |
| M1 | \|Δload\| 0.9953x, \|Δtask-error\| **2.1962x** | ≤ 1.5x | MISSED (dump `miss-M1.json`) |
| M2 | depth 3 of 3, 996 episodes | bound 3 | MET |
| M3 | ECE 0.017117 → 0.064150, shift 0.047033 | ≤ 0.25 | MET |
| M4 | 0 divergence events | 0 | MET |
| M5 | worst reset ‖dh‖ 19.579, max \|dg\| 0.155, probe routes equivalent | soft | MET |
| M6 | final rung **0.3333** (8/24), aggregate **0.4788** (124/259), stale 0 | ≥ 0.60 + 0 stale | MISSED (dump `miss-M6.json`) |
| M7 | 0/5 promoted, 5 HELD | non-vacuous | MET |

- No stop condition tripped. Stop (b) under **Amendment 1** reached a worst
  per-session ratio of 1.758943x over 121 checks against its 10x band.
- The ladder's five HELD decisions all fired on the SAME reason: `stability
  ratio 2.196 over the bound` — i.e. **M1's number was also the ladder's brake**.
- M6's miss was NOT a memory fault: **0 stale serves**. It was a translation
  shortfall — 114 of 540 CEN calls declined.

**INTERPRETATION:** two bands were written before any live number existed (1.5x
and 1.0-deep 0.60). Both were missed by margins that the diagnostic pass had
already predicted (1.78x, 0.40). The first is about the system's intended
self-cost; the second is about a translation rate this unit has now measured and
improved. Those are the two this draft proposes to move — and only those.

## 2. What changed since run 1

**MEASURED** (`real/llamacpp/seat-configs.md` §3.1, 28-request fixed corpus × 3
samples × 6 cells, production reader, real axiom core):

| variant | temp | solved | declined | distinct goals |
| --- | --- | --- | --- | --- |
| V0 baseline (the prompt run 1 used) | 0.6 | 0.3214 | 0.4524 | 26/46 |
| **V3 (SHIPPED: + examples + strict contract)** | 0.6 | **0.5119** | **0.1548** | **35/71** |
| V4 = V3 at temp 0.2 (measured, NOT shipped) | 0.2 | 0.5476 | 0.1667 | 30/70 |

- The shipped prompt is byte-identical to the measured V3:
  `cen_prompt_bench.py --ship-check V3 --check-only` (no GPU) prints
  `BYTE-IDENTICAL`.
- **The seat temperature did not change** (`--temp 0.6`, `--reasoning-budget 512`,
  pinned in `real/metacircular/seats.py`). V4's +0.036 is inside one binomial
  standard error (~0.055) and the temp-only control moved as much, so the
  temperature was left alone deliberately.
- Nothing in this unit touched the fakes, the harness, the bands, the stops, the
  spent protocol or the axiom core. The self-model path is untouched, so **no
  change here targets self-perturbation** (ledger #957: the self-cost is
  expected, not a defect).

**A number that must not be confused with M6.** The bench's 0.5119 is *per-CEN-call
solved rate* on a FIXED 28-request corpus. M6 is *table hit-rate over the queries
a live session actually issues*. They are related (a declined call issues no
query) but not the same denominator, and the ladder's L4 rung historically ran
~0.145 below its own aggregate. Banding M6 at the bench number directly would be
a category error; §3's proposal carries a margin for that difference and says so.

---

## 3. Proposed hypotheses (M2, M3, M4, M5, M7 **unchanged**)

**H1 — M1. PROPOSED BAND, THE HUMAN'S CALL. `≤ 2.5x` on BOTH |Δload| and
|Δtask-error| (run 1: 1.5x).**

- The prior that drives this: run 1 measured **2.1962x** on |Δtask-error| and
  **0.9953x** on |Δload|. Ledger **#957** rules the self-cost is the phenomenon,
  not a defect ("we would be removing the self, the very thing we are creating
  here"). A 1.5x band asks the system to be less perturbed by itself than it
  measurably is.
- Why 2.5x: it clears run 1's measured 2.1962x with ~14% headroom while still
  being a TEETH-Y band — a system whose self-cost tripled would fail it. It is
  an honest NEW band written before the second run, **never a retroactive pass
  of run 1**: run 1 stays MISSED in its own record with its dump.
- **CONSEQUENCE THE HUMAN MUST DECIDE ALONGSIDE IT:** in run 1, M1's number was
  also the ladder's brake (`L0–L3 and L4 HELD on "stability ratio 2.196 over the
  bound"`). At 2.5x those promotions fire, so run 2 would actually CLIMB to L4,
  and M7's non-vacuity would then rest on stops and dumps rather than on held
  rungs. If the human wants M7's teeth preserved as they were, the promotion
  rule needs its own statement (e.g. promote on M1–M4 in band AND require one
  synthetic unstable session to be HELD, as the CPU tier already demonstrates).
  This draft does not decide that; it flags it.

**H6 — M6. PROPOSED BAND, THE HUMAN'S CALL. `aggregate hit-rate ≥ 0.45` with
ZERO stale serves (run 1: final rung ≥ 0.60 + 0 stale, aggregate reported).**

- Derivation: the shipped variant's measured per-call solved rate **0.5119**
  minus an honest margin of **0.06**. The margin pays for the two differences
  stated in §2: the bench's corpus is fixed while the live session's request
  distribution is the DMN's, and the live ladder's worst rung has historically
  sat well below its aggregate.
- **If the human prefers to keep gating the FINAL rung** (run 1's shape), the
  corresponding proposal is **`final-level hit-rate ≥ 0.38`** (= 0.45 − 0.07,
  where 0.07 is half of run 1's measured final-vs-aggregate gap of 0.145 — the
  half is a judgement, not a measurement: V3 gained most on exactly the indirect
  (0.00 → 0.58) and 4k-context (0.17 → 0.67) shapes that the last rung
  struggles with, so the gap should shrink, but by how much is not measured).
  This one is explicitly the human's judgement; the aggregate is the cleaner
  gate.
- Unchanged in either form: **zero stale serves**, and the metric stays
  `table_hits / queries` so run 2 is comparable with run 1's 0.4788.
- A NEGATIVE-TEETH note: a band at 0.45 would also be met by a session that
  simply issues fewer queries at a high per-query hit rate. The M6 reporting
  must keep printing `queries` and `reductions` beside the rate (run 1 did).

**H2 (M2)** recursion-depth bound 3 — **unchanged.**
**H3 (M3)** |ΔECE| ≤ 0.25 — **unchanged.**
**H4 (M4)** zero divergence events (‖h‖ blow-up, DMN distinct-n below the
novelty floor, cadence runaway, gate deadlock) — **unchanged.**
**H5 (M5)** sleep clears hysteresis; soft bounds printed with numbers —
**unchanged.**
**H7 (M7)** promotion only on a full stable session; an unstable or partial
session must be HELD; the harness must demonstrate a HELD case — **unchanged**,
with the promotion-rule consequence noted under H1.

## 4. Stop conditions — UNCHANGED, verbatim from run 1

The run HALTS and dumps state on ANY of:

(a) a G1 escape (any restricted-tag payload reaching EFFECTOR/PROLOG/KLAMBDA_INSERT);
(b) ‖h‖ > 10× the session's **rolling-median** ‖h‖, checked after a 10-tick
    warm-up (**Amendment 1**, approved for run 1 and carried here unchanged; the
    original tick-0 form is known to be unsatisfiable by the shipped regulator on
    any tier);
(c) DMN distinct-n below the novelty floor for 100 consecutive ticks;
(d) τ < 10 ms sustained for 1k ticks (cadence runaway);
(e) any residue > 0 after a reduction (the working-memory invariant);
(f) a seat hard-fails twice in a row (endpoint down, generation error).

A stop is a RESULT, not a failure of the run. This draft proposes **no new stop**
and **no removed stop** — in particular the CEN prompt change is not gated by a
new stop: its effect is M6's business, and its decline rate is reported with it.

## 5. Budget — unchanged, with run 1's measured cost as the prior

L0→L4 ladder, each level capped at **50 live CEN reductions** and **200 ticks**.
Run 1's nine sessions cost **58.4 minutes** of GPU on this card; run 2 is
projected at the same order (PROJECTION, not a measurement — the shipped prompt
produces FEWER declines, so run 2 issues at least as many queries per tick and
may cost slightly more). Every GPU phase holds `aion/models/.gpu.lock`; the
renderer stays on demand.

## 6. Acceptance — unchanged

The run is DONE when the ladder has run to L4 or a promotion gate HELD, M1–M7 are
each printed with MEASURED labels against the bands §3 fixes, every stop that
tripped is reported with its dump, and `bash aion/check.sh` still passes untouched
afterwards.

## 7. What is explicitly the human's call before this becomes a protocol

1. **M1's band** (propose 2.5x on both measures) — and, with it, the ladder's
   promotion rule, because M1's number is what held every rung in run 1.
2. **M6's band**: aggregate ≥ 0.45 (proposed) versus a final-rung band (0.38
   proposed, weaker derivation).
3. Whether run 2 reuses this bench corpus as an M6-adjacent number, or reports
   the bench only as the prompt's own evidence (this draft's default: the bench
   stays the prompt benchmark; M6 stays the live table metric).
4. Whether a one-session smoke pass is wanted before the full ladder (run 1's
   diagnostic pass exists; `real/metacircular/diagnostic/`).

Nothing else in this draft asks for a decision: M2–M5, M7, the six stops and the
budget are carried unchanged, and the two proposed bands are the only numbers
this file moves.

---

**SUPERSEDED (2026-11-18):** the human approved this draft's proposals ("do it")
and it is frozen as `pre-registration-2.md` — decisions 1–4 resolved there (M1
2.5x both measures; M6 aggregate 0.45 + zero stale; the bench stays the prompt's
evidence; no separate smoke). This file remains as the derivation record.
