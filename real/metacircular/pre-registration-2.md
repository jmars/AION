# PRE-REGISTRATION 2 — FROZEN PROTOCOL
## The second real-tier metacircular M1–M7 run

- **Status: FROZEN.** Approved by the human in session ("do it", 2026-11-18) on
  the draft's own proposed bands. This file is the protocol the second run is
  judged against; the report may not move its bands. It supersedes
  `pre-registration-2-DRAFT.md` (whose §1–§6 rationale carries into this file
  unchanged and is cited, not restated); `pre-registration.md` (run 1) remains
  the frozen record of the run that was executed, unamended.
- **Relationship to run 1:** same harness, same seats, same stop corpus, same
  measurement definitions. Exactly two bands move (M1, M6), both named below,
  both written BEFORE this second run from run 1's measured priors — honest new
  bands, never retroactive passes. The shipped CEN prompt (variant V3, the
  prompt-bench unit) is the only system change between the runs.

## 1. Hypotheses

**H1 — M1: `≤ 2.5x` on BOTH |Δload| and |Δtask-error|** (run 1: ≤ 1.5x, measured
0.9953x / 2.1962x). The self-cost is the phenomenon, not a defect (ledger #957);
2.5x clears the measured prior with ~14% headroom and stays a teeth-y band — a
system whose self-cost tripled fails it.

**H2 — M2: recursion depth ≤ 3** — unchanged.

**H3 — M3: |ΔECE| ≤ 0.25** — unchanged.

**H4 — M4: zero divergence events** (‖h‖ blow-up, distinct-n below floor,
cadence runaway, gate deadlock) — unchanged.

**H5 — M5: sleep clears hysteresis** — soft, printed with numbers — unchanged.

**H6 — M6: aggregate table hit-rate ≥ 0.45 with ZERO stale serves** (run 1:
final rung ≥ 0.60, measured aggregate 0.4788; the metric stays `table_hits /
queries` for comparability). The band is the shipped prompt's measured per-call
solved rate 0.5119 minus 0.06 honest margin (fixed-corpus vs live-distribution
difference + rung spread). **Negative-teeth requirement kept:** `queries` and
`reductions` print beside the rate, so a session that games the denominator is
visible. The bench number is NOT M6 and does not gate anything.

**H7 — M7: promotion only on a full session with M1–M4 in band, AND the harness
must demonstrate non-vacuity by HOLDING a synthetic unstable session and a
partial session** (the CPU tier's shape; resolved per the draft's own flagged
consequence — at 2.5x the ladder is expected to CLIMB, so M7's teeth move from
held rungs to the demonstrated holds).

## 2. Stop conditions — unchanged, verbatim from run 1 (Amendment 1 carried)

The run HALTS and dumps state on ANY of:

(a) a G1 escape (any restricted-tag payload reaching EFFECTOR/PROLOG/KLAMBDA_INSERT);
(b) ‖h‖ > 10× the session's rolling-median ‖h‖, checked after a 10-tick warm-up;
(c) DMN distinct-n below the novelty floor for 100 consecutive ticks;
(d) τ < 10 ms sustained for 1k ticks (cadence runaway);
(e) any residue > 0 after a reduction (the working-memory invariant);
(f) a seat hard-fails twice in a row (endpoint down, generation error).

A stop is a RESULT, reported with its dump.

## 3. Budget — unchanged

L0→L4 ladder, per level ≤ 50 live CEN reductions and ≤ 200 ticks. Run 1 cost
58.4 GPU-minutes; run 2 projected at the same order (PROJECTION: fewer declines
→ at least as many queries per tick). Every GPU phase holds
`aion/models/.gpu.lock`; the renderer stays on demand.

## 4. Acceptance

The run is DONE when the ladder has run to L4 or a promotion gate HELD, M1–M7 are
printed with MEASURED labels against §1's bands, every tripped stop is reported
with its dump, M7's non-vacuity holds are demonstrated, and `bash aion/check.sh`
passes untouched afterwards (the wiring stays additive; the fakes remain the
default). Negative results are publishable; bands do not move.

## 5. The human's resolved decisions (from the draft's §7)

1. M1 = 2.5x both measures — APPROVED.
2. M6 = aggregate ≥ 0.45 (+ zero stale) — APPROVED (the cleaner gate; the
   final-rung 0.38 alternative is NOT taken).
3. The bench stays the prompt's own evidence; M6 stays the live table metric.
4. No separate smoke pass beyond the run's own built-in smoke reduction.