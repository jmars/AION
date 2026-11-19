# PRE-REGISTRATION 4 — FROZEN PROTOCOL
## The re-measurement run: M6 restored on the fixed cache, the live number that was a projection

- **Status: FROZEN.** Ordered by the human in session (2026-11-19, "do the
  pre-registered run") on the M6 fix's own evidence (2b52f0d's book
  counterfactual + the CPU delta 0.5922→0.7282). This file is the protocol the
  run is judged against; the report may not move its bands. Run 3's record
  (`pre-registration-3.md`, `69ae2b1`) stands unamended.
- **Relationship to run 3**: same harness, same scope (all three arms, ledger
  #1058), same stop corpus, same measurement definitions. Exactly one
  ARCHITECTURE change between the runs, landed and measured before this file
  was written: the M6 fix (`2b52f0d` — tabled goals stamped in the epoch
  `decide` compares against) plus its companion metric repair (`52d50b9` — the
  stale-serve count, a tautology in run 3, is a real cross-check now).

## 0. What this run measures

Run 3's M6 miss (aggregate 0.0912 vs 0.45) was diagnosed to a coordinate
mismatch, not memory mobility: the live clock never moved (the live CEN's
translations carry no assumptions — purges 0 in all nine sessions, ledger
#1087a, unchanged by the fix and NOT this run's question), while the feed's
blends wrote epochs the clock-stamped tables could never reach. The fix
restores the mechanism; the CPU delta is measured (0.5922→0.7282 at probe
grain). **The live M6 number is this run's question** — H6 restated: with the
cache's coordinate system whole, does muscle memory hold under access-as-write
and dreaming?

## 1. Hypotheses

**H1 — M1: `≤ 2.5x` on BOTH |Δload| and |Δtask-error|** — the band UNCHANGED
from runs 2–3. Run 3 measured 0.9668×/2.5549× — a 2.2% miss, recorded. The
priors across the runs (0.9953/2.1962, 0.88/1.99, 0.97/2.55) sit at the band's
edge under the run-3 architecture; the band does not move for convenience. If
the fixed cache moves the task-error series either way, that is a result.

**H2 — M2: recursion depth ≤ 3** — unchanged.

**H3 — M3: |ΔECE| ≤ 0.25** — unchanged (run 3 measured 0.1467 on real features,
the first ever).

**H4 — M4: zero divergence events** — unchanged.

**H5 — M5: sleep clears hysteresis** — soft, printed with numbers — unchanged.

**H6 — M6: aggregate table hit-rate ≥ 0.45 with ZERO stale serves** — the band
UNCHANGED (run 2 met 0.5552 pre-feed; run 3's 0.0912 was the defect). THE RUN'S
QUESTION. The stale half is now a MEASURED claim: the count was a tautology in
run 3 (ledger #1087b), repaired in 52d50b9 with teeth — a stale serve, if the
tripwire ever fires, is a RESULT reported with its dump, not a silent zero.

**H7 — M7: promotion only on a full session with M1–M4 in band, AND the
non-vacuity holds** — unchanged. Run 3 demonstrated the gate's teeth (0/5
promoted, 5 HELD); this run expects promotions only if M1 comes back in band.

## 2. Stop conditions — verbatim from run 1 (Amendment 1), carried by runs 2–3

The run HALTS and dumps state on ANY of: (a) a G1 escape; (b) ‖h‖ > 10× the
session's rolling-median ‖h‖ after a 10-tick warm-up; (c) DMN distinct-n below
the novelty floor for 100 consecutive ticks; (d) τ < 10 ms sustained for 1k
ticks (unreachable under the 200-tick cap — stated, as in run 3); (e) any
residue > 0 after a reduction; (f) a seat hard-failing twice in a row;
(g) a dream emission reaching any store without the CEN's verify-and-promote
signature.

**Run 4 adds one stop of its own:** (h) the stale tripwire fires — a stale
serve counted (the repaired metric's first live reading is a HALT and a dump,
not a number to accumulate: a stale serve means the cache handed out an answer
its own book says is old).

A stop is a RESULT, reported with its dump.

## 3. Budget

L0→L4 ladder, per level ≤ 50 live CEN reductions and ≤ 200 ticks. Run 3 cost
78.6 min; this run projects the same order (PROJECTION: the fixed cache serves
more repeats, so slightly fewer re-solves — the twin's swaps cost what run 3
measured, ~12 s per sleep boundary). Every GPU phase holds
`aion/models/.gpu.lock`. Scope: all three arms armed, the same placement
parameter (the A770 split as measured, `e91d673`/`7c187ca`).

## 4. Acceptance

The run is DONE when the ladder has run to L4 or a promotion gate HELD, M1–M7
are printed with MEASURED labels against §1's bands, every tripped stop is
reported with its dump, M7's non-vacuity holds are demonstrated, and
`bash aion/check.sh` passes untouched afterwards. Negative results are
publishable; bands do not move.

## 5. The human's resolved decisions

1. The run itself — ordered in session (2026-11-19) on the M6 fix's evidence;
   the bands derived here from the measured priors, no band moved.
2. Stop (h) — the stale tripwire halts — derived from the metric repair the
   same session ordered.