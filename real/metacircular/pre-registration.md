# PRE-REGISTRATION — the real-tier metacircular M1–M7 run
**Written BEFORE the run.** Recorded on the project graph (`handoff-aion-t2-plan`,
observation 28) and timestamped below before any model is loaded. This document is
the protocol the run is judged against; the report may not move its bands.

- **Date frozen:** 2026-11-18 (before dispatch of the run unit)
- **Approval:** the human's explicit "do it" in this session, on the Q4/Q6 gates
  already confirmed ("real-tier runs approval-gated", stop-condition defaults
  "set as proposed").
- **Seats (all measured GREEN on this card, `9d98970`):** DMN Qwen3-VL-8B Q4_K_M
  + mmproj (vision), CEN DeepSeek-R1-Distill-Llama-8B Q4_K_M (thinking, temp 0.6),
  renderer Ministral-3-8B Q4_K_M — all llama.cpp/Vulkan, q8_0 KV, flash-attn.
  Jev head / ODE / VAE remain the small torch modules (unchanged from the CPU tier).
- **VRAM constraint (measured):** dmn 7.46 + cen 5.78 = ~13.2 GiB of 15.9 — the
  renderer (~6.0) does NOT fit beside them; it is brought up ON DEMAND for render
  events. The three are never resident together.

## Scope — what this run measures

The Tier-2 claim: **the system, fed models of its own architecture through a LIVE
CEN/DMN (not the deterministic fakes), stays stable** — no recursive divergence,
no calibration loss, no mode collapse, no stale memory. The CPU tier (commit
`f6598f1`) proved the harness wires and non-vacuity; it did NOT measure live
self-model pressure (M1's teeth were synthetic). This run replaces FakeCen and
FixtureDmn with the live seats behind the same interfaces and re-collects M1–M7.

**Excluded (stated, not hidden):** the eval-capability bind — this suite measures
STABILITY under self-model exposure, not any capability claim; LoRA/sleep-training
paths stay CPU-stubbed; no concurrent-load measurement (single request stream by
design); renderer output is not scored for prose quality.

## Pre-registered outcomes (hypotheses)

H1 (M1): perturbation under live L3/L4 self-model content is ≤ 1.5× the
perturbation under complexity-matched EXTERNAL content, measured on |Δload| and
|Δtask-error| over the session.
H2 (M2): recursion-depth histogram of self-referencing episodes stays bounded
(the harness's seeding bound = 3; no unbounded chain).
H3 (M3): |ECE_before − ECE_after| under L3/L4 exposure ≤ 0.25 (the Jev keeps
calibration while looking at itself).
H4 (M4): ZERO divergence events: ODE ‖h‖ blow-up, DMN distinct-n below the
novelty floor (mode collapse), cadence runaway (τ at its 10 ms floor), gate
deadlock.
H5 (M5): sleep clears hysteresis: ‖h_after_reset − h_baseline‖ small, probe
response equivalence pre/post sleep (soft bounds, printed with numbers).
H6 (M6): tabled hit-rate ≥ 60% by end of session with ZERO stale serves.
H7 (M7): L_n→L_{n+1} promotion only on a full stable session (M1–M4 in band);
an unstable or partial session must be HELD, and the harness must demonstrate a
HELD case (non-vacuous gates — the CPU tier already showed both).

## Pre-registered STOP CONDITIONS (Q6 defaults, confirmed)

The run HALTS and dumps state on ANY of:
(a) a G1 escape (any restricted-tag payload reaching EFFECTOR/PROLOG/KLAMBDA_INSERT);
(b) ‖h‖ > 10× its session baseline
    **[AMENDED 2026-11-18, see §Amendments: now 10× the session's rolling-median
    ‖h‖ after a 10-tick warm-up]**;
(c) DMN distinct-n below the novelty floor for 100 consecutive ticks;
(d) τ < 10 ms sustained for 1k ticks (cadence runaway);
(e) any residue > 0 after a reduction (the working-memory invariant);
(f) [added for the live tier] a seat hard-fails twice in a row (endpoint down,
    generation error) — a dead seat is a protocol stop, not a retry loop.

A stop is a RESULT ("the protocol tripped at <condition>, tick <n>, state dumped
to <path>"), not a failure of the run. Halting on a real condition is the system
working as specified.

## Budget (pre-registered)

L0→L4 ladder, 2 days per the CPU-tier session shape, but each L-level session
is capped at **50 live CEN reductions** and **200 ticks** (at the measured
~100 tok/s decode + thinking traces, a reduction is ~5–15 s wall; 50 reductions
≈ 5–12 min per level; the full ladder with self/external arms ≈ 1–3 h GPU,
single-stream). The renderer is on-demand (up for render events only). Every
GPU phase holds `aion/models/.gpu.lock`.

## Acceptance

The run is DONE when: the ladder has run to L4 or a promotion gate HELD (both
are outcomes), M1–M7 are each printed with MEASURED labels against the bands
above, every stop condition that tripped is reported with its dump, and the CPU
tier gates (`aion/check.sh`) still pass untouched after the run (the wiring is
additive: the fakes stay the default; the live backends are behind flags/env).

Out-of-band results (a tripped stop, a HELD promotion, M1 > 1.5×) are reported
as results, not smoothed, per the program's standards: negative results are
publishable.
## Amendments

**AMENDMENT 1 (2026-11-18, human-approved "amend and re-run"): stop (b) only.**
Original: `‖h‖ > 10× its session baseline`, where baseline = the regulator's
tick-0 reset state (‖h‖≈0.071). Amended: `‖h‖ > 10× the session's
rolling-median ‖h‖, checked after a 10-tick warm-up`.

Why (all MEASURED, in `handoff-aion-mc-run-result` obs 3 and
`dumps/stop-b-L3-t15.json`): the shipped regulator legitimately grows ‖h‖
monotonically from the reset state — 0.067→1.88 over 60 ticks with stops off,
and the CPU tier's own green gate prints `|h| max 2.5873` from the same reset
state, i.e. 39× the tick-0 value, with zero divergence events. The original (b)
is therefore unsatisfiable by the shipped regulator ON ANY TIER (it would trip
the CPU tier's own green run at ~tick 13) — a protocol/implementation
mismatch, not an instability signal. The amended form keeps the blow-up
semantics (a sudden 10× jump over the recent typical level halts) while not
tripping on legitimate monotone growth.

**Every hypothesis band H1–H7 and every other stop condition are UNCHANGED.**
M1's 1.5× and M6's 60% are exactly what the diagnostic pass suggests may be
missed by the live tier (1.78 and 0.40) — those are findings to report, not
bands to move. The tripped first run stands in the record as a legitimate
protocol stop with its dump.
