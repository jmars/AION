# PRE-REGISTRATION 3 — FROZEN PROTOCOL
## The closing real-tier metacircular M1–M7 run, on the completed architecture

- **Status: FROZEN.** Approved by the human in session (2026-11-19) on the
  draft's own proposed bands. This file is the protocol the run is judged
  against; the report may not move its bands. It supersedes
  `pre-registration-3-DRAFT.md` (whose content carries into this file
  unchanged except this header and §5); `pre-registration.md` (run 1) and
  `pre-registration-2.md` (run 2) remain the frozen records of the runs that
  were executed, unamended.
- **Relationship to run 2** (`4b4b879`, all seven bands met): same harness,
  same stop corpus, same measurement definitions. The ARCHITECTURE moved under
  the bands between the runs — the wave schedule landed (ledger #1053, #1055,
  #1057): the DMN's memory feed (retrieve → decode → reconsolidated on use,
  `87d45f4`), the world wiring (multimodal day + thalamus intakes + the
  executor subscription, `fd86600`), and the dream (`b4b6fa9`) — the sleep
  cycle's generative pass, with the thinking twin seat-swapped in. No band is
  relaxed; M1/M3/M6 are re-derived below from what the architecture now is.

## 0. Scope (run 3's own section — the three arms, human-confirmed, ledger #1058)

All three arms armed (`AION_MC_EMBEDDER` / `AION_MC_DREAM` / `AION_MC_IMAGES`),
all fail-closed by the harness's preflight (`2020b26`):

1. **Real embedder** — the Judge's features are the DMN seat's own weights
   served as an embedder (port 8084, `774e6c6`). M3 is therefore measured on
   REAL features for the first time (every prior ECE was hash-featured, live
   runs included). The hash-vs-real table (`774e6c6`: 0.0127 vs 0.0170, both
   inside one 15-bin's noise) is the prior, not the claim.
2. **The dream arm** — every sleep boundary seat-swaps the waking DMN (its own
   Server OUT) for the thinking twin (Qwen3-VL-8B-Thinking q4_k_m, MEASURED
   served GREEN with native `reasoning_content`, load ~11.5 s, sha256s
   recorded in §3), replays the day's material TEXT + IMAGES with thinking ON,
   and every dream emission enters memory ONLY through the CEN's
   verify-and-promote door (D5). The twin's serve line adds
   `--image-min-tokens 1024` (llama.cpp's own warning for Qwen-VL grounding).
3. **The multimodal day** — image references ride the sensory payload (period
   4, the CPU tier's own cadence) through the ODE's admission into the
   admitted DMN prompt; the ODE holds a reference back and it never reaches
   the model.

**Seat placement is a PARAMETER, not a measured variable**: 9070-only cycling
(runs 1–2's form) or the 9070+A770 split now that the second card is installed
(the A770 enumerates as Vulkan1, i915-bound, MEASURED — ledger #1068/#1071).
M1/M6 are ratios; they normalize across cards. Which placement served is
recorded as provenance in `results['scope']`, nothing more.

## 1. Hypotheses

**H1 — M1: `≤ 2.5x` on BOTH |Δload| and |Δtask-error|** — the band UNCHANGED
from run 2 (which met it at 0.88×/1.99×). The self-cost is the phenomenon, not
a defect (ledger #957). The feed's per-tick work is inside the measured prior
(the drain gate watched F stay flat through it); a ladder whose self-cost
TRIPLED under the added machinery fails.

**H2 — M2: recursion depth ≤ 3** — unchanged.

**H3 — M3: |ΔECE| ≤ 0.25** — unchanged as a BAND, but measured on real features
when the embedder arm is armed (§0.1). The measure is still the shift from
before-exposure to after-exposure; only the feature space moved.

**H4 — M4: zero divergence events** (‖h‖ blow-up, distinct-n below floor,
cadence runaway, gate deadlock) — unchanged.

**H5 — M5: sleep clears hysteresis** — soft, printed with numbers — unchanged;
with the dream armed, the sleep pass now carries the generative phase and the
measurement reads the same boundary (pre-sleep vs post-sleep probes).

**H6 — M6: aggregate table hit-rate ≥ 0.45 with ZERO stale serves** — the band
UNCHANGED from run 2 (met at 0.5552). **This is run 3's honest question:** the
store now RECONSOLIDATES ON ACCESS (access-is-write — the retrieval
distribution itself moves) and DREAMS (promoted rules enter the store between
sessions). The claim the band makes: muscle memory SURVIVES access-as-write and
dreaming. The negative teeth are kept — `queries`/`reductions` print beside the
rate, and the dream's own promotions print with their count (a dream that
promoted nothing and a cache that hit nothing are both visible).

**H7 — M7: promotion only on a full session with M1–M4 in band, AND the
non-vacuity holds** (a synthetic unstable session HELD, a partial session
HELD) — unchanged.

## 2. Stop conditions — verbatim from run 1 (Amendment 1), carried by run 2

The run HALTS and dumps state on ANY of:

(a) a G1 escape (any restricted-tag payload reaching EFFECTOR/PROLOG/KLAMBDA_INSERT);
(b) ‖h‖ > 10× the session's rolling-median ‖h‖, checked after a 10-tick warm-up;
(c) DMN distinct-n below the novelty floor for 100 consecutive ticks;
(d) τ < 10 ms sustained for 1k ticks (cadence runaway);
(e) any residue > 0 after a reduction (the working-memory invariant);
(f) a seat hard-fails twice in a row (endpoint down, generation error).

**Run 3 adds one stop of its own:** (g) a dream emission that reaches any store
without the CEN's verify-and-promote signature (checked structurally — the
dream's refused list prints with reasons, and an unsigned write is a halt, not
a dropped rule).

A stop is a RESULT, reported with its dump.

## 3. Budget

L0→L4 ladder, per level ≤ 50 live CEN reductions and ≤ 200 ticks (unchanged).
Run 1 cost 58.4 GPU-minutes; run 2 landed inside the same order. **Run 3
projects higher: the twin's serve swap adds ~12 s load per sleep boundary and
the dream's generation rides the sleep pass (~40 dreams/level at replay_limit
24 → PROJECTION: +25–40% wall time).** Every GPU phase holds
`aion/models/.gpu.lock`; the renderer stays on demand; the embedder seat
serves under the same lock when armed.

The twin's pins (MEASURED, this session): `Qwen3-VL-8B-Thinking-Q4_K_M.gguf`
5,027,786,016 B, sha256 `a366c6d7e630c07c1393d29555df67278f9ebd40c2fd6a80659025
ff299d0327`; `mmproj-Thinking-F16.gguf` 1,159,030,336 B, sha256 `64d5be3f16fb91
cfb451155fe4745266e2169ccbe1f29f57bfab27fb7fec389e`.

## 4. Acceptance

The run is DONE when the ladder has run to L4 or a promotion gate HELD, M1–M7
are printed with MEASURED labels against §1's bands, every tripped stop is
reported with its dump, M7's non-vacuity holds are demonstrated, and
`bash aion/check.sh` passes untouched afterwards. Negative results are
publishable; bands do not move.

## 5. The human's resolved decisions (this draft's own §5)

1. The bands as drafted — M1 ≤ 2.5×, M6 ≥ 0.45 aggregate, both UNCHANGED from
   run 2 — **APPROVED** (2026-11-19).
2. Stop (g) — a dream emission reaching any store without the CEN's
   verify-and-promote signature is a HALT — **APPROVED**.
3. The budget projection — the twin's swap cost, +25–40% wall — **APPROVED**.