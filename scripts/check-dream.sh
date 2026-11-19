#!/usr/bin/env bash
# GATE: aion/scripts/check-dream.sh — Phase 4, THE DREAM (the DMN's sleeping half).
#
# The claim: sleep is BOTH halves of the dream. The consolidation half (the term
# replay through the CEN, verify, promote) was already built; this gate is the
# generative half — the day's material TEXT AND IMAGES replayed through the DMN with
# thinking ON, inside the cycle, after the consolidation and before the decay.
#
# Stage 1 runs the driver, tests/sleep/gate.py: one seeded session on an ingested
# store with the vision corpus on the sensory edge, then a dreaming sleep, printing
# and asserting
#   (a) THE STAGE      after the consolidation, one emission per replayed memory,
#                      the twin's thinking flag recorded, the day's images replayed;
#   (b) THE DOOR       plan D5 — every dream is a CANDIDATE reduced by the CEN, only
#                      a ground goal the engine answered becomes permanence, a dream
#                      that fails is RECORDED and dropped, and the dream writes no
#                      slot; the teeth run both directions (a refused dream cannot
#                      enter, a verified one enters exactly once);
#   (c) THE GUARDS     cosine-only retrieval (P23's selection ban), the R4 blend-SNR
#                      floor and per-slot rate limit, the diversity PRINT;
#   (d) THE FLATNESS   residue == 0 after the dream, the prune inventory unchanged,
#                      the dream's own tabled subgoals dropped, and across a
#                      4-cycle booting series the store grows ONLY through verified
#                      promotion and settles inside the drain gate's fill tolerance;
#   (e) DETERMINISM    the same series twice reproduces byte-identical per-cycle
#                      digests (the dream is seeded — no wall clock, no RNG state).
#
# Stage 2 runs the same claims at unit grain (pytest tests/sleep).
#
# CPU tier ONLY: no network, no model endpoint, no container, no GPU, no download.
# The LIVE twin (Qwen3-VL-8B-Thinking q4_k_m + mmproj, MEASURED available) is the
# opt-in real-tier swap, never reached from here.
# Exit status: 0 only if both stages passed.
#
# BUDGET: MEASURED 2026-11-19 on this box — 7 s for the driver (six sessions, four
# of them booting from the baseline) and 7 s for the suite: ~14 s total.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 2

PY="${PYTHON:-python3}"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONHASHSEED=0
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
# The gate spawns swipl processes and a pytest run; the soft fd limit is 1024.
ulimit -n 16384 2>/dev/null || true

start=$(date +%s)

echo "== [1/2] the dream: the stage, the door, the guards, the flat series =="
"$PY" tests/sleep/gate.py
status=$?
if [ "$status" -ne 0 ]; then
  echo
  echo "GATE dream: FAIL at the driver (exit ${status})" >&2
  exit "$status"
fi

echo
echo "== [2/2] pytest tests/sleep =="
"$PY" -m pytest tests/sleep -q -p no:cacheprovider
status=$?
end=$(date +%s)

echo
if [ "$status" -eq 0 ]; then
  echo "GATE dream: PASS (total $((end - start))s elapsed)"
else
  echo "GATE dream: FAIL (pytest exit ${status})" >&2
fi
exit "$status"
