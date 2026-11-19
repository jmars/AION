#!/usr/bin/env bash
# GATE: aion/scripts/check-e2e.sh -- Phase 4, THE one command (the integrator's gate).
#
# It chains every earlier gate FIRST, in dependency order, and stops on the first
# failure -- a Phase-4 pass means nothing if the bus, the insertion guard, the
# memory tier, the CEN loop or the regulator is red underneath it:
#
#   1. check-bus.sh        typed bus, routing matrix, classifier, stub topology (golden hash)
#   2. check-lean-guard.sh the Lean-compiled insertion validator (lake build, axioms, fixtures)
#   3. check-memory.sh     codecs, fuzzy search, SWI tabling invalidation (measured)
#   4. check-cen.sh        translation loop, axiom core, residue == 0 per reduction
#   5. check-regulator.sh  calibration / phase plane / stiffness / latency
#   6. check-shen.sh       the live insertion guard -- CONDITIONAL, exactly as
#                          aion/check.sh runs it: only when the fork is built (or
#                          AION_WITH_SHEN=1), because its first bootstrap needs the
#                          network and 6-12 minutes
#
# THEN the end-to-end suite:
#   7. tests/e2e/run_e2e.py -- wake -> sleep -> wake, the free-energy trend, G1-G4,
#      M1-M7, printed with MEASURED labels and asserted (hard: G1-G4, M4, M6, M7,
#      residue == 0 after sleep, recursion bounded, F rho <= 0; soft: M1/M3/M5 printed
#      with their bounds asserted)
#   8. pytest tests/e2e   -- the same code at unit grain
#
# THEN the six Phase-4 gates aion/check.sh also runs, in ITS order, because this is
# documented as the ONE-command form and a one-command form that skipped six of the
# lane door's thirteen gates was the recorded gap this chain closes:
#   9. check-world.sh      the daytime image edge, the relay's intakes, the early wake
#  10. check-dmn-feed.sh   the DMN's association edge (retrieve, decode, reconsolidate)
#  11. check-dream.sh      the DMN's sleeping half (the day replayed, verify-and-promote)
#  12. check-thalamus.sh   the event/attention layer (latency, ordering, arousal, vital)
#  13. check-drain.sh      the flat-cost drain (the working set bounded, non-growing)
#  14. check-effector.sh   the Cmd interpreter (three shapes, parsed fail-closed)
#
# CPU tier ONLY: no network, no model endpoint, no container, no GPU, no download
# (the shen conditional is the one exception, and only on a cache miss).
# Exit status: 0 only if every step passed. Budget: MEASURED 479 s on 32 cores for
# all 14 steps with the shen fork already built (~4 min less without it; the drain
# gate alone is 112 s and the regulator 175 s of that total).
#
# Set AION_E2E_SKIP_CHAIN=1 to run only steps 7-8 (what aion/check.sh does, since it
# runs every other gate itself and must not run them twice).
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 2

PY="${PYTHON:-python3}"
# The gate spawns swipl processes, the guard binary and a browserless pytest run;
# the soft fd limit is 1024 on a busy host.
ulimit -n 16384 2>/dev/null || true
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONHASHSEED=0
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

start=$(date +%s)
step=0

run_gate() {
  local name="$1"
  local script="$2"
  step=$((step + 1))
  echo
  echo "########## [$step] ${name} ##########"
  local began
  began=$(date +%s)
  bash "$script"
  local status=$?
  local ended
  ended=$(date +%s)
  if [ "$status" -ne 0 ]; then
    echo "check-e2e: CHAIN FAILED at ${name} (${script} exit ${status}, $((ended - began))s)" >&2
    exit "$status"
  fi
  echo "########## [$step] ${name}: PASS ($((ended - began))s) ##########"
}

if [ "${AION_E2E_SKIP_CHAIN:-0}" != "1" ]; then
  run_gate "bus (Phase 0)"          "$ROOT/scripts/check-bus.sh"
  run_gate "insertion guard (Lean)" "$ROOT/scripts/check-lean-guard.sh"
  run_gate "memory (Phase 1)"       "$ROOT/scripts/check-memory.sh"
  run_gate "CEN (Phase 2)"          "$ROOT/scripts/check-cen.sh"
  run_gate "regulator (Phase 3)"    "$ROOT/scripts/check-regulator.sh"

  # THE SHEN FORK IS CONDITIONAL ON PURPOSE, and this is aion/check.sh's own block
  # mirrored: its gate builds a real shen-scheme on a real Chez Scheme the first time
  # (~6-12 min, needs the network) and is incremental and offline after that, so the
  # chain runs it only when the fork has been built or AION_WITH_SHEN=1 asks for it.
  # Making this chain stricter than the lane door would make the lane door red on a
  # machine where the fork was never bootstrapped.
  SHEN_EXTERNAL="${AION_SHEN_EXTERNAL:-$ROOT/.external}"
  SHEN_BUILT=no
  if [ -n "${AION_SHEN_FORK:-}" ] && [ -x "$AION_SHEN_FORK/_build/bin/shen-scheme" ]; then
    SHEN_BUILT=yes
  else
    for shen_exe in "$SHEN_EXTERNAL"/*/_build/bin/shen-scheme; do
      if [ -x "$shen_exe" ]; then SHEN_BUILT=yes; break; fi
    done
  fi
  if [ "${AION_WITH_SHEN:-0}" = "1" ] || [ "$SHEN_BUILT" = "yes" ]; then
    run_gate "live insertion guard (shen-scheme fork)" "$ROOT/scripts/check-shen.sh"
  else
    echo
    echo "########## [skip] live insertion guard — the fork is not built"
    echo "  build it once with: bash aion/scripts/check-shen.sh   (or AION_WITH_SHEN=1)"
    echo "  README: \"The shen-scheme fork — the live insertion guard\" ##########"
  fi
fi

echo
echo "########## [e2e] wake -> sleep -> wake, G1-G4, M1-M7 ##########"
began=$(date +%s)
"$PY" tests/e2e/run_e2e.py
status=$?
ended=$(date +%s)
if [ "$status" -ne 0 ]; then
  echo "check-e2e: the end-to-end driver FAILED (exit ${status}, $((ended - began))s)" >&2
  exit "$status"
fi
echo "########## [e2e] driver PASS ($((ended - began))s) ##########"

echo
echo "########## [pytest] aion/tests/e2e ##########"
"$PY" -m pytest tests/e2e -q -p no:cacheprovider
status=$?

# THE SIX PHASE-4 GATES THE LANE DOOR RUNS, in its order (world -> dmn-feed -> dream
# -> thalamus -> drain -> effector). They ride the same skip switch as the chain
# above: with AION_E2E_SKIP_CHAIN=1 aion/check.sh is the caller and runs every one of
# them itself, so they must not run twice. They also stay behind a green e2e -- six
# more gates on a red loop is not a measurement.
if [ "$status" -eq 0 ] && [ "${AION_E2E_SKIP_CHAIN:-0}" != "1" ]; then
  run_gate "world wiring (Phase 4)"      "$ROOT/scripts/check-world.sh"
  run_gate "DMN memory feed (Phase 4)"   "$ROOT/scripts/check-dmn-feed.sh"
  run_gate "dream (Phase 4)"             "$ROOT/scripts/check-dream.sh"
  run_gate "thalamus (Phase 4)"          "$ROOT/scripts/check-thalamus.sh"
  run_gate "drain (Phase 4)"             "$ROOT/scripts/check-drain.sh"
  run_gate "effector (Phase 4)"          "$ROOT/scripts/check-effector.sh"
fi

end=$(date +%s)

echo
if [ "$status" -eq 0 ]; then
  echo "GATE e2e: PASS ($((end - start))s elapsed)"
else
  echo "GATE e2e: FAIL (pytest exit ${status}, $((end - start))s elapsed)" >&2
fi
exit "$status"
