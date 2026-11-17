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
#
# THEN the end-to-end suite:
#   6. tests/e2e/run_e2e.py -- wake -> sleep -> wake, the free-energy trend, G1-G4,
#      M1-M7, printed with MEASURED labels and asserted (hard: G1-G4, M4, M6, M7,
#      residue == 0 after sleep, recursion bounded, F rho <= 0; soft: M1/M3/M5 printed
#      with their bounds asserted)
#   7. pytest tests/e2e   -- the same code at unit grain
#
# CPU tier ONLY: no network, no model endpoint, no container, no GPU, no download.
# Exit status: 0 only if every step passed. Budget: a few minutes on 32 cores.
#
# Set AION_E2E_SKIP_CHAIN=1 to run only steps 6-7 (what aion/check.sh does, since it
# runs the five earlier gates itself and must not run them twice).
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
end=$(date +%s)

echo
if [ "$status" -eq 0 ]; then
  echo "GATE e2e: PASS ($((end - start))s elapsed)"
else
  echo "GATE e2e: FAIL (pytest exit ${status}, $((end - start))s elapsed)" >&2
fi
exit "$status"
