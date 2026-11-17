#!/usr/bin/env bash
# GATE: aion/scripts/check-regulator.sh — Phase 3 (calibrated Judge + Neural ODE regulator).
#
# Stage 1 runs the driver that PRINTS and ASSERTS the four sections the plan asks for:
#   (a) CALIBRATION  — ECE <= 0.05 per output on held-out data, reliability bins sane,
#                      Venn-Abers as primary and temperature scaling measured alongside;
#   (b) PHASE PLANE  — synthetic (semvec, load) grid: throttle under load, route back to
#                      DMN on low value, fast admission on high value + low load,
#                      monotone in both axes, no inverted cell;
#   (c) STIFFNESS    — clamped adversarial spikes over 100k ticks: zero NaN, solver
#                      effort (rejection proxy) under the alarm against a smooth baseline;
#   (d) LATENCY      — single-tick P50/P99 under a CPU bound.
# Stage 2 runs the pytest suite that covers the same code at unit granularity.
#
# Exit status is nonzero if either stage fails.  CPU-only, seeded, no network, no
# container, no model endpoint: the whole gate is the CPU tier.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 2

PY="${PYTHON:-python3}"
# The gate saturates nothing, but a busy host will happily give one process 32
# threads and then spend its time in thread handoff.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONHASHSEED=0
ulimit -n 16384 2>/dev/null || true

echo "== [1/2] calibration + phase plane + stiffness + latency (printed and asserted) =="
start=$(date +%s)
"$PY" tests/regulator/gate.py
status=$?
end=$(date +%s)

if [ "$status" -ne 0 ]; then
  echo
  echo "GATE regulator: FAIL (driver exit ${status}, $((end - start))s elapsed)" >&2
  exit "$status"
fi

echo
echo "== [2/2] pytest aion/tests/regulator =="
"$PY" -m pytest tests/regulator -q -p no:cacheprovider
status=$?
end=$(date +%s)

echo
if [ "$status" -eq 0 ]; then
  echo "GATE regulator: PASS (total $((end - start))s elapsed for stage 2 onward)"
else
  echo "GATE regulator: FAIL (pytest exit ${status})" >&2
fi
exit "$status"
