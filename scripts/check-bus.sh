#!/usr/bin/env bash
# a0-bus gate (Phase 0, part 1 of 3): the typed bus, the routing guard and its
# payload classifier, the deterministic stub world, and the telemetry sink.
#
# Exits nonzero on any failure.  Pure Python, no containers, no network, no model
# endpoints: the whole point of the CPU tier is that this runs in seconds.
set -uo pipefail

cd "$(dirname "$0")/.." || exit 2

# Determinism: the golden-hash test must not depend on set/dict iteration order.
export PYTHONHASHSEED=0
# One BLAS thread per process: the gate is not where a machine gets saturated, and
# a 32-core box will try.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

python3 -m pytest tests/bus -q -p no:cacheprovider "$@"
status=$?
echo "check-bus.sh: pytest exit ${status}"
exit "${status}"
