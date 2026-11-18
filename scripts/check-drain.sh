#!/usr/bin/env bash
# GATE: aion/scripts/check-drain.sh — the flat-cost DRAIN gate (P33/P34).
#
# The claim: the system's WORKING SET (the VAE store, the tabled-goal inventory
# and its prune keep set, the bus occupancy) is BOUNDED and NON-GROWING across a
# long multi-cycle run, and the free-energy ledger does not ratchet. The drain is
# the sleep cycle -- table prune, VAE decay, epoch bookkeeping -- and this gate is
# its acceptance test.
#
# Stage 1 runs the driver, tests/drain/gate.py: a seeded 10-cycle
# wake -> sleep -> wake series (10 x 220 ticks, the e2e's per-cycle budget; every
# session boots from the baseline file), the per-cycle series printed, and
#   (a) WORKING SET FLAT   slots / table count / keep set / promoted-keep /
#                          envelopes-per-tick: a stated budget each, and exact
#                          non-growth over the second half of the run;
#   (b) NO F-RATCHET       the final session's 100-tick windowed trend is
#                          non-increasing and no worse than the first session's,
#                          and the level is not a new high;
#   (c) RESIDUE == 0       after every session and every sleep, and the epoch's
#                          growth bounded by the WORK (4 bumps per admission),
#                          not by the cycle count;
#   (d) THE P23 REPORT     top-decile retrieval concentration per cycle, printed
#                          with a verdict -- REPORTED, never gated;
#   (e) DETERMINISM        a short series run twice reproduces byte-identical
#                          cycle summaries (one SHA-256 digest);
#   (f) THE CONTROL        the same series with the ODE's load head FROZEN, which
#                          is what tells (b)'s level shift apart from the drain.
# Every gated check is also run against a series broken on purpose and must trip.
#
# Stage 2 runs the same claims at unit grain (pytest tests/drain).
#
# CPU tier ONLY: no network, no model endpoint, no container, no GPU, no download.
# Exit status: 0 only if both stages passed.
#
# BUDGET: MEASURED twice on this box -- 102 s idle and 189 s while a full lane
# gate ran concurrently, most of it the 10-cycle series. The levers, all
# env-shaped and none of them a second code path: AION_DRAIN_CYCLES /
# AION_DRAIN_TICKS / AION_DRAIN_LONG=1 (the long mode: 30 cycles, for the record
# and not for CI).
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

echo "== [1/2] the long seeded series, the per-cycle record, and every assertion =="
"$PY" tests/drain/gate.py
status=$?
if [ "$status" -ne 0 ]; then
  echo
  echo "GATE drain: FAIL at the driver (exit ${status})" >&2
  exit "$status"
fi

echo
echo "== [2/2] pytest tests/drain =="
"$PY" -m pytest tests/drain -q -p no:cacheprovider
status=$?
end=$(date +%s)

echo
if [ "$status" -eq 0 ]; then
  echo "GATE drain: PASS (total $((end - start))s elapsed)"
else
  echo "GATE drain: FAIL (pytest exit ${status})" >&2
fi
exit "$status"
