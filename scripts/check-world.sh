#!/usr/bin/env bash
# GATE: aion/scripts/check-world.sh — the WORLD-INTERFACE WIRING bundle.
#
# The claim: the four wiring pieces are REAL in a running World, and each one is
# additive -- an unwired world is byte-identical to what it was.
#
# Stage 1 runs the driver, tests/world/gate.py, which PRINTS and ASSERTS:
#   (1) the daytime image edge (#19)  a reference rides the sensory payload
#       ALONGSIDE the 8-dim stimulus (the vector is law), the ODE's admission
#       decision admits or HOLDS the pair, only an admitted reference is latched
#       into the DMN's next emission, the CPU generator records it, the live seat's
#       request body renders it, and the corpus is byte-equal to its generator;
#   (2) the TIMER intake (#20)        a deferred Cmd (after-ticks N) fires at
#       EXACTLY t + N in a live session;
#   (3) the ALARM intake (#20)        the telemetry row the tick just wrote raises
#       the alarm; the rate is PRINTED (the flood is a finding, not this unit's bar);
#   (4) arousal is REQUEST-ONLY       the composed cadence is the gate's own map;
#   (5) the early wake (#20)          the vital flag decides, the maintenance runs;
#   (6) the effector subscription     a supplied executor is SUBSCRIBED to the loop's
#       command edge: real CMD envelopes published on it (the probe's own traffic --
#       the loop publishes none on a tick, per the human's ruling) are refused per the
#       whitelist or EXECUTED per it, an UNSUBSCRIBED executor ignores the very same
#       publish, and the journal is BOUNDED (its ring stays at JOURNAL_CAPACITY under a
#       flood while its counter grows -- P33/P34). AMENDED: the claim's SOURCE moved
#       from the loop's own (fake) Cmd publish to synthetic traffic; its INVARIANT did
#       not (a filter masquerading as a subscription fails it).
#   (7) the load vector's provenance  the four channels traced to their sources, the
#       old docstring's claim corrected, no bar moved (#25).
# Stage 2 runs the same claims at unit grain (pytest tests/world).
#
# CPU tier ONLY: no network, no model endpoint, no container, no GPU, no download.
# Exit status: 0 only if both stages passed.
#
# BUDGET: MEASURED ~21 s for the driver (two long wired sessions: 400 + 60 ticks)
# and ~3 s for the suite on this box. The levers are the driver's own constants
# (LONG_TICKS / SHORT_TICKS); nothing here is a second code path.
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

echo "== [1/2] the wiring, printed and asserted =="
"$PY" tests/world/gate.py
status=$?
if [ "$status" -ne 0 ]; then
  echo
  echo "GATE world: FAIL at the driver (exit ${status})" >&2
  exit "$status"
fi

echo
echo "== [2/2] pytest tests/world =="
"$PY" -m pytest tests/world -q -p no:cacheprovider
status=$?
end=$(date +%s)

echo
if [ "$status" -eq 0 ]; then
  echo "GATE world: PASS (total $((end - start))s elapsed)"
else
  echo "GATE world: FAIL (pytest exit ${status}, $((end - start))s elapsed)" >&2
fi
exit "$status"
