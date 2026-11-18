#!/usr/bin/env bash
# GATE: aion/scripts/check-thalamus.sh — the synthetic thalamus (the event/attention layer).
#
# Stage 1 runs the EXISTING golden-hash and topology tests from tests/bus (the
# same file check-bus.sh runs): the stub loop's 10,000-tick trace must still hash
# to its committed constant, and its edge set must still be the loop's ten. That
# is the strongest single claim that nothing about the topology moved.
# Stage 2 runs the driver that PRINTS and ASSERTS the unit's eight claims:
#   (1) interrupt latency      arrival -> admitting tick, P50/P99 + the wall clock
#                              of one crossing;
#   (2) salience ordering      random corpora, many seeds, non-increasing dequeue;
#   (3) arousal scaling        the map read off |h|, monotone, drains faster;
#   (4) TIMER exactness        a deferred Cmd fires at exactly t+n;
#   (5) ALARM wiring           a telemetry threshold cross -> a payload-bearing event;
#   (6) the vital class        default OFF (queued, mask holds) / flag ON (early wake,
#                              maintenance still runs);
#   (7) topology               no new channel, no new node, one sensory envelope per
#                              tick, and no edge outside the stub's ten;
#   (8) residue                == 0 after every reduction, and 0 after sleep.
#   (9) the TRAINED policy     a FRESH policy is trained in-process (a salience head
#                              on fixtures/thalamus/labeled.jsonl + Venn-Abers, then
#                              REINFORCE over the drain/tau/burst choices on the
#                              probe's -windowed F) and the same claims are asserted
#                              OF IT -- salience ordering, arousal monotonicity of
#                              the learned drain map, the latency budget on this
#                              gate's own corpus, one envelope per tick, residue 0,
#                              the quarantine, the sleep mask and the vital marker
#                              untouched -- plus the P23 guard at attention grain
#                              (with a teeth case that IS refused), the honest
#                              trained-vs-rigid comparison, and the head's input
#                              surface asserted to exclude the safety surface.
# Stage 3 runs the same claims at unit grain (pytest tests/thalamus).
#
# Exit status is nonzero if any stage fails. CPU-only, seeded, no network, no
# container, no model endpoint. Stage 2 is ~25s for the eight rigid sections and
# ~45s more for the in-gate training (24 REINFORCE episodes on a 120-tick probe),
# so this gate is about a minute and a half: minutes, not an hour.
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

echo "== [1/3] the existing topology path: the golden hash + the loop's edge set (tests/bus/test_world.py) =="
"$PY" -m pytest tests/bus/test_world.py -q -p no:cacheprovider -k "golden or topology"
status=$?
if [ "$status" -ne 0 ]; then
  echo
  echo "GATE thalamus: FAIL at the golden-hash path (pytest exit ${status})" >&2
  exit "$status"
fi

echo
echo "== [2/3] the eight claims, printed and asserted =="
"$PY" tests/thalamus/gate.py
status=$?
if [ "$status" -ne 0 ]; then
  echo
  echo "GATE thalamus: FAIL at the driver (exit ${status})" >&2
  exit "$status"
fi

echo
echo "== [3/3] pytest tests/thalamus =="
"$PY" -m pytest tests/thalamus -q -p no:cacheprovider
status=$?
end=$(date +%s)

echo
if [ "$status" -eq 0 ]; then
  echo "GATE thalamus: PASS (total $((end - start))s elapsed)"
else
  echo "GATE thalamus: FAIL (pytest exit ${status})" >&2
fi
exit "$status"
