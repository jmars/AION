#!/usr/bin/env bash
# GATE: aion/scripts/check-memory.sh — Phase 1 (memory codec + fuzzy search + Prolog cache).
#
# Stage 1 PRINTS the measured SWI tabling-invalidation semantics (plan R5/R7:
# settled by measurement, not by docs) and the fallback tier the server ships.
# Stage 2 runs the pytest suite that consumes that measurement:
#   (a) THE INVALIDATION TEST — a stale tabled answer is never served
#   (b) TABLING MICROBENCH   — warm ground query >= 100x the cold solve
#   (c) recall@10 >= 0.9      through codecs + search on the fixture corpus
#   (d) reconsolidation rate limit and blend-SNR threshold honoured
# Exit status is pytest's: nonzero on any failure.
#
# CPU-only, seeded, no network, no container, no model download.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 2

PY="${PYTHON:-python3}"
# The gate spawns a swipl process per test; the soft fd limit is 1024 on a busy host.
ulimit -n 16384 2>/dev/null || true
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONHASHSEED=0

command -v swipl >/dev/null 2>&1 || { echo "check-memory: swipl not on PATH" >&2; exit 2; }

echo "== [1/2] SWI tabling-invalidation probe (MEASUREMENT, printed for the record) =="
"$PY" tests/memory/probe_swi_invalidation.py || exit $?

echo
echo "== [2/2] pytest aion/tests/memory =="
start=$(date +%s)
"$PY" -m pytest tests/memory -q -p no:cacheprovider -s
status=$?
end=$(date +%s)

echo
if [ "$status" -eq 0 ]; then
  echo "GATE memory: PASS ($((end - start))s elapsed)"
else
  echo "GATE memory: FAIL (pytest exit ${status}, $((end - start))s elapsed)" >&2
fi
exit "$status"
