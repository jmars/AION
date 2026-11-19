#!/usr/bin/env bash
# GATE: aion/scripts/check-dmn-feed.sh — Phase 4, the DMN's memory feed (edges 10/11).
#
# The claim: the DMN's association role is a real dataflow edge, not a stub. Every
# waking tick retrieves the store's top-k for ITS OWN context key (cosine
# similarity only -- never importance-ranked, P23's selection ban), decodes the
# hits through the cortical codec's metadata into the material the generator is
# conditioned on, carries the used slot ids on the DMN's record, and reconsolidates
# what it used with the context of that use (access is a WRITE: decode, blend,
# re-encode, overwrite, epoch++), with the R4 guards deciding every blend.
#
# Stage 1 runs the driver, tests/dmn/gate.py: one seeded 220-tick session on an
# ingested L2 store, printing and asserting
#   (a) RETRIEVE / DECODE / CARRY   real slot ids on the record, one material line
#                                   per id, every id a slot in the store;
#   (b) RECONSOLIDATION             the session rewrites memory, residue == 0 per
#                                   reduction, the working set does not grow;
#   (c) THE SELECTION BAN (P23)     the feed ranks by similarity on a store built
#                                   to break it, and the priority-weighted ranking
#                                   that would break it is printed beside it;
#   (d) THE DIVERSITY PRINT         retrieved-set concentration, REPORTED, never
#                                   gated -- P23 is a property the record reports.
#
# Stage 2 runs the same claims at unit grain (pytest tests/dmn): the codec is the
# fold the ingest path writes with, the blend-SNR floor rejects an unrelated
# context, the rate limit caps rewriting, a blend does not bump the global epoch
# clock, and the live seat's prompt carries the material.
#
# CPU tier ONLY: no network, no model endpoint, no container, no GPU, no download.
# Exit status: 0 only if both stages passed.
#
# BUDGET: MEASURED 2026-11-19 on this box -- 4 s for the driver (one 220-tick
# session, the e2e's per-cycle budget) and 2 s for the suite: 6 s total.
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

echo "== [1/2] the seeded session: retrieve, decode, carry, reconsolidate =="
"$PY" tests/dmn/gate.py
status=$?
if [ "$status" -ne 0 ]; then
  echo
  echo "GATE dmn-feed: FAIL at the driver (exit ${status})" >&2
  exit "$status"
fi

echo
echo "== [2/2] pytest tests/dmn =="
"$PY" -m pytest tests/dmn -q -p no:cacheprovider
status=$?
end=$(date +%s)

echo
if [ "$status" -eq 0 ]; then
  echo "GATE dmn-feed: PASS (total $((end - start))s elapsed)"
else
  echo "GATE dmn-feed: FAIL (pytest exit ${status})" >&2
fi
exit "$status"
