#!/usr/bin/env bash
# GATE: aion/scripts/check-effector.sh — the effector, the ONE actuation surface.
#
# The claim: the loop's Cmd envelopes (the `effector` channel's only edge,
# CEN->EFFECTOR:CMD) are consumed by a host-side interpreter that understands
# EXACTLY three command shapes -- (read-file "PATH"), (http-get "URL"),
# (prolog-query "GOAL") -- parses them fail-closed, and refuses everything else
# with a reason rather than an act.
#
# What the suite (tests/effect) proves, one claim per test:
#   (a) THE WHITELIST IS EXACTLY THREE HEADS, and every malformation the envelope
#       layer can hand over is refused with a reason and no crash (unparsable
#       text, wrong arity, bare atom where a string belongs, a quoted head, a
#       nested argument, the loop's own (emit slot-N) shape);
#   (b) read-file RESOLVES INSIDE THE ROOT -- traversal, absolute paths, and a
#       symlink that points out of the tree are refused; a link that stays inside
#       is read;
#   (c) http-get IS REFUSE-ALL BY DEFAULT -- an empty allowlist never reaches the
#       transport, an allowed prefix runs against an OFFLINE STUB, a URL outside
#       every prefix / a non-http(s) scheme / a ".." segment are refused, and a
#       transport failure is a refusal;
#   (d) prolog-query IS READ-ONLY -- every write/load shape is refused BEFORE the
#       engine sees it, a stub engine that would notice any non-query attribute is
#       not reached for anything else, and against the REAL engine on a fixture
#       axiom set a read works and the working set is unchanged afterwards;
#   (e) RESULTS GO TO THE SHARED WORKSPACE with provenance (command id, envelope
#       id, producer, outcome), never back into the loop as an envelope;
#   (f) ONE LOOP INTEGRATION: a stub publishing REAL envelope shapes through the
#       REAL bus into the executor -- one executed, one refused, nothing published
#       back and no second subscriber, plus the routing guard refusing a
#       restricted-tagged CMD before the executor is involved.
#
# CPU tier ONLY: no network, no model endpoint, no container, no GPU. The http
# shape is exercised against a stub and the refuse path, never a live fetch.
#
# CNC_GATE_QUICK=1 is accepted for the runner's uniform interface and changes
# nothing here: this gate has ONE path and it IS the quick path (MEASURED 1.6 s
# for 52 tests on this box). There is no slow tier to skip.
#
# Exit status: 0 only if the suite passed.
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
# One stage spawns a real swipl; the soft fd limit on this box is 1024.
ulimit -n 16384 2>/dev/null || true

start=$(date +%s)

# The real-engine stage needs the engine it names; say so up front rather than
# letting a pytest fixture fail with a spawn traceback.
if ! command -v swipl >/dev/null 2>&1; then
  echo "GATE effector: FAIL — swipl is not on PATH (the read-only claim runs the real engine)" >&2
  exit 3
fi
echo "swipl: $(swipl --version 2>&1 | head -1)"

echo
echo "== [1/1] pytest tests/effect — the whitelist, the three shapes, the refusals =="
"$PY" -m pytest tests/effect -q -p no:cacheprovider
status=$?
end=$(date +%s)

echo
if [ "$status" -eq 0 ]; then
  echo "GATE effector: PASS (total $((end - start))s elapsed)"
else
  echo "GATE effector: FAIL (pytest exit ${status})" >&2
fi
exit "$status"
