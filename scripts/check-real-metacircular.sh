#!/usr/bin/env bash
# aion/scripts/check-real-metacircular.sh — THE REAL-TIER METACIRCULAR GATE (OPT-IN)
#
# This gate is never part of aion/check.sh (the lane gate stays CPU-only, fast and
# offline). It proves one thing ALWAYS, and then one of two more depending on the
# mode:
#
#   (always, first)   THE SCOPE CHECK — run 3's three arms (AION_MC_EMBEDDER,
#                     AION_MC_DREAM, AION_MC_IMAGES) are FAIL-CLOSED: a flag set
#                     with the thing it names absent is a loud typed error naming
#                     it, in the arms' order, never a silent fallback. It needs no
#                     weights, no seat and no GPU, so it runs BEFORE the weights
#                     test below — which is the only way this gate proves anything
#                     on a box that has not fetched the models.
#
#   AION_MC_QUICK=1   THE SMOKE REDUCTION. Brings the DMN (:8082) and CEN (:8083)
#                     up under the GPU lock and runs ONE live reduction end to
#                     end — DMN emits, Jev scores, the ODE gates, the CEN
#                     translates to ONE Prolog goal, the axiom core answers, the
#                     invariant seeds the DMN, and POST-REDUCTION RESIDUE == 0.
#                     This is the wiring check, and it is the only mode that
#                     loads a model.
#
#   (default)         THE RESULTS CHECK. Does NOT run the ladder: a run is an
#                     EVENT (1–3 h of GPU), not a gate. It reads
#                     real/metacircular/results.json and checks the protocol's
#                     acceptance: the file cites real/metacircular/pre-registration-2.md
#                     and carries ITS frozen band table; every band M1–M7 is MET,
#                     or its violation is RECORDED with a dump that exists on
#                     disk; every tripped stop condition has its dump; the honesty
#                     fields are present. A band violated with nothing recording
#                     it is the one FAIL.
#
# WHAT IT NEVER DOES:
#   * It never downloads. No seat weights => one SKIP line, exit 0 (the URLs are
#     in real/llamacpp/seat-configs.md; fetching 16 GB is a human's move).
#   * It never runs inside aion/check.sh, and it never runs two seats at once
#     beside the protocol's VRAM rule: dmn+cen (~13.2 GiB) fit; the renderer
#     (~6.0) is brought up ON DEMAND by the run, never beside them.
#   * It never re-tunes a band. The bands live in the frozen protocol
#     (real/metacircular/pre-registration-2.md for run 2) and in the harness's
#     BANDS table; this gate only reads verdicts, and it FAILS a results file
#     that cites any other protocol or records any other band table.
#
# Usage (from the repo root):
#   AION_MC_QUICK=1 bash aion/scripts/check-real-metacircular.sh   # the smoke
#   bash aion/scripts/check-real-metacircular.sh                   # the results
#   AION_MC_OUT=/path/to/run bash aion/scripts/check-real-metacircular.sh
#
# Exit status: 0 = PASS (or SKIP: no weights); nonzero = FAIL, with the reason
# on stderr. A RED here is a fact about this box or about the run's results, not
# a flake.
set -uo pipefail

LANE=$(cd "$(dirname "$0")/.." && pwd)
MC=$LANE/real/metacircular
MODELS=${AION_MODELS:-$LANE/models}
OUT=${AION_MC_OUT:-$MC}
ulimit -n 16384 2>/dev/null || true
export PYTHONPATH="$LANE${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1

# THE SCOPE CHECK RUNS FIRST AND NEEDS NOTHING (see the header). Offline: the
# "down" endpoints it arms are closed loopback ports.
echo "real-metacircular gate — MODE scope (offline: the three run-3 arms fail closed; no seat, no weight, no model)"
python3 "$MC/harness.py" --check
rc=$?
if [ "$rc" -ne 0 ]; then
  echo "check-real-metacircular.sh: FAIL (exit $rc) — an armed scope arm did not name what it is missing" >&2
  exit "$rc"
fi
echo

weights_for() {
  case $1 in
    renderer) echo "$MODELS/renderer/Ministral-3-8B-Instruct-2512-Q4_K_M.gguf" ;;
    dmn)      echo "$MODELS/dmn/Qwen3-VL-8B-Instruct-Q4_K_M.gguf $MODELS/dmn/mmproj-F16.gguf" ;;
    cen)      echo "$MODELS/cen-r1/DeepSeek-R1-Distill-Llama-8B-Q4_K_M.gguf" ;;
  esac
}

missing=""
for seat in renderer dmn cen; do
  for f in $(weights_for "$seat"); do
    [ -s "$f" ] || missing="$missing $seat"
  done
done
if [ -n "$missing" ]; then
  echo "SKIP real-metacircular: seat weights absent for$(echo "$missing" | tr ' ' '\n' | sort -u | tr '\n' ' ')— this gate never downloads (real/llamacpp/seat-configs.md has the URLs)"
  exit 0
fi

if [ "${AION_MC_QUICK:-0}" = "1" ]; then
  echo "real-metacircular gate — MODE quick (the smoke reduction; dmn+cen under $MODELS/.gpu.lock)"
  python3 "$MC/harness.py" --quick --out "$OUT" --ticks "${AION_MC_QUICK_TICKS:-16}"
  rc=$?
  if [ "$rc" -ne 0 ]; then
    echo "check-real-metacircular.sh: FAIL (exit $rc) — the smoke reduction did not complete; see the trace above and $OUT/dumps/smoke.json" >&2
    exit "$rc"
  fi
  echo
  echo "check-real-metacircular.sh: PASS — one live end-to-end reduction, residue 0 (see the MEASURED chain line above)"
  exit 0
fi

echo "real-metacircular gate — MODE results ($OUT/results.json; the ladder is NOT re-run)"
python3 "$MC/harness.py" --verify --out "$OUT"
rc=$?
echo
if [ "$rc" -eq 0 ]; then
  echo "check-real-metacircular.sh: PASS — every band is met or its violation is recorded with a dump"
else
  echo "check-real-metacircular.sh: FAIL (exit $rc) — a band is violated with no recorded trip/dump, or the results file is missing/incomplete" >&2
fi
exit "$rc"
