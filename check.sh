#!/usr/bin/env bash
# aion/check.sh — THE LANE GATE: every phase gate in dependency order.
#
#   Phase 0  bus + routing guard + payload classifier + stub topology (golden hash)
#   Phase 0  insertion guard: the Lean-compiled klambda validator
#   Phase 1  memory codecs + fuzzy search + SWI tabling invalidation (measured)
#   Phase 2  CEN translation loop over tabled Prolog, residue == 0 per reduction
#   Phase 3  calibrated Judge + Neural ODE regulator (ECE, phase plane, stiffness)
#   Phase 4  end-to-end: wake -> sleep -> wake, free energy, G1-G4, M1-M7
#   Phase 4  world wiring: the daytime image edge through the ODE's admission, the
#            relay's TIMER/ALARM intakes, the early wake, the effector subscription
#            with a bounded journal, and the load vector's provenance
#   Phase 4  dmn-feed: the DMN's association edge -- retrieve by the context key,
#            decode, carry the used ids, reconsolidate on use, P23's selection ban
#   Phase 4  dream: the DMN's sleeping half -- the day's text + images replayed with
#            thinking ON, the CEN's verify-and-promote as the only door to memory
#   Phase 4  thalamus: the event/attention layer (latency, ordering, arousal,
#            timers, alarms, the vital class, topology + residue unchanged)
#   Phase 4  drain: the flat-cost gate -- the working set bounded and non-growing
#            across a long multi-cycle run, no free-energy ratchet, the P23 report
#   Phase 4  effector: the Cmd interpreter -- the three-shape whitelist, parsed
#            fail-closed, results to the blackboard and never back into the loop
#
# Exit status: nonzero on the FIRST failing gate. Nothing is skipped to make the
# run look green, and nothing here needs the network, a model endpoint, a
# container or a GPU: this is the CPU tier.
#
# `bash aion/scripts/check-e2e.sh` is the ONE-command form (it re-runs the chain
# itself); this script exists because a lane's door should be at the top level.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT" || exit 2

PY="${PYTHON:-python3}"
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

gate() {
  step=$((step + 1))
  echo
  echo "########## [${step}] $1 ##########"
  local began
  began=$(date +%s)
  shift
  bash "$@"
  local status=$?
  local ended
  ended=$(date +%s)
  if [ "$status" -ne 0 ]; then
    echo "check.sh: FAILED at gate ${step} (exit ${status}, $((ended - began))s)" >&2
    echo "check.sh: total $((ended - start))s" >&2
    exit "$status"
  fi
  echo "########## [${step}] PASS ($((ended - began))s) ##########"
}

gate "Phase 0 bus"            scripts/check-bus.sh
gate "Phase 0 insertion guard" scripts/check-lean-guard.sh
gate "Phase 1 memory"         scripts/check-memory.sh
gate "Phase 2 CEN"            scripts/check-cen.sh
gate "Phase 3 regulator"      scripts/check-regulator.sh

# THE SHEN FORK IS CONDITIONAL ON PURPOSE. Its gate builds a real shen-scheme on a
# real Chez Scheme the first time (~6-12 min) and needs the network for that first
# bootstrap; after that it is incremental and offline. The lane gate stays fast and
# offline by default, so it runs check-shen.sh only when the fork has been built or
# when AION_WITH_SHEN=1 asks for it explicitly (README: "The shen-scheme fork").
SHEN_EXTERNAL="${AION_SHEN_EXTERNAL:-$ROOT/.external}"
# Keyed on the BUILD, not on one env var: an explicit AION_SHEN_FORK checkout, a
# custom AION_SHEN_EXTERNAL cache, or whatever extract directory the bootstrap
# made inside that cache all count, so a custom cache never silently skips the gate.
SHEN_BUILT=no
if [ -n "${AION_SHEN_FORK:-}" ] && [ -x "$AION_SHEN_FORK/_build/bin/shen-scheme" ]; then
  SHEN_BUILT=yes
else
  for shen_exe in "$SHEN_EXTERNAL"/*/_build/bin/shen-scheme; do
    if [ -x "$shen_exe" ]; then SHEN_BUILT=yes; break; fi
  done
fi
if [ "${AION_WITH_SHEN:-0}" = "1" ] || [ "$SHEN_BUILT" = "yes" ]; then
  gate "Phase 0 live insertion guard (shen-scheme fork)" scripts/check-shen.sh
else
  echo
  echo "########## [skip] Phase 0 live insertion guard — the fork is not built"
  echo "  build it once with: bash aion/scripts/check-shen.sh   (or AION_WITH_SHEN=1)"
  echo "  README: \"The shen-scheme fork — the live insertion guard\" ##########"
fi

AION_E2E_SKIP_CHAIN=1 gate "Phase 4 end-to-end" scripts/check-e2e.sh

# THE WORLD-WIRING GATE IS UNCONDITIONAL AND AFTER THE E2E. It drives the same
# World the e2e does, with the four wiring pieces supplied: the daytime image edge
# (a reference through the ODE's admission into the DMN), the relay's TIMER and
# ALARM intakes, the early wake, the effector subscription (refusals flowing, the
# journal bounded), and the load vector's provenance. Every claim is additive: an
# unwired world is what the gates above already measure. ~25 s.
gate "Phase 4 world wiring"   scripts/check-world.sh

# THE DMN MEMORY FEED'S GATE IS UNCONDITIONAL AND AFTER THE E2E. It drives one
# 220-tick session on an ingested store and asserts the association edge (retrieve
# by the context key, decode, carry the used ids, reconsolidate on use, P23's
# selection ban) -- so it means something only once the loop above is green.
# Seconds (MEASURED 6 s), and it is the gate the feed's own suite rides.
gate "Phase 4 DMN memory feed"  scripts/check-dmn-feed.sh

# THE DREAM'S GATE IS UNCONDITIONAL AND AFTER THE FEED, because the dream is the
# feed's OTHER half: it replays the day's material through the DMN with thinking ON
# and enters memory only through the CEN's verify-and-promote, reconsolidating what
# it used through the same feed. It means something only once the loop and the feed
# above are green. ~14 s.
gate "Phase 4 dream (the DMN's sleeping half)" scripts/check-dream.sh

# THE THALAMUS GATE IS UNCONDITIONAL AND LAST, on purpose: it re-runs the stub
# loop's golden hash (the topology claim) and then asserts the event/attention
# layer's own eight claims. Seconds, and it depends on everything above it.
gate "Phase 4 thalamus"       scripts/check-thalamus.sh

# THE DRAIN GATE IS UNCONDITIONAL AND LAST. It is the lane's longest gate (a
# seeded 10-cycle series, ~3 minutes: see the script's header for the levers), and
# it is the one that can only mean something once everything above it is green --
# a flat working set on a broken loop is not a measurement.
gate "Phase 4 drain (flat cost)" scripts/check-drain.sh

# THE EFFECTOR GATE IS UNCONDITIONAL AND AFTER THE DRAIN. It consumes what the
# loop above emits -- the `effector` channel's one admitted edge, CEN->EFFECTOR:CMD
# -- so it means something only once a loop is producing them. Seconds, and the
# only gate that asserts anything was ever ACTED on.
gate "Phase 4 effector (the Cmd interpreter)" scripts/check-effector.sh

end=$(date +%s)
echo
echo "aion/check.sh: ALL GATES PASS ($((end - start))s)"
