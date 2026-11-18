#!/usr/bin/env bash
# aion/scripts/check-real-llamacpp.sh — THE REAL-TIER GATE (OPT-IN, never in check.sh)
#
# What it proves: on THIS box, the llama.cpp-Vulkan seat family really serves the
# models the plan's roster names, with numbers attached — the renderer's prose, the
# DMN's vision path, and the CEN's fuzzy-request-to-strict-goal translation, which
# is judged by the REAL axiom core (the emitted goal must parse and answer there,
# not merely look like Prolog).
#
# THE ROSTER (plan REVISION 7): renderer + DMN + CEN, all three on the same
# llama.cpp/Vulkan stack with Q4_K_M weights and q8_0 KV. SenseNova-Loop-9B is NOT
# a seat: it was dropped from the roster after its bring-up measured no vLLM path,
# a llama.cpp arch refusal ('sensenova_loop'), a GATED official repo, one open
# mirror that was numerically wrong by +1.0 on all 81 norm tensors, and 0.6-0.8
# tok/s at a ~10k context ceiling — the record lives in memory node
# handoff-aion-cen-seat-result, not in this gate.
#
# WHAT IT DELIBERATELY NEVER DOES:
#   * It never downloads. The three seats' weights are ~16 GB; a gate that pulls
#     them is a gate nobody can run on a metered link, and worse, one that cannot
#     fail for the right reason. Weights absent => it probes the seats that are
#     present and SKIPS the rest with one line. Nothing present => one skip line,
#     exit 0.
#   * It never runs inside aion/check.sh (the lane gate stays CPU-only and fast,
#     per plan decision Q4: real-tier gates stay opt-in).
#   * It never runs two seats at once: each probe takes
#     /workspace/aion/models/.gpu.lock for its own load+serve+probe phase and
#     releases it between seats, so it can share the card with another worker.
#
# Usage (from the repo root):
#   bash aion/scripts/check-real-llamacpp.sh
#   AION_LLAMA_BIN=/opt/llama.cpp-v1.0.0/bin ...   (the pinned Vulkan build)
#   SEATS="renderer dmn" ...                       (probe only some seats)
#   SEATS="cen" ...                                (the CEN seat alone)
#
# Exit status: 0 when every PRESENT seat probed GREEN (or was skipped); nonzero
# when one failed. A RED here is a fact about this box, not a flake: read the
# per-seat verdict line and the log it names.
set -uo pipefail

LANE=$(cd "$(dirname "$0")/.." && pwd)
REAL=$LANE/real/llamacpp
MODELS=${AION_MODELS:-$LANE/models}
SEATS=${SEATS:-renderer dmn cen}
ulimit -n 16384 2>/dev/null || true

weights_for() {
  case $1 in
    renderer) echo "$MODELS/renderer/Ministral-3-8B-Instruct-2512-Q4_K_M.gguf" ;;
    dmn)      echo "$MODELS/dmn/Qwen3-VL-8B-Instruct-Q4_K_M.gguf $MODELS/dmn/mmproj-F16.gguf" ;;
    cen)      echo "$MODELS/cen-r1/DeepSeek-R1-Distill-Llama-8B-Q4_K_M.gguf" ;;
  esac
}

present=0
for seat in $SEATS; do
  for f in $(weights_for "$seat"); do [ -s "$f" ] && present=$((present + 1)); done
done

if [ "$present" -eq 0 ]; then
  echo "SKIP real-llamacpp: no seat weights under $MODELS (renderer/, dmn/, cen-r1/) — this gate never downloads (see real/llamacpp/seat-configs.md for the URLs)"
  exit 0
fi

LLAMA_BIN=${AION_LLAMA_BIN:-}
if [ -z "$LLAMA_BIN" ] && [ -x /opt/llama.cpp-v1.0.0/bin/llama-server ]; then
  LLAMA_BIN=/opt/llama.cpp-v1.0.0/bin
fi
if [ -z "$LLAMA_BIN" ] && command -v llama-server >/dev/null 2>&1; then
  LLAMA_BIN=$(dirname "$(command -v llama-server)")
fi
if [ -z "$LLAMA_BIN" ] || [ ! -x "$LLAMA_BIN/llama-server" ]; then
  echo "FAIL real-llamacpp: no llama-server (set AION_LLAMA_BIN or run real/llamacpp/build-llamacpp.sh)" >&2
  exit 3
fi
export AION_LLAMA_BIN=$LLAMA_BIN

echo "real-llamacpp gate — llama.cpp: $LLAMA_BIN/llama-server"
echo "real-llamacpp gate — weights : $MODELS"
echo "real-llamacpp gate — seats   : $SEATS   (one GPU lock: $MODELS/.gpu.lock)"

rc=0
failed=""
for seat in $SEATS; do
  case $seat in
    renderer) script=$REAL/probe_renderer.sh ;;
    dmn)      script=$REAL/probe_dmn.sh ;;
    cen)      script=$REAL/probe_cen.sh ;;
    *) echo "real-llamacpp gate: unknown seat '$seat'" >&2; rc=2; continue ;;
  esac
  bash "$script"
  st=$?
  if [ "$st" -ne 0 ]; then rc=$st; failed="$failed $seat"; fi
done

echo
if [ "$rc" -eq 0 ]; then
  echo "check-real-llamacpp.sh: PASS — every present seat answered (see the per-seat verdict lines above)"
else
  echo "check-real-llamacpp.sh: FAIL (exit $rc) — failed seat(s):$failed" >&2
fi
exit "$rc"
