#!/usr/bin/env bash
# aion/real/llamacpp/lib.sh — what the three seat probes share.
#
# Sourced, never run. It answers three questions so the probes do not each
# invent an answer:
#
#   1. WHERE IS llama.cpp?  A pinned Vulkan build, resolved in one order:
#      $AION_LLAMA_BIN  >  /opt/llama.cpp-v1.0.0/bin  >  llama-server on PATH.
#      The pinned build is what seat-configs.md documents; the source build is
#      scripts/build-llamacpp.sh. A probe that silently used a different
#      llama.cpp would make every number below unattributable, so the probe
#      PRINTS the binary and its version it used.
#   2. WHERE ARE THE WEIGHTS?  $AION_MODELS (default: aion/models/), gitignored.
#      A seat whose weights are absent is SKIPPED, never downloaded: the gate
#      this feeds is opt-in and must never pull 14 GB by surprise.
#   3. WHO HOLDS THE GPU?  ONE lock, /workspace/aion/models/.gpu.lock, held for
#      a whole load+serve+probe phase and released between phases. On this box a
#      second model can OOM a 16 GB card in the middle of a measurement, so the
#      lock is taken by RE-EXEC at the top of each probe: the probe's own pid
#      becomes the flock holder and the shell that dies on an error path also
#      releases it.

set -uo pipefail

AION_REAL_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
AION_LANE=$(cd "$AION_REAL_DIR/../.." && pwd)          # .../aion
AION_MODELS=${AION_MODELS:-$AION_LANE/models}
GPU_LOCK=${AION_GPU_LOCK:-$AION_MODELS/.gpu.lock}
GPU_LOCK_TIMEOUT=${AION_GPU_LOCK_TIMEOUT:-3600}
PROBE_PY=$AION_REAL_DIR/openai_probe.py
# VRAM_USED — the AMD card's VRAM counter, resolved by DRIVER, never by index.
# The container rebuild re-enumerated the cards (MEASURED, ledger #1073): card1 is
# the i915 A770 now and exposes no mem_info_vram_used, so the hardcoded index made
# every probe below print 0 MiB. The driver is the stable name; the index is not.
vram_used_path() {
  local d
  for d in /sys/class/drm/card*/device; do
    [ "$(sed -n 's/^DRIVER=//p' "$d/uevent" 2>/dev/null)" = amdgpu ] || continue
    printf '%s\n' "$d/mem_info_vram_used"
    return 0
  done
  return 1
}

# No amdgpu card bound: keep the old path so vram_mb() still answers 0 rather than
# reading an empty variable (a probe's VRAM line is a note, not the measurement).
VRAM_USED=$(vram_used_path) || VRAM_USED=/sys/class/drm/card1/device/mem_info_vram_used

resolve_llama_bin() {
  if [ -n "${AION_LLAMA_BIN:-}" ]; then
    printf '%s\n' "$AION_LLAMA_BIN"
  elif [ -x /opt/llama.cpp-v1.0.0/bin/llama-server ]; then
    printf '%s\n' /opt/llama.cpp-v1.0.0/bin
  else
    local p
    p=$(command -v llama-server 2>/dev/null) || return 1
    printf '%s\n' "$(dirname "$p")"
  fi
}

LLAMA_BIN=$(resolve_llama_bin) || {
  echo "aion: no llama-server found (set AION_LLAMA_BIN, or run scripts/build-llamacpp.sh)" >&2
  exit 3
}
LLAMA_SERVER=$LLAMA_BIN/llama-server

# gpu_exec <probe-args...> — hold the GPU for this whole process.
# Re-exec (not a subshell) so the lock is released by process exit on EVERY
# path, including the ones that `set -u` and a failing curl take.
gpu_exec() {
  if [ "${AION_GPU_LOCKED:-0}" = "1" ]; then return 0; fi
  export AION_GPU_LOCKED=1
  mkdir -p "$(dirname "$GPU_LOCK")"
  exec flock -w "$GPU_LOCK_TIMEOUT" "$GPU_LOCK" bash "$0" "$@"
}

vram_mb() {
  local b
  b=$(cat "$VRAM_USED" 2>/dev/null) || { echo 0; return; }
  echo $(( b / 1048576 ))
}

# serve_wait <port> <logfile> — block until the endpoint answers /health.
# Returns nonzero (and leaves the log for the caller to print) if the server
# died, which is how the unknown-architecture seat reports its refusal instead
# of hanging for a minute.
serve_wait() {
  local port=$1 log=$2 pid=$3 deadline=$(( SECONDS + ${4:-240} ))
  while [ "$SECONDS" -lt "$deadline" ]; do
    if ! kill -0 "$pid" 2>/dev/null; then return 1; fi
    if curl -fsS --max-time 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then return 0; fi
    if curl -fsS --max-time 2 "http://127.0.0.1:$port/v1/models" >/dev/null 2>&1; then return 0; fi
    sleep 1
  done
  return 1
}

say()  { printf '  %s\n' "$*"; }
head1() { printf '\n== %s\n' "$*"; }
