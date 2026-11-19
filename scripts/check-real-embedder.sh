#!/usr/bin/env bash
# aion/scripts/check-real-embedder.sh — THE REAL-EMBEDDER GATE (OPT-IN, never in check.sh)
#
# What it proves: the Judge's calibration, measured on the DMN's OWN features
# (Qwen3-VL-8B's last hidden state, 4096-d, over llama-server's /v1/embeddings)
# against the hash stub it has been measured on so far — same corpus, same splits,
# same training/fitting procedure, printed side by side with interval widths.
# That table is the unit's deliverable (`real/llamacpp/embed_bench.py`); everything
# else here exists to make it honest: a live server, one bounded GPU phase, and a
# teardown even when the middle fails.
#
# WHY IT IS OPT-IN. It needs the 5 GB DMN weights and the GPU: it is a REAL-tier
# gate. The CPU tier keeps HashEmbedder as the Judge's default, and nothing chains
# this (check.sh is w-eff's this wave; no gate calls this script).
#
# WHAT IT DELIBERATELY NEVER DOES:
#   * It never downloads. Weights absent => one SKIP line, exit 0 (the sibling
#     gate's rule, for the same reason: a gate that pulls 5 GB cannot fail for the
#     right reason).
#   * It never falls back to hash when the endpoint misbehaves. The driver exits 2
#     and this gate turns red: a table with only the hash column would be a
#     comparison of one thing with itself.
#   * It never carries its own copy of the client or the corpus loader.
#     `embed_bench.py` IMPORTS the production `aion.judge.embedder.LlamaEmbedder`
#     and `aion.judge.calibration`, so a green here is a green for the shipped code
#     (the lesson `real/llamacpp/probe_cen.sh` already records).
#
# Usage (from anywhere):
#   bash aion/scripts/check-real-embedder.sh
#   PORT=8090 ...                 (the dedicated embeddings port; default 8084)
#   AION_EMBEDDER_BATCH=32 ...    (rows per request; default is the client's 64)
#   SEAT_CTX=8192 ...             (serve context; default 4096 — the fixture texts
#                                  are short, MEASURED mean 90 chars / max 289)
#
# Exit status: 0 iff the table was produced end to end (both feature sources, all
# three splits, finite numbers) and the offline seam suite is green; 1 when the
# server or the table failed; 2 when the real features were unavailable; 3 when
# llama.cpp is missing. A RED here is a fact about this box — read the line above
# it and the log it names.
set -uo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
LANE=$(cd "$HERE/.." && pwd)
PY=${PYTHON:-python3}
ulimit -n 16384 2>/dev/null || true

PORT=${PORT:-8084}
SEAT_CTX=${SEAT_CTX:-4096}
LOG=${LOG:-/tmp/aion-check-real-embedder-server.log}
JSON_OUT=${JSON_OUT:-/tmp/aion-embed-bench.json}
OFFLINE_SUITE=$LANE/tests/judge

# lib.sh gives us the pinned llama.cpp, the weights root, the ONE GPU lock,
# serve_wait and vram_mb; gpu_exec RE-EXECS this script under flock at the top, so
# the lock is released by process exit on EVERY path, the failing ones included.
# (Re-exec at the top, not mid-script: a second call lower down would re-run every
# stage above it.)
. "$LANE/real/llamacpp/lib.sh"
gpu_exec "$@"

echo "check-real-embedder gate — lane: $LANE"
say "server  : $LLAMA_SERVER ($("$LLAMA_SERVER" --version 2>&1 | head -1))"

WEIGHTS=$AION_MODELS/dmn/Qwen3-VL-8B-Instruct-Q4_K_M.gguf
if [ ! -s "$WEIGHTS" ]; then
  echo "SKIP real-embedder: the DMN's weights are absent ($WEIGHTS) — this gate never downloads (see real/llamacpp/seat-configs.md §2/§2.1)"
  exit 0
fi
say "weights : $WEIGHTS ($(stat -c %s "$WEIGHTS") bytes)"
say "gpu lock: $GPU_LOCK (held for this whole phase)"

# ---------------------------------------------------------------------------
# [1/2] the seam's OFFLINE contract: construction, both payload shapes, and every
# failure shape (typed error, bounded timeout, no fallback). No endpoint needed —
# so this stage is also the answer to "does the client fail loudly", which is the
# half of the seam a table cannot show.
# ---------------------------------------------------------------------------
echo
echo "== [1/2] offline: the embedder seam's fail-closed shape ($OFFLINE_SUITE) =="
PYTHONPATH="$LANE${PYTHONPATH:+:$PYTHONPATH}" \
  PYTHONDONTWRITEBYTECODE=1 \
  "$PY" -m pytest "$OFFLINE_SUITE" -q -p no:cacheprovider
offline_status=$?
if [ "$offline_status" -ne 0 ]; then
  echo
  echo "check-real-embedder.sh: FAIL (exit $offline_status) — the offline seam suite is red; a table measured through this client would not be measuring a fail-closed client" >&2
  exit "$offline_status"
fi

# ---------------------------------------------------------------------------
# [2/2] the real tier: one serve, one table, one teardown.
# ---------------------------------------------------------------------------
echo
echo "== [2/2] real tier: hash vs real ECE on the shared corpus and splits =="
vram_idle=$(vram_mb)
# THE SERVE LINE (§2.1 of seat-configs.md). --embeddings turns the seat into an
# embeddings endpoint; --pooling last is REQUIRED because this GGUF declares no
# pooling type (server log: "model default pooling_type is [-1], but [3] was
# specified"). Printed here as well as documented there, so the log that produced
# a table can be read back to the exact serving shape that produced it.
SERVE=("$LLAMA_SERVER" -m "$WEIGHTS" -ngl 99 -c "$SEAT_CTX" -fa on -ctk q8_0 -ctv q8_0
       --embeddings --pooling last --host 127.0.0.1 --port "$PORT" -np 1)
printf '  serve   :'; printf ' %q' "${SERVE[@]}"; printf '\n'

"${SERVE[@]}" > "$LOG" 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null; wait $SRV 2>/dev/null' EXIT

if ! serve_wait "$PORT" "$LOG" "$SRV" 300; then
  echo "check-real-embedder.sh: FAIL — the embeddings server did not come up; log: $LOG" >&2
  tail -25 "$LOG" | sed 's/^/  | /' >&2
  exit 1
fi
say "loaded  : vram $(vram_mb) MiB (before load: ${vram_idle} MiB; serve log: $LOG)"
say "pooling : $(grep -i -m1 'pooling_type' "$LOG" | sed 's/^[[:space:]]*//')"

AION_EMBEDDER_URL="http://127.0.0.1:$PORT" \
  "$PY" "$LANE/real/llamacpp/embed_bench.py" --base "http://127.0.0.1:$PORT" --json-out "$JSON_OUT"
bench_status=$?

vram_peak=$(vram_mb)
kill $SRV 2>/dev/null
wait $SRV 2>/dev/null
sleep 2
trap - EXIT
say "released: vram $(vram_mb) MiB (peak ${vram_peak} MiB)"

echo
if [ "$bench_status" -eq 0 ]; then
  echo "check-real-embedder.sh: PASS — the hash-vs-real ECE table was produced end to end (numbers: $JSON_OUT, serve log: $LOG)"
else
  case $bench_status in
    2) why="the real features were UNAVAILABLE (the driver refused to print a one-column table)" ;;
    1) why="the driver's end-to-end check failed (see the FAIL lines above)" ;;
    *) why="the driver exited $bench_status" ;;
  esac
  echo "check-real-embedder.sh: FAIL (exit $bench_status) — $why; serve log: $LOG" >&2
fi
exit "$bench_status"
