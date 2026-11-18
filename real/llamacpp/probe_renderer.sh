#!/usr/bin/env bash
# aion/real/llamacpp/probe_renderer.sh — SEAT A: the Interface Layer's voice.
#
# Renders formal envelopes to prose for the human. Slot profile: LATENCY is
# tolerable (seconds), prose quality is the requirement, and — structurally, not
# by model choice — it must not reason: it sees only what the CEN hands it.
#
# Proves, on this box, that the seat EXISTS on Vulkan: the official Mistral
# Q4_K_M GGUF loads into VRAM, its chat template renders, and it produces prose
# at a measured TTFT and decode rate. The one open question for this seat is
# architectural (Mistral3ForConditionalGeneration is a 2512-vintage arch): if
# llama.cpp could not load it, the load log is the measurement and the verdict is
# RED with that log — which is a real answer, not a failure of the probe.
#
# Usage: bash probe_renderer.sh            (locks the GPU for its whole run)
#        JSON_OUT=/path.json bash probe_renderer.sh
set -uo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
gpu_exec "$@"

WEIGHTS=$AION_MODELS/renderer/Ministral-3-8B-Instruct-2512-Q4_K_M.gguf
PORT=${PORT:-8081}
LOG=${LOG:-/tmp/aion-probe-renderer.log}
JSON_OUT=${JSON_OUT:-/tmp/aion-probe-renderer.json}
CTX=16384
export JSON_OUT

head1 "SEAT A — RENDERER (Ministral-3-8B-Instruct-2512, Q4_K_M)"
ver=$("$LLAMA_SERVER" --version 2>&1 | head -1)
devs=$("$LLAMA_SERVER" --list-devices 2>&1 | grep -E 'Vulkan[0-9]' | head -3)
say "binary   : $LLAMA_SERVER"
say "version  : $ver"
say "devices  : $devs"
if [ ! -s "$WEIGHTS" ]; then
  echo "SKIP seat A renderer: weights absent ($WEIGHTS) — the gate never downloads"
  exit 0
fi
say "weights  : $WEIGHTS ($(stat -c %s "$WEIGHTS") bytes)"
say "gpu lock : $GPU_LOCK (held for this whole phase)"

vram_idle=$(vram_mb)
"$LLAMA_SERVER" -m "$WEIGHTS" \
  -ngl 99 -c "$CTX" -fa on -ctk q8_0 -ctv q8_0 \
  --host 127.0.0.1 --port "$PORT" --jinja -np 1 --temp 0.5 \
  > "$LOG" 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null; wait $SRV 2>/dev/null' EXIT

if ! serve_wait "$PORT" "$LOG" "$SRV" 300; then
  echo "RENDERER Ministral-3-8B-Instruct-2512 Q4_K_M: RED — the server did not come up"
  echo "  log: $LOG (tail below)"
  tail -25 "$LOG" | sed 's/^/  | /'
  exit 1
fi
vram_loaded=$(vram_mb)
say "loaded   : vram ${vram_loaded} MiB (before load: ${vram_idle} MiB, ctx ${CTX}, KV q8_0)"

head1 "probe: sustained 300-token completion (the rate is measured over >=200 generated)"
# The length instruction is deliberate: a one-line prompt makes the model stop at
# EOS, and a decode rate measured over 51 tokens is a burst, not a rate.
out=$(python3 "$PROBE_PY" --base "http://127.0.0.1:$PORT" --model ministral \
        --max-tokens 300 --temperature 0.5 --label renderer-text \
        --prompt "Write a 200-word technical explanation, in continuous prose and no bullet points, of how a neural-ODE regulator differs from a PID controller.")
printf '%s\n' "$out" > "$JSON_OUT"
echo "$out"

python3 - "$vram_loaded" "$vram_idle" <<'PY'
import json, os, sys
loaded, idle = int(sys.argv[1]), int(sys.argv[2])
r = json.load(open(os.environ["JSON_OUT"]))
ttft, dec, tok = r.get("ttft_ms"), r.get("decode_tok_s"), r.get("completion_tokens")
vram = r.get("vram_after_mb", loaded)
ok = bool(r.get("text")) and ttft is not None and (dec or 0) > 1
print()
print("QUALITATIVE ANSWER (verbatim, first 400 chars):")
print("  " + (r.get("text") or "<none>")[:400].replace("\n", "\n  "))
print()
print("RENDERER Ministral-3-8B-Instruct-2512 Q4_K_M: %s — TTFT %s ms, decode %s tok/s, "
      "%s tok generated, VRAM %s MiB (load +%s over idle)"
      % ("GREEN" if ok else "RED", ttft, dec, tok, vram, vram - idle))
PY
status=$?

kill $SRV 2>/dev/null; wait $SRV 2>/dev/null
sleep 2
say "vram after release: $(vram_mb) MiB"
exit $status
