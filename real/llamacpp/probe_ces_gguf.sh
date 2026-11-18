#!/usr/bin/env bash
# aion/real/llamacpp/probe_ces_gguf.sh — SEAT C (BONUS, time-boxed): SenseNova-Loop-9B.
#
# WHY THIS IS WORTH 30 MINUTES: the plan's CEN seat is SenseNova-Loop-9B served via
# LightLLM or Transformers because its `sensenova_loop` architecture (B(B(h)) — 24
# shared layers executed twice) has no vLLM implementation. If llama.cpp CAN load a
# community GGUF of it, the CEN gets a cheap Vulkan option and a much simpler
# serving story on this box.
#
# WHAT A REFUSAL IS WORTH: llama.cpp answers an unknown architecture with a specific
# GGUF/arch error naming what it does not know. That error IS the measurement — the
# CEN stays on its custom-arch path, decided by evidence instead of by expectation.
# So this probe exits 0 when the model loads OR when llama.cpp refuses it by name,
# and nonzero only when something unexplained happened (a hang, an OOM, a crash).
#
# Usage: bash probe_ces_gguf.sh
set -uo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
gpu_exec "$@"

WEIGHTS=$AION_MODELS/ces-gguf-probe/SenseNova-Loop-9B-Q4_K_M.gguf
PORT=${PORT:-8083}
LOG=${LOG:-/tmp/aion-probe-ces.log}
OUT=${OUT:-/tmp/aion-probe-ces.json}
CTX=8192
export OUT

head1 "SEAT C (bonus) — SenseNova-Loop-9B community GGUF (looped arch, expected to refuse)"
say "binary   : $LLAMA_SERVER"
if [ ! -s "$WEIGHTS" ]; then
  echo "SKIP seat C ces-gguf-probe: weights absent ($WEIGHTS) — the gate never downloads"
  exit 0
fi
say "weights  : $WEIGHTS ($(stat -c %s "$WEIGHTS") bytes)"
say "gpu lock : $GPU_LOCK (held for this whole phase)"

vram_idle=$(vram_mb)
"$LLAMA_SERVER" -m "$WEIGHTS" \
  -ngl 99 -c "$CTX" -fa on -ctk q8_0 -ctv q8_0 \
  --host 127.0.0.1 --port "$PORT" --jinja -np 1 --temp 0.6 \
  > "$LOG" 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null; wait $SRV 2>/dev/null' EXIT

if ! serve_wait "$PORT" "$LOG" "$SRV" 300; then
  # The refusal is the finding: quote llama.cpp's own words, then classify.
  echo
  echo "llama.cpp refused to serve SenseNova-Loop-9B. llama.cpp's own words:"
  err=$(grep -i -m4 -E "error|unknown|unsupported|arch|not supported|invalid" "$LOG" | tr -s ' ')
  [ -n "$err" ] && printf '%s\n' "$err" | sed 's/^/  | /' || tail -15 "$LOG" | sed 's/^/  | /'
  if printf '%s' "$err" | grep -qi -E "unknown model architecture|unsupported|unknown architecture"; then
    echo
    echo "SENSENOVA GGUF: RED (EXPECTED) — llama.cpp does not know the sensenova_loop arch; the CEN stays on LightLLM/Transformers (plan risk R8). Log: $LOG"
    exit 0
  fi
  echo
  echo "SENSENOVA GGUF: RED (UNEXPLAINED) — no architecture refusal was printed; the log is the evidence. Log: $LOG"
  exit 1
fi

vram_loaded=$(vram_mb)
say "loaded   : vram ${vram_loaded} MiB (before load: ${vram_idle} MiB, ctx ${CTX})"
head1 "probe: 256-token completion (if the arch runs, this is a real number)"
python3 "$PROBE_PY" --base "http://127.0.0.1:$PORT" --model sensenova \
  --max-tokens 256 --temperature 0.6 --label ces-text \
  --prompt "In one sentence: what does it mean for the load on a system to be self-regulating?" > "$OUT"
cat "$OUT"
python3 - "$vram_loaded" "$vram_idle" <<'PY'
import json, os, sys
loaded, idle = int(sys.argv[1]), int(sys.argv[2])
r = json.load(open(os.environ["OUT"]))
ok = bool(r.get("text")) and (r.get("decode_tok_s") or 0) > 1
print()
print("SENSENOVA GGUF: %s — llama.cpp LOADED the looped arch; TTFT %s ms, decode %s tok/s, %s tok, VRAM %s MiB"
      % ("GREEN (unexpected — the looped arch runs on Vulkan)" if ok else "RED (loaded but produced no text)",
         r.get("ttft_ms"), r.get("decode_tok_s"), r.get("completion_tokens"), loaded))
PY
status=$?
kill $SRV 2>/dev/null; wait $SRV 2>/dev/null
sleep 2
say "vram after release: $(vram_mb) MiB"
exit $status
