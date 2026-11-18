#!/usr/bin/env bash
# aion/real/llamacpp/probe_dmn.sh — SEAT B: the DMN, and THE OPEN QUESTION THIS UNIT SETTLES.
#
# The DMN is Qwen3-VL-8B-Instruct: a multimodal generator. The plan picked it for
# the firehose seat because its serving path is vLLM-native — but THIS unit serves
# it through llama.cpp on Vulkan, and llama.cpp's support for the qwen3-vl
# MULTIMODAL path (text + mmproj vision tower) is the thing nobody on this box has
# measured. So the probe asks both modalities through the SAME OpenAI endpoint:
#
#   TEXT   a 256-token completion -> TTFT, decode tok/s, VRAM with the tower loaded
#   IMAGE  the same request with a generated PNG in the content array (base64
#          data URL) -> does a vision token path exist at all, what does it say?
#
# The image is DECIDABLE by eye: a red disc on white with a blue bar along the
# bottom, and the question asks for shape, colour and the bar. A half-wired tower
# returns a plausible wrong description; a missing tower returns an HTTP error or
# empty content. The verdict line names which, with the numbers.
#
# Usage: bash probe_dmn.sh
set -uo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
gpu_exec "$@"

WEIGHTS=$AION_MODELS/dmn/Qwen3-VL-8B-Instruct-Q4_K_M.gguf
MMPROJ=$AION_MODELS/dmn/mmproj-F16.gguf
PORT=${PORT:-8082}
LOG=${LOG:-/tmp/aion-probe-dmn.log}
TEXT_OUT=${TEXT_OUT:-/tmp/aion-probe-dmn-text.json}
IMG_OUT=${IMG_OUT:-/tmp/aion-probe-dmn-image.json}
PNG=${PNG:-/tmp/aion-probe-dmn-test.png}
CTX=16384
export TEXT_OUT IMG_OUT

head1 "SEAT B — DMN (Qwen3-VL-8B-Instruct, Q4_K_M + mmproj-F16)"
say "binary   : $LLAMA_SERVER"
say "devices  : $("$LLAMA_SERVER" --list-devices 2>&1 | grep -E 'Vulkan[0-9]' | head -3)"
if [ ! -s "$WEIGHTS" ] || [ ! -s "$MMPROJ" ]; then
  echo "SKIP seat B dmn: weights absent ($WEIGHTS or $MMPROJ) — the gate never downloads"
  exit 0
fi
say "weights  : $WEIGHTS ($(stat -c %s "$WEIGHTS") bytes)"
say "mmproj   : $MMPROJ ($(stat -c %s "$MMPROJ") bytes)"
say "gpu lock : $GPU_LOCK (held for this whole phase)"

python3 "$PROBE_PY" --png-out "$PNG" >/dev/null
say "test png : $PNG (red disc on white, blue bar along the bottom)"

vram_idle=$(vram_mb)
"$LLAMA_SERVER" -m "$WEIGHTS" -mm "$MMPROJ" \
  -ngl 99 -c "$CTX" -fa on -ctk q8_0 -ctv q8_0 \
  --host 127.0.0.1 --port "$PORT" --jinja -np 1 --temp 0.7 \
  > "$LOG" 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null; wait $SRV 2>/dev/null' EXIT

if ! serve_wait "$PORT" "$LOG" "$SRV" 420; then
  echo "llama.cpp qwen3-vl mmproj: RED — the server did not come up with -mm attached"
  echo "  log: $LOG (tail below)"
  tail -30 "$LOG" | sed 's/^/  | /'
  exit 1
fi
vram_loaded=$(vram_mb)
say "loaded   : vram ${vram_loaded} MiB (before load: ${vram_idle} MiB, ctx ${CTX}, KV q8_0, vision tower ON)"
# The tower is what the question is about: llama.cpp says so in its own startup
# log, and a claim about multimodal support that is not in the log is not a claim.
say "tower    : $(grep -i -m2 -E 'mmproj|vision|clip|mtmd' "$LOG" | tr '\n' ' ')"

head1 "probe 1/2: TEXT completion (sustained 300-token budget — the envelope's own profile)"
python3 "$PROBE_PY" --base "http://127.0.0.1:$PORT" --model qwen3vl \
  --max-tokens 300 --temperature 0.7 --label dmn-text \
  --prompt "Write a 180-word stream-of-consciousness riff, continuous prose, on why a mind needs both a noisy generator and a strict judge." > "$TEXT_OUT"
cat "$TEXT_OUT"

head1 "probe 2/2: IMAGE completion (same PNG as a base64 data URL)"
python3 "$PROBE_PY" --base "http://127.0.0.1:$PORT" --model qwen3vl \
  --image "$PNG" --max-tokens 128 --temperature 0.1 --label dmn-image \
  --prompt "Describe this image in one line: the shape, its colour, and the bar at the bottom." \
  > "$IMG_OUT"
cat "$IMG_OUT"

vram_after=$(vram_mb)
python3 - "$vram_loaded" "$vram_idle" "$vram_after" "$LOG" <<'PY'
import json, os, sys
loaded, idle, after = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
t = json.load(open(os.environ["TEXT_OUT"]))
i = json.load(open(os.environ["IMG_OUT"]))
text_ok = bool(t.get("text")) and (t.get("decode_tok_s") or 0) > 1
img_ok = bool(i.get("text"))
print()
print("TEXT  answer (first 300 chars):")
print("  " + (t.get("text") or "<none>")[:300].replace("\n", "\n  "))
print("IMAGE answer (first 300 chars):")
print("  " + (i.get("text") or "<none>")[:300].replace("\n", "\n  "))
if i.get("http_error") or i.get("error"):
    print("IMAGE error : %s" % (i.get("http_error") or i.get("error")))
    print("IMAGE detail: %s" % (i.get("detail") or "")[:600].replace("\n", "\n  "))
print()
print("llama.cpp qwen3-vl mmproj: %s + text TTFT %s ms / %s tok/s / %s tok; "
      "image TTFT %s ms / %s tok/s / %s tok; VRAM %s MiB loaded (+%s over idle), %s MiB peak"
      % ("GREEN" if (text_ok and img_ok) else "RED",
         t.get("ttft_ms"), t.get("decode_tok_s"), t.get("completion_tokens"),
         i.get("ttft_ms"), i.get("decode_tok_s"), i.get("completion_tokens"),
         loaded, loaded - idle, after))
PY
status=$?

kill $SRV 2>/dev/null; wait $SRV 2>/dev/null
sleep 2
say "vram after release: $(vram_mb) MiB"
exit $status
