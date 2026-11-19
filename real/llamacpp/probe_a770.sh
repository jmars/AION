#!/usr/bin/env bash
# aion/real/llamacpp/probe_a770.sh — SEAT PLACEMENT: the two seats that MOVE to the A770.
#
# Run 3's split keeps DMN + CEN + the sleep-time twin on the RX 9070 (Vulkan0,
# 13.2 GiB of its 15.9) and moves the RENDERER (ablation-adjacent, prose-only) and
# the EMBEDDER (~5 GB, does not fit beside DMN+CEN) to the Intel Arc A770
# (Vulkan1). §1/§2.1 of seat-configs.md are the 9070's column of those two rows;
# this probe measures the A770's column of the SAME rows, on the SAME weights,
# with the SAME serve line plus one flag: --device Vulkan1.
#
#   phase A  RENDERER  Ministral-3-8B q4_k_m on Vulkan1 -> TTFT / decode / VRAM
#   phase B  EMBEDDER  the DMN weights, --embeddings --pooling last, NO -mm ->
#                      dim, the ms/text batch curve, repeat determinism, VRAM
#   phase C  REFUSAL   the same weights served WITHOUT --embeddings -> the 501
#
# WHERE THE VRAM NUMBER COMES FROM, and why not vram_mb(). Two sources that work
# for the 9070 do not work for this card, both MEASURED:
#   * lib.sh's vram_mb() reads /sys/class/drm/card1/device/mem_info_vram_used, an
#     amdgpu node. The A770 is i915-bound on this kernel (ledger #1068) and card1
#     IS the i915 card, which exposes no such file — the helper answers 0.
#   * `llama-server --list-devices` reports the Vulkan heap's BUDGET, and anvil
#     reports it statically: it printed 14659 MiB free before a load, during a
#     4.9 GiB load, and after teardown (MEASURED). VK_EXT_memory_budget's `usage`
#     is 0 on this driver too, so there is no card-level delta to read.
# So the number below is the server's OWN buffer accounting, printed by
# common_memory_breakdown_print at -lv 4 (the probe passes -lv 4 for exactly this;
# it changes logging, not compute): "Vulkan1 model buffer size", KV, compute and
# rotation, plus the breakdown line they sum into. That is device-local VRAM held
# by this server, which is what the §1/§2.1 rows report.
#
# GPU DISCIPLINE. gpu_exec (lib.sh) re-execs this whole script under
# flock models/.gpu.lock, so the lock is held for every serve phase and released
# by process exit on every path. Each phase serves -> measures -> tears down, and
# prints the A770's free-VRAM reading after the teardown.
#
# Usage: bash probe_a770.sh                 (both seats + the refusal phase)
#        SEATS=embedder bash probe_a770.sh  (one phase, for debugging)
#        DEVICE=Vulkan0 bash probe_a770.sh  (the same probe against the other card)
set -uo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
gpu_exec "$@"

DEVICE=${DEVICE:-Vulkan1}
SEATS=${SEATS:-renderer,embedder,refusal}

RENDERER=$AION_MODELS/renderer/Ministral-3-8B-Instruct-2512-Q4_K_M.gguf
DMN=$AION_MODELS/dmn/Qwen3-VL-8B-Instruct-Q4_K_M.gguf

PORT_R=${PORT_R:-8091}
PORT_E=${PORT_E:-8092}
PORT_X=${PORT_X:-8093}
LOG_R=${LOG_R:-/tmp/aion-probe-a770-renderer.log}
LOG_E=${LOG_E:-/tmp/aion-probe-a770-embedder.log}
LOG_X=${LOG_X:-/tmp/aion-probe-a770-refusal.log}
JSON_R=${JSON_R:-/tmp/aion-probe-a770-renderer.json}
CTX_R=16384
CTX_E=4096
export JSON_R

# dev_free_mb — the selected device's "free" as llama.cpp queries it. Printed for
# the record; on the A770 it is the driver's static budget, not a live figure.
dev_free_mb() {
  "$LLAMA_SERVER" --list-devices 2>/dev/null \
    | sed -nE "s/^ *${DEVICE}: .*\(([0-9]+) MiB, ([0-9]+) MiB free\)$/\2/p" | head -1
}
dev_total_mb() {
  "$LLAMA_SERVER" --list-devices 2>/dev/null \
    | sed -nE "s/^ *${DEVICE}: .*\(([0-9]+) MiB, ([0-9]+) MiB free\)$/\1/p" | head -1
}
# The buffers llama.cpp says it put on this device: the VRAM number.
mem_buffers() {
  grep -E '(model|KV|compute|rotation) buffer size' "$1" 2>/dev/null \
    | grep -F "$DEVICE" | sed -E 's/^[0-9.]+ [A-Z] [A-Za-z_]+: *//'
}
mem_total_mb() {
  mem_buffers "$1" | awk '{for(i=1;i<=NF;i++) if($i=="=") s+=$(i+1)} END{printf "%d", s+0.5}'
}
mem_breakdown() {
  grep -E "common_memory_breakdown_print:.*${DEVICE}" "$1" 2>/dev/null \
    | sed -E 's/^[0-9.]+ [A-Z] [A-Za-z_]+: *//'
}
mem_report() {  # <log> — the device-local accounting, verbatim
  say "vram     : $(mem_total_mb "$1") MiB device-local on $DEVICE (server's own buffer accounting)"
  mem_buffers "$1" | sed 's/^/    /'
  mem_breakdown "$1" | sed 's/^/    /'
}

want() { case ",$SEATS," in *",$1,"*) return 0 ;; esac; return 1; }

head1 "SEAT PLACEMENT — the A770 ($DEVICE): renderer + embedder"
ver=$("$LLAMA_SERVER" --version 2>&1 | head -1)
say "binary   : $LLAMA_SERVER"
say "version  : $ver"
say "devices  :"
"$LLAMA_SERVER" --list-devices 2>/dev/null | grep -E 'Vulkan[0-9]' | sed 's/^/           /'
say "gpu lock : $GPU_LOCK (held for this whole run)"
say "idle     : ${DEVICE} $(dev_free_mb) MiB of $(dev_total_mb) MiB free before any load"

# ---------------------------------------------------------------------------
# PHASE A — THE RENDERER on the A770.
# §1's serve line, plus --device (and -lv 4 for the buffer accounting). The prompt
# shapes are §1's own (continuous technical prose, 200 words, 300-token budget) so
# the A770's rate is the same quantity as the 9070's 68.1 tok/s, not a new one.
# ---------------------------------------------------------------------------
status_r=0
if want renderer; then
  head1 "PHASE A — RENDERER (Ministral-3-8B-Instruct-2512, Q4_K_M) on $DEVICE"
  if [ ! -s "$RENDERER" ]; then
    echo "SKIP phase A renderer: weights absent ($RENDERER) — the gate never downloads"
  else
    say "weights  : $RENDERER ($(stat -c %s "$RENDERER") bytes)"
    "$LLAMA_SERVER" -m "$RENDERER" --device "$DEVICE" \
      -ngl 99 -c "$CTX_R" -fa on -ctk q8_0 -ctv q8_0 \
      --host 127.0.0.1 --port "$PORT_R" --jinja -np 1 --temp 0.5 -lv 4 \
      > "$LOG_R" 2>&1 &
    SRV=$!
    trap 'kill $SRV 2>/dev/null; wait $SRV 2>/dev/null' EXIT
    if ! serve_wait "$PORT_R" "$LOG_R" "$SRV" 420; then
      echo "A770 renderer: RED — the server did not come up on $DEVICE"
      echo "  log: $LOG_R (tail below)"
      tail -30 "$LOG_R" | sed 's/^/  | /'
      kill $SRV 2>/dev/null; wait $SRV 2>/dev/null; trap - EXIT
      exit 1
    fi
    say "device   : $(grep -m1 'using device' "$LOG_R" | sed -E 's/^[0-9.]+ [A-Z] [A-Za-z_]+: *//')"
    say "offload  : $(grep -m1 'offloaded' "$LOG_R" | sed -E 's/^[0-9.]+ [A-Z] [A-Za-z_]+: *//')"
    say "flash    : $(grep -m1 'flash_attn' "$LOG_R" | sed -E 's/^[0-9.]+ [A-Z] [A-Za-z_]+: *//')"
    mem_report "$LOG_R"

    head1 "probe A: three generations at §1's prompt shape (300-token budget each)"
    i=0
    for topic in \
      "how a neural-ODE regulator differs from a PID controller" \
      "why a Judge needs calibrated probabilities rather than raw logits" \
      "how retrieval-augmented generation changes what a model can be asked"; do
      i=$((i + 1))
      out=$(python3 "$PROBE_PY" --base "http://127.0.0.1:$PORT_R" --model ministral \
              --max-tokens 300 --temperature 0.5 --label "renderer-a770-$i" \
              --prompt "Write a 200-word technical explanation, in continuous prose and no bullet points, of $topic.")
      printf '%s\n' "$out" > "${JSON_R%.json}-$i.json"
      echo "$out" | python3 -c 'import json,sys; r=json.load(sys.stdin); print("  gen %d: TTFT %s ms, decode %s tok/s, %s tok (prompt %s)" % (int(sys.argv[1]), r.get("ttft_ms"), r.get("decode_tok_s"), r.get("completion_tokens"), r.get("prompt_tokens")))' "$i"
    done

    python3 - "$(mem_total_mb "$LOG_R")" <<'PY'
import glob, json, os, statistics, sys
vram = int(sys.argv[1] or 0)
rows = [json.load(open(p)) for p in sorted(glob.glob(os.environ["JSON_R"].replace(".json", "-*.json")))]
ok = [r for r in rows if r.get("text") and (r.get("decode_tok_s") or 0) > 1]
ttft = [r["ttft_ms"] for r in ok]
dec = [r["decode_tok_s"] for r in ok]
print()
print("  QUALITATIVE ANSWER (gen 1, verbatim, first 400 chars):")
print("    " + ((ok[0]["text"] if ok else "<none>")[:400]).replace("\n", "\n    "))
print()
print("  A770 renderer: %s — %d/%d generations, TTFT %s ms (mean), decode %s tok/s (mean), "
      "VRAM %d MiB device-local"
      % ("GREEN" if (rows and len(ok) == len(rows)) else "RED",
         len(ok), len(rows),
         ("%.1f" % statistics.fmean(ttft)) if ttft else "-",
         ("%.1f" % statistics.fmean(dec)) if dec else "-",
         vram))
if rows:
    print("  per generation: " + ", ".join(
        "%s ms / %s tok/s / %s tok" % (r.get("ttft_ms"), r.get("decode_tok_s"), r.get("completion_tokens"))
        for r in rows))
sys.exit(0 if (rows and len(ok) == len(rows)) else 1)
PY
    status_r=$?

    kill $SRV 2>/dev/null; wait $SRV 2>/dev/null; trap - EXIT
    sleep 2
    say "released : ${DEVICE} $(dev_free_mb) MiB free (the driver's static budget — see the header)"
  fi
fi

# ---------------------------------------------------------------------------
# PHASE B — THE EMBEDDER on the A770. §2.1's serve line plus --device: no -mm
# (the vision tower is 1.2 GiB the text tower does not need), --pooling last
# (this GGUF declares no pooling type), ctx 4096 (the fixture texts are short).
# ---------------------------------------------------------------------------
status_e=0
if want embedder; then
  head1 "PHASE B — EMBEDDER (the DMN's weights, --embeddings --pooling last) on $DEVICE"
  if [ ! -s "$DMN" ]; then
    echo "SKIP phase B embedder: weights absent ($DMN) — the gate never downloads"
  else
    "$LLAMA_SERVER" -m "$DMN" --device "$DEVICE" \
      -ngl 99 -c "$CTX_E" -fa on -ctk q8_0 -ctv q8_0 \
      --embeddings --pooling last --host 127.0.0.1 --port "$PORT_E" -np 1 -lv 4 \
      > "$LOG_E" 2>&1 &
    SRV=$!
    trap 'kill $SRV 2>/dev/null; wait $SRV 2>/dev/null' EXIT
    if ! serve_wait "$PORT_E" "$LOG_E" "$SRV" 420; then
      echo "A770 embedder: RED — the embeddings server did not come up on $DEVICE"
      echo "  log: $LOG_E (tail below)"
      tail -30 "$LOG_E" | sed 's/^/  | /'
      kill $SRV 2>/dev/null; wait $SRV 2>/dev/null; trap - EXIT
      exit 1
    fi
    say "device   : $(grep -m1 'using device' "$LOG_E" | sed -E 's/^[0-9.]+ [A-Z] [A-Za-z_]+: *//')"
    say "pooling  : $(grep -i -m1 'pooling_type' "$LOG_E" | sed -E 's/^[0-9.]+ [A-Z] [A-Za-z_]+: *//')"
    say "flash    : $(grep -m1 'flash_attn' "$LOG_E" | sed -E 's/^[0-9.]+ [A-Z] [A-Za-z_]+: *//')"
    say "offload  : $(grep -m1 'offloaded' "$LOG_E" | sed -E 's/^[0-9.]+ [A-Z] [A-Za-z_]+: *//')"
    mem_report "$LOG_E"

    python3 - "http://127.0.0.1:$PORT_E" <<'PY'
import json, math, sys, time, urllib.error, urllib.request

base = sys.argv[1]
DIM = 4096


def post(payload, timeout=600):
    req = urllib.request.Request(
        base + "/v1/embeddings",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode()), time.monotonic() - t0
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")[:800], time.monotonic() - t0


def embed(texts):
    code, body, wall = post({"input": texts, "model": "dmn"})
    if code != 200:
        print("  REFUSED: HTTP %s %s" % (code, body))
        return None, wall
    return [row["embedding"] for row in body["data"]], wall


fails = []

print()
print("  -- dim / normalisation --")
one = ("The regulator compares the ODE state to the observed trace and the guard "
       "refuses a goal it cannot bind.")
vectors, wall = embed([one])
if not vectors:
    print("A770 embedder: RED — the endpoint refused the first request")
    sys.exit(1)
v = vectors[0]
norm = math.sqrt(sum(x * x for x in v))
print("  dim      : %d (expected %d) %s" % (len(v), DIM, "OK" if len(v) == DIM else "MISMATCH"))
print("  L2 norm  : %.6f (server default --embd-normalize 2)" % norm)
if len(v) != DIM:
    fails.append("dim %d != %d" % (len(v), DIM))
if not (0.99 <= norm <= 1.01):
    fails.append("L2 norm %.4f is not 1" % norm)

print()
print("  -- ms/text batch curve (one request per size, distinct texts) --")
corpus = ["Judge calibration row %d: the regulator compares the ODE state to the "
          "observed trace, and the guard refuses a goal the axiom core cannot bind." % i
          for i in range(1, 129)]
print("  %8s %10s %12s" % ("batch", "wall (s)", "ms/text"))
curve = {}
for n in (1, 8, 32, 64, 128):
    batch = corpus[:n]
    vectors, wall = embed(batch)
    if vectors is None:
        fails.append("batch %d refused" % n)
        continue
    if len(vectors) != n:
        fails.append("batch %d returned %d vectors" % (n, len(vectors)))
    curve[n] = wall * 1000.0 / n
    print("  %8d %10.3f %12.1f" % (n, wall, curve[n]))

print()
print("  -- per-sequence vs per-token cost (one long text, ~1.3k tokens) --")
long_text = " ".join(corpus[i] for i in range(40))
code, body, wall = post({"input": [long_text], "model": "dmn"})
if code == 200:
    tok = (body.get("usage") or {}).get("prompt_tokens") or 0
    print("  1 text: %s tokens, %.3f s, %.2f ms/token (the curve above is %.1f ms/text at batch 128)"
          % (tok, wall, wall * 1000.0 / max(tok, 1), curve.get(128, 0.0)))
else:
    print("  REFUSED: HTTP %s %s" % (code, body))
    fails.append("long-text request refused")

print()
print("  -- repeat determinism --")
a, _ = embed([one])
b, _ = embed([one])
if not a or not b:
    fails.append("determinism: a repeat request was refused")
else:
    va, vb = a[0], b[0]
    maxdiff = max(abs(x - y) for x, y in zip(va, vb))
    exact = va == vb
    print("  across requests : %s (max |delta| = %.3e)"
          % ("BYTE-IDENTICAL" if exact else "DIFFERS", maxdiff))
    if not exact:
        fails.append("repeat requests differ (max |delta| %.3e)" % maxdiff)
dup, _ = embed([one, one])
if dup and len(dup) == 2:
    inside = dup[0] == dup[1]
    print("  inside 1 request: %s (max |delta| = %.3e)"
          % ("BYTE-IDENTICAL" if inside else "DIFFERS",
             max(abs(x - y) for x, y in zip(dup[0], dup[1]))))
    if not inside:
        fails.append("duplicate texts inside one request differ")
elif dup is not None:
    fails.append("duplicate-text request returned %d vectors" % len(dup))

print()
if fails:
    print("A770 embedder: RED — " + "; ".join(fails))
    sys.exit(1)
print("A770 embedder: GREEN — dim %d, batch curve measured 1..128, repeats byte-identical"
      % DIM)
sys.exit(0)
PY
    status_e=$?

    kill $SRV 2>/dev/null; wait $SRV 2>/dev/null; trap - EXIT
    sleep 2
    say "released : ${DEVICE} $(dev_free_mb) MiB free (the driver's static budget — see the header)"
  fi
fi

# ---------------------------------------------------------------------------
# PHASE C — THE FAIL-CLOSED REFUSAL SHAPE, on the A770. §2.1 measured it on the
# 9070: a server started WITHOUT --embeddings answers POST /v1/embeddings with
# HTTP 501 and a sentence naming the flag. This asks whether the A770's row
# carries the same shape. Same weights, chat mode, no -mm, ctx 4096.
# ---------------------------------------------------------------------------
status_x=0
if want refusal; then
  head1 "PHASE C — the refusal shape: the same weights WITHOUT --embeddings, on $DEVICE"
  if [ ! -s "$DMN" ]; then
    echo "SKIP phase C refusal: weights absent ($DMN) — the gate never downloads"
  else
    "$LLAMA_SERVER" -m "$DMN" --device "$DEVICE" \
      -ngl 99 -c "$CTX_E" -fa on -ctk q8_0 -ctv q8_0 \
      --host 127.0.0.1 --port "$PORT_X" --jinja -np 1 --temp 0.7 \
      > "$LOG_X" 2>&1 &
    SRV=$!
    trap 'kill $SRV 2>/dev/null; wait $SRV 2>/dev/null' EXIT
    if ! serve_wait "$PORT_X" "$LOG_X" "$SRV" 420; then
      echo "A770 refusal shape: RED — the chat server did not come up on $DEVICE"
      echo "  log: $LOG_X (tail below)"
      tail -30 "$LOG_X" | sed 's/^/  | /'
      kill $SRV 2>/dev/null; wait $SRV 2>/dev/null; trap - EXIT
      exit 1
    fi
    python3 - "http://127.0.0.1:$PORT_X" <<'PY'
import json, sys, time, urllib.error, urllib.request

base = sys.argv[1]
req = urllib.request.Request(
    base + "/v1/embeddings",
    data=json.dumps({"input": ["a text"], "model": "dmn"}).encode(),
    headers={"Content-Type": "application/json"},
)
t0 = time.monotonic()
try:
    with urllib.request.urlopen(req, timeout=120) as r:
        code, body = r.status, r.read().decode("utf-8", "replace")
except urllib.error.HTTPError as e:
    code, body = e.code, e.read().decode("utf-8", "replace")
ms = (time.monotonic() - t0) * 1000.0
print("  POST /v1/embeddings -> HTTP %s in %.1f ms" % (code, ms))
print("  body: %s" % body[:400].replace("\n", " "))
ok = code == 501 and "does not support embeddings" in body
print()
print("A770 refusal shape: %s — a server without --embeddings answers %s"
      % ("GREEN" if ok else "RED", code))
sys.exit(0 if ok else 1)
PY
    status_x=$?
    kill $SRV 2>/dev/null; wait $SRV 2>/dev/null; trap - EXIT
    sleep 2
    say "released : ${DEVICE} $(dev_free_mb) MiB free (the driver's static budget — see the header)"
  fi
fi

head1 "SUMMARY"
say "${DEVICE}: $(dev_free_mb) MiB of $(dev_total_mb) MiB free at the end of the run"
say "logs: $LOG_R | $LOG_E | $LOG_X"
status=0
for s in "$status_r" "$status_e" "$status_x"; do
  [ "$s" -eq 0 ] || status=$s
done
exit $status
