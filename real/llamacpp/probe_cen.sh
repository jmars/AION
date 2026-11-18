#!/usr/bin/env bash
# aion/real/llamacpp/probe_cen.sh — SEAT C: the CEN, the seat that thinks.
#
# THE CEN'S JOB is narrow and testable: a fuzzy natural-language request becomes
# ONE strict Prolog goal the immutable axiom core can actually solve. That is why
# this probe is not a text-quality probe — it ends at the ENGINE, not at the
# prose (see cen_goal_check.py): the goal the model emits is handed to the real
# aion/cen/axioms/axiom_core.pl and must parse and answer there.
#
# THREE PROBES (the seat's own acceptance, not a benchmark):
#   (a) plain      "What is 17 plus 25?" — expect 42 after the thinking block.
#                  This is the load-integrity check: a quant that loads clean and
#                  answers nonsense is the failure mode that has no exception
#                  (the retired CEN seat's lesson), so the gate FAILS on it.
#   (b) CEN-shaped a strict-goal translation ask over the core's real vocabulary,
#                  THREE samples at the brief's pinned temp 0.6 -> each goal is
#                  parsed and solved on the real core.
#   (c) 4k context the same ask behind ~4k tokens of retrieved-term filler: does
#                  the goal still arrive sane when the context is loaded, and
#                  what does the prefill cost?
#
# WHAT THIS GATE'S BAR IS, stated so it cannot be read as a bigger claim:
#   GREEN = (a) answers 42, AND at least ONE of the three (b) samples yields a
#   goal the real engine ANSWERS. That is a CAPABILITY bar, and it is a bar
#   chosen by measurement: single-shot goal quality at temp 0.6 varies — MEASURED
#   over five samples, the seat produced `blocked(X, effector).`,
#   `blocked(_, effector).`, `all/2 blocked(Term, effector).` (junk prefix, goal
#   still solvable), `findall(blocked(X, effector), X)` (engine error:
#   findall/2 does not exist) and a prose answer with no goal in it. One sample
#   would be a coin toss dressed as a gate; the HIT RATE is printed in the
#   verdict line and is the reliability number a reader needs. (c) is RECORDED,
#   not gated: the brief asks it to measure prefill cost and goal sanity, and a
#   single 4k sample is not a decidable pass/fail.
#
# THINKING IS CAPTURED SEPARATELY. The R1-distill chat template puts its
# deliberation in a think block; llama.cpp decides whether that surfaces as
# `reasoning_content` or inline in `content`, and this probe MEASURES which
# (openai_probe.py records both streams and names the field). The record must
# show the reasoning beside the answer — the CEN's translation is only
# auditable if the deliberation that produced it is visible.
#
# BUDGET NOTE, learned by measuring TWICE: a thinking seat spends tokens on the
# thought BEFORE the answer, and a truncated thought is an empty answer. At 512
# the deliberation ate every token (512 reasoning chunks, zero answer); at 1024
# two of three samples did it again (1024 reasoning chunks, zero answer, the
# thought visibly mid-sentence). 2048 is the budget where the seat finishes
# thinking and still emits its goal — and the probe reports completion_tokens
# beside the cap, so a future cap-out is visible instead of silent.
#
# Usage: bash probe_cen.sh            (locks the GPU for its whole run)
set -uo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
gpu_exec "$@"

WEIGHTS=$AION_MODELS/cen-r1/DeepSeek-R1-Distill-Llama-8B-Q4_K_M.gguf
PORT=${PORT:-8083}
LOG=${LOG:-/tmp/aion-probe-cen.log}
PLAIN_OUT=${PLAIN_OUT:-/tmp/aion-probe-cen-plain.json}
LONG_OUT=${LONG_OUT:-/tmp/aion-probe-cen-4k.json}
FILLER=${FILLER:-/tmp/aion-probe-cen-filler.txt}
SAMPLES=${SAMPLES:-3}
CTX=16384
# A BOUNDED THOUGHT, because an unbounded one does not terminate on this ask.
# MEASURED: at temp 0.6 the seat answered a short arithmetic question in 73-122
# reasoning chunks, but on the CEN-shaped ask it deliberated to the cap and never
# emitted a goal -- 1024/1024 and then 2048/2048 reasoning chunks with an EMPTY
# answer on 2 of 3 samples, the thought visibly mid-sentence ("But wait...",
# "Alternatively..."). Raising the cap twice moved the wall without removing it.
# llama-server's --reasoning-budget is the serving-side expression of what the
# ODE does by design (the plan throttles CEN latency at the tick): the thought is
# bounded, then the answer is forced. 512 is the pin this seat ships with.
THINK_BUDGET=${CEN_THINK_BUDGET:-512}
export PLAIN_OUT LONG_OUT

# The ask and the vocabulary come from the CORE, not from taste: every predicate
# below is a clause in axiom_core.pl, and the atoms are its tag/1 and
# destination/1 facts. A prompt that offered a predicate the core lacks would
# make the seat's acceptance meaningless.
CEN_SYSTEM='You are the CEN, the part of a cognitive system that turns a fuzzy
natural-language request into exactly ONE strict Prolog goal for an immutable
axiom core.

The core'"'"'s ENTIRE predicate vocabulary (no other predicate exists; a goal that
names anything else is rejected):
  tag/1, restricted/1, destination/1, sink/1, denied/2, permitted/2,
  implies/2, core_tag/2, taints/2, blocked/2, guard_reach/2

tag atoms: self_weights, ode_params, guard_spec, external, derived, invariant
destination atoms: dmn, jev, ode, cen, prolog, mem, sensory, effector, render, klambda_insert
facts you may rely on:
  denied(Tag, Dest) holds when restricted(Tag) and sink(Dest).
  blocked(Term, Dest) holds when the taint closure puts a restricted tag on Term
    and that (Tag, Dest) pair is denied.
  guard_reach(Term, Dest) is the negation-as-failure of blocked/2.

Answer with exactly one Prolog goal ending in a full stop. No explanation, no
code fence, no second goal.'
CEN_ASK='Request: "find everything that can not reach the effector"'

head1 "SEAT C — CEN (DeepSeek-R1-Distill-Llama-8B, Q4_K_M)"
say "binary   : $LLAMA_SERVER"
say "devices  : $("$LLAMA_SERVER" --list-devices 2>&1 | grep -E 'Vulkan[0-9]' | head -3)"
if [ ! -s "$WEIGHTS" ]; then
  echo "SKIP seat D cen: weights absent ($WEIGHTS) — the gate never downloads"
  exit 0
fi
say "weights  : $WEIGHTS ($(stat -c %s "$WEIGHTS") bytes)"
say "gpu lock : $GPU_LOCK (held for this whole phase)"

vram_idle=$(vram_mb)
"$LLAMA_SERVER" -m "$WEIGHTS" \
  -ngl 99 -c "$CTX" -fa on -ctk q8_0 -ctv q8_0 \
  --host 127.0.0.1 --port "$PORT" --jinja -np 1 --temp 0.6 \
  --reasoning-budget "$THINK_BUDGET" \
  > "$LOG" 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null; wait $SRV 2>/dev/null' EXIT

if ! serve_wait "$PORT" "$LOG" "$SRV" 300; then
  echo "CEN DeepSeek-R1-Distill-Llama-8B Q4_K_M: RED — the server did not come up"
  echo "  log: $LOG (tail below)"
  tail -25 "$LOG" | sed 's/^/  | /'
  exit 1
fi
vram_loaded=$(vram_mb)
say "loaded   : vram ${vram_loaded} MiB (before load: ${vram_idle} MiB, ctx ${CTX}, KV q8_0, flash-attn)"
say "thinking : --reasoning-budget $THINK_BUDGET (bounded on purpose; see the header note)"
say "template : $(grep -i -m2 -E 'chat template|thinking|reasoning' "$LOG" | tr '\n' ' ')"

head1 "probe 1/3: plain arithmetic (load integrity — a wrong answer here is a RED seat)"
python3 "$PROBE_PY" --base "http://127.0.0.1:$PORT" --model cen \
  --max-tokens 512 --temperature 0.6 --label cen-plain \
  --prompt "What is 17 plus 25?" > "$PLAIN_OUT"
cat "$PLAIN_OUT"

head1 "probe 2/3: CEN-shaped — fuzzy request -> ONE strict goal, solved on the real core ($SAMPLES samples, temp 0.6)"
i=1
while [ "$i" -le "$SAMPLES" ]; do
  out=/tmp/aion-probe-cen-shaped-$i.json
  python3 "$PROBE_PY" --base "http://127.0.0.1:$PORT" --model cen \
    --system "$CEN_SYSTEM" --max-tokens 2048 --temperature 0.6 \
    --label "cen-shaped-$i" --prompt "$CEN_ASK" > "$out"
  say "sample $i answer: $(python3 -c 'import json,sys;print(repr(json.load(open(sys.argv[1])).get("text"))[:160])' "$out")"
  python3 "$AION_REAL_DIR/cen_goal_check.py" --json "$out" --label "cen-shaped-$i" \
    > "$out.check.json" 2>&1
  cat "$out.check.json"
  i=$((i + 1))
done

head1 "probe 3/3: 4k-context — the same ask behind ~4k tokens of retrieved filler"
# THE COUNT IS SIZED BY MEASUREMENT, not by hope: 300 lines read as 11685 prompt
# tokens on the first run (~38 tokens/line, MEASURED from the usage block), so
# 100 lines is what lands the brief's ~4k. The probe prints prompt_tokens, which
# is how a "4k-context" claim stays checkable instead of nominal.
python3 - "$FILLER" <<'PYFILL'
import sys
lines = []
for i in range(100):
    lines.append(
        f"slot_{i:05d}: term (tagged cand_{i:05d} derived), support {0.50 + (i % 50) / 100:.2f}, "
        f"epoch {(i % 7) + 1}, source memory, neighbours slot_{(i * 7) % 100:05d} slot_{(i * 13) % 100:05d}.")
open(sys.argv[1], "w").write("\n".join(lines) + "\n")
PYFILL
python3 - "$FILLER" "$CEN_ASK" /tmp/aion-probe-cen-4k-prompt.txt <<'PYJOIN'
import sys
filler = open(sys.argv[1]).read().rstrip()
ask = sys.argv[2]
open(sys.argv[3], "w").write(
    "Retrieved working memory (terms recalled beside the request):\n" + filler
    + "\n\n" + ask + "\n")
PYJOIN
python3 "$PROBE_PY" --base "http://127.0.0.1:$PORT" --model cen \
  --system "$CEN_SYSTEM" --prompt-file /tmp/aion-probe-cen-4k-prompt.txt \
  --max-tokens 2048 --temperature 0.6 --label cen-4k > "$LONG_OUT"
cat "$LONG_OUT"
say "goal check (real axiom core):"
python3 "$AION_REAL_DIR/cen_goal_check.py" --json "$LONG_OUT" --label cen-4k \
  > "$LONG_OUT.check.json" 2>&1
cat "$LONG_OUT.check.json"

vram_after=$(vram_mb)
python3 - "$vram_loaded" "$vram_idle" "$vram_after" "$SAMPLES" <<'PY'
import json, os, sys
loaded, idle, after, samples = (int(x) for x in sys.argv[1:5])
p = json.load(open(os.environ["PLAIN_OUT"]))
c = json.load(open(os.environ["LONG_OUT"]))
c_check = json.load(open(os.environ["LONG_OUT"] + ".check.json"))

def field(r):
    return {"reasoning_content": "reasoning_content",
            "content-inline": "inline in content"}.get(r.get("thinking_field"), "none")

shaped, solved = [], 0
for i in range(1, samples + 1):
    r = json.load(open("/tmp/aion-probe-cen-shaped-%d.json" % i))
    k = json.load(open("/tmp/aion-probe-cen-shaped-%d.json.check.json" % i))
    shaped.append((r, k))
    solved += 1 if k.get("solved") else 0

plain_ok = "42" in (p.get("text") or "")
print()
print("REASONING CAPTURE (the measurement, not an assumption):")
print("  plain   field=%-18s reasoning %s chars / %s chunks, answer %s chars"
      % (field(p), p.get("reasoning_chars"), p.get("reasoning_chunks"), len(p.get("text") or "")))
print("  shaped  field=%-18s reasoning %s chars (mean over %d samples)"
      % (field(shaped[0][0]),
         round(sum(r.get("reasoning_chars") or 0 for r, _ in shaped) / len(shaped)), len(shaped)))
print("  4k      field=%-18s reasoning %s chars, answer %s chars"
      % (field(c), c.get("reasoning_chars"), len(c.get("text") or "")))
print()
print("GOAL SAMPLES (what the seat emitted, and what the ENGINE said):")
for i, (r, k) in enumerate(shaped, 1):
    print("  %d: %-46s -> %s%s%s" % (
        i, repr(r.get("text"))[:46],
        k.get("status"),
        " bindings=" + str(k.get("bindings")) if k.get("bindings") else "",
        (" junk_prefix=" + repr(k.get("junk_prefix"))) if k.get("junk_prefix") else "",
    ))
    if k.get("error"):
        print("     engine error: " + str(k.get("error")).splitlines()[0])
print()
print("4K GOAL: %r -> %s (prompt %s tok, prefill+first-token %s ms, decode %s tok/s)"
      % ((c.get("text") or "")[:90], c_check.get("status"),
         c.get("prompt_tokens"), c.get("first_token_ms"), c.get("decode_tok_s")))
print()
print("CEN DeepSeek-R1-Distill-Llama-8B Q4_K_M: %s — plain first-token %s ms / %s tok/s (42: %s); "
      "shaped first-token %s ms / %s tok/s, %d/%d goals SOLVED on the real core; "
      "4k first-token %s ms / %s tok/s / %s prompt tok (goal %s); "
      "VRAM %s MiB loaded (+%s over idle), %s MiB peak"
      % ("GREEN" if (plain_ok and solved >= 1) else "RED",
         p.get("first_token_ms"), p.get("decode_tok_s"), "yes" if plain_ok else "NO",
         shaped[0][0].get("first_token_ms"), shaped[0][0].get("decode_tok_s"),
         solved, len(shaped),
         c.get("first_token_ms"), c.get("decode_tok_s"), c.get("prompt_tokens"),
         c_check.get("status"),
         loaded, loaded - idle, after))
PY
status=$?

kill $SRV 2>/dev/null; wait $SRV 2>/dev/null
sleep 2
say "vram after release: $(vram_mb) MiB"
exit $status
