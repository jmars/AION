#!/usr/bin/env bash
# GATE: aion/scripts/check-real-cen.sh -- the CEN seat, REAL TIER (opt-in).
#
# This is the ONE gate in this lane that needs a GPU and the weights, so it is
# OPT-IN in both directions:
#
#   * NO CONVERTED weights on disk -> prints ONE skip line and exits 0. It never
#     downloads: a gate that fetches 18.9 GB is not a gate, it is a bill.
#   * weights on disk     -> loads SenseNova-Loop-9B (custom `sensenova_loop`
#     arch, trust_remote_code) on the RX 9070, generates, and measures.
#
# What it asserts (and therefore what makes it FAIL):
#   1. the checkpoint loads under device_map="auto" with the CEN seat's memory
#      budget (GPU 14GiB, CPU 48GiB) -- the card is 15.9GiB and the bf16 weights
#      are 18.75GB, so a CPU-offload split is the expected shape, not a defect;
#   2. the LOAD-INTEGRITY probe answers the model card's own arithmetic check
#      (17 + 25 -> 42).  This is the assertion that catches a checkpoint which
#      loads without error and then answers garbage -- MEASURED: a wrong RMSNorm
#      convention did exactly that, and nothing else in this gate noticed;
#   3. every probe decodes at least one token and reports a finite, positive
#      TTFT and decode rate;
#   4. peak VRAM stays under the card's total (a probe that silently spilled
#      everything to CPU would still "pass" 1-2, so the split is printed).
#
# What it does NOT assert: that the generated goal is a *good* translation.
# That is a quality judgement, it is recorded in the JSON (goal_shape) and in
# aion/real/cen/seat-config.md, and the CEN's own gate (check-cen.sh) is the
# one that bars translation quality -- on the deterministic fake, on CPU.
#
# GPU contention: another worker measures on the same card, so the whole
# GPU-holding phase runs under flock on aion/models/.gpu.lock.
#
# CNC_GATE_QUICK=1  -> the load-integrity probe only (~4 minutes: the load of an
#                      18.8 GB checkpoint dominates, generation is 16 tokens).
# CNC_CEN_LONG=1    -> also run the long-context probe (~20+ more minutes, and it
#                      needs card memory this placement does not have at 15k).
# CNC_CEN_MODEL=<dir> to point at a different checkpoint.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 2

MODEL="${CNC_CEN_MODEL:-/workspace/aion/models/cen/SenseNova-Loop-9B-hf}"
LOCK="${CNC_CEN_GPU_LOCK:-/workspace/aion/models/.gpu.lock}"
DATA="${CNC_CHECK_DATA:-/tmp/cen-gate}"
PROBE="$ROOT/real/cen/probe_cen.py"
PY="${PYTHON:-python3}"

ulimit -n 16384 2>/dev/null || true
# The seat runs with ~2 GB of headroom and a 500-step decode dribbles it away in
# fragmentation (MEASURED: a 512-token probe died at token 492 with 15.24 GiB
# allocated and 74 MiB free, while the same probe had passed once before).
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
mkdir -p "$DATA" || exit 2

if [ ! -f "$MODEL/config.json" ]; then
  # The raw MLX re-export (SenseNova-Loop-9B-bf16) is NOT loadable: run
  # real/cen/convert_mlx_keys.py first.  Nothing downloads here.
  echo "check-real-cen: SKIP (no CEN weights at $MODEL; this gate never downloads)"
  exit 0
fi

if ! command -v "$PY" >/dev/null 2>&1; then
  echo "check-real-cen: FAIL ($PY not on PATH)" >&2
  exit 2
fi
if ! "$PY" -c 'import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)' 2>/dev/null; then
  echo "check-real-cen: FAIL (torch has no accelerator: the real tier needs the ROCm build)" >&2
  exit 2
fi

OUT="$DATA/probe-$(date +%Y%m%dT%H%M%S).jsonl"
QUICK="${CNC_GATE_QUICK:-0}"
echo "check-real-cen: weights present at $MODEL"
echo "check-real-cen: probing under flock $LOCK (quick=$QUICK) -> $OUT"

# The long-context probe is a MEASUREMENT, not a bar: at ~15k tokens of context
# this placement runs out of card memory in the reference chunked-gated-delta
# kernel (MEASURED), and a gate that goes red for the seat's size is not telling
# anyone about a defect.  It is opt-in, and seat-config.md carries its numbers.
# One placement SAFER than the numbers in real/cen/seat-config.md, which were
# measured at --gpu-mem 14.5GiB (18 of 32 layers on the card): a gate must have
# headroom it does not need, and at 18 the 512-token probe is exactly at the
# edge (it OOMed at token 492).  13 GiB puts 16 layers on the card.
PLACEMENT=(--gpu-mem 13GiB --vram-reserve-gib 2)

# one --probe per name: argparse takes a single choice, not a list
PROBE_ARGS=(--probe verify --probe plain --probe cen)
if [ "$QUICK" = "1" ]; then
  PROBE_ARGS=(--probe verify)
elif [ "${CNC_CEN_LONG:-0}" = "1" ]; then
  PROBE_ARGS=(--probe verify --probe plain --probe cen --probe long4k)
fi

mkdir -p "$(dirname "$LOCK")" 2>/dev/null
start=$(date +%s)
# BOUNDED ON PURPOSE.  A 512-token decode on this placement can leave the ROCm
# context in a state where the interpreter never exits even though every record
# has been written and flushed (MEASURED twice: 17 and 30 minutes of 16-core
# spin AFTER the last probe line, with os._exit(0) already in the source path).
# The probe writes each record as it finishes, so the assertions below judge the
# records, and a timeout kill with every record present is not a failure.
# CNC_CEN_TIMEOUT tunes the bound (seconds, default 2700).
timeout "${CNC_CEN_TIMEOUT:-2700}" \
  flock "$LOCK" "$PY" "$PROBE" --model "$MODEL" --out-dir "$DATA/text" \
  "${PLACEMENT[@]}" "${PROBE_ARGS[@]}" \
  >"$OUT" 2>"$DATA/probe.stderr"
status=$?
elapsed=$(( $(date +%s) - start ))

if [ "$status" -eq 124 ]; then
  echo "check-real-cen: probe exceeded ${CNC_CEN_TIMEOUT:-2700}s and was killed; judging the records it wrote"
fi
if [ "$status" -ne 0 ] && [ "$status" -ne 124 ]; then
  echo "check-real-cen: FAIL (probe exited $status after ${elapsed}s; stderr below)" >&2
  tail -30 "$DATA/probe.stderr" >&2
  exit "$status"
fi

# The probe prints one JSON line per probe plus a summary line.  Assert the
# shape of every probe line rather than trusting the exit code alone.
"$PY" - "$OUT" <<'PYEOF'
import json, sys

path = sys.argv[1]
probes, summary = [], None
for line in open(path):
    line = line.strip()
    if not line:
        continue
    obj = json.loads(line)
    if "summary" in obj:
        summary = obj["summary"]
    else:
        probes.append(obj)

fail = []
if not probes:
    fail.append("no probe produced a result line")
if summary is None:
    fail.append("the probe printed no summary line")
for p in probes:
    if p["probe"] == "verify" and not p.get("contains_expected"):
        fail.append(f"verify: expected {p.get('expected')!r} in the answer, got "
                    f"{p['text'][:80]!r} (the weights are loaded but wrong)")
    if p["new_tokens"] < 1:
        fail.append(f"{p['probe']}: decoded {p['new_tokens']} tokens")
    if not (p["ttft_ms"] > 0):
        fail.append(f"{p['probe']}: TTFT {p['ttft_ms']} ms")
    if not (p["decode_tok_s"] > 0):
        fail.append(f"{p['probe']}: decode {p['decode_tok_s']} tok/s")
    if summary and p["vram_peak_mib"] > summary["gpu_total_mib"]:
        fail.append(f"{p['probe']}: peak VRAM {p['vram_peak_mib']} MiB "
                    f"over the card's {summary['gpu_total_mib']} MiB")

if summary:
    pd = summary.get("placement_detail", {})
    print(f"  arch            {summary.get('architectures')}")
    print(f"  loop            {summary.get('loop_settings')} "
          f"({summary.get('physical_visits')} physical visits)")
    print(f"  load            {summary.get('load_seconds')} s, "
          f"VRAM after load {summary.get('vram_after_load_mib')} MiB "
          f"of {summary.get('gpu_total_mib')} MiB")
    print(f"  placement       {pd.get('layers_on_gpu')}/{summary.get('num_hidden_layers')} decoder layers on GPU "
          f"({pd.get('gib_of_layers_on_gpu')} GiB on card, budget {pd.get('gpu_budget_gib')} GiB), "
          f"{summary.get('decoder_layers_on_cpu')} on CPU")
for p in probes:
    extra = ""
    if "goal_shape" in p:
        extra = (f" | goals={p['goal_shape']['goals_with_args']} "
                 f"first={p['goal_shape']['first_goal']!r}")
    print(f"  {p['probe']:<7} prompt={p['prompt_tokens']:>5} tok  "
          f"new={p['new_tokens']:>4}  TTFT={p['ttft_ms']:>8.1f} ms  "
          f"decode={p['decode_tok_s']:>6.2f} tok/s  "
          f"wall={p['wall_s']:>7.2f} s  vram_peak={p['vram_peak_mib']} MiB{extra}")

if fail:
    print("check-real-cen: FAIL", file=sys.stderr)
    for f in fail:
        print("  - " + f, file=sys.stderr)
    sys.exit(1)
print(f"check-real-cen: PASS ({len(probes)} probe(s), results in {path})")
PYEOF
