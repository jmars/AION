# aion/real — the REAL tier (live models, live GPUs)

The lanes under `aion/` are the CPU tier: fixtures, fakes, deterministic gates that
need no model, no GPU and no network, and `aion/check.sh` runs them all. This
directory is the other half — the measurements that put real weights on real
silicon, kept beside the numbers they produced and **never** inside the lane gate
(plan decision Q4: real-tier runs are opt-in, approval-gated events, pre-registered
with stop conditions before anything runs).

Nothing here is a test suite. Each subdirectory is one serving path, its pins, and
the evidence that path works on this box.

| dir | what it is | gate |
| --- | --- | --- |
| `llamacpp/` | the plan's roster (renderer, DMN, and — after REVISION 7 — the CEN itself) served by **llama.cpp on Vulkan** — RADV GFX1201, one RX 9070 16 GB | `bash scripts/check-real-llamacpp.sh` (opt-in; skips when weights are absent; never downloads) |

Read `llamacpp/seat-configs.md` first: it carries the shipped stack and pin, the
per-seat serve commands, the sha256 of every weight file, and the measured TTFT /
tok/s / VRAM for each seat — including the one open question this tier has now
answered (`llama.cpp qwen3-vl mmproj: GREEN`) and the one it closed as expected
(the REVISION 7 CEN substrate swap: SenseNova-Loop-9B dropped — unsupported,
gated, its only open mirror numerically wrong — CEN = DeepSeek-R1-Distill-Llama-8B,
**GREEN**, ≈125× the retired seat's decode rate). The retired seat's full
supportability record and the mirror-provenance lesson live in the project record
(`handoff-aion-cen-seat-result`), not in this tree.

Two rules this directory keeps:

* **A number here is labelled.** MEASURED (a command ran, output quoted),
  INTERPRETATION (a reading of code or of a measurement), PROJECTION (a prediction
  nothing here exercises). Overstating a green is the one failure the record cannot
  repair.
* **The GPU is shared.** Every GPU-holding phase takes
  `aion/models/.gpu.lock` (flock) and releases it between phases; a second worker
  measuring on the same card is the normal case, not the exception.
