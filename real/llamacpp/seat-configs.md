# Seat configs — the llama.cpp-Vulkan seat family (real tier, unit R1)

Everything below is what this box actually ran, with the numbers it produced. The
three seats are the plan's roster (REVISION 5/6) served through **llama.cpp on
Vulkan** instead of vLLM — a second serving path for the same roster, chosen
because it is the one that does not need a container, a CUDA toolkit or a
ROCm-compiled torch: `pacman -S vulkan-radeon` and a 6-minute source build.

Labels: **MEASURED** = a command ran here and its output is quoted; INTERPRETATION
= a reading; PROJECTION = a prediction nothing here exercises.

---

## 0. The stack that shipped

| thing | value | how |
| --- | --- | --- |
| GPU | AMD Radeon RX 9070, Navi 48 (gfx1201), 16304 MiB | **MEASURED** `vulkaninfo --summary`: `deviceName = AMD Radeon RX 9070 (RADV GFX1201)`, `driverID = DRIVER_ID_MESA_RADV`, Mesa 26.2.7-arch1.1 |
| Vulkan | loader 1.4.363, apiVersion 1.4.354 | **MEASURED** |
| ICD | `/usr/share/vulkan/icd.d/radeon_icd.json` — found with no `VK_ICD_FILENAMES` override | **MEASURED** |
| packages | `vulkan-radeon vulkan-tools vulkan-headers spirv-headers shaderc` (+ installed already: `mesa`, `vulkan-icd-loader`) | **MEASURED** |
| llama.cpp | **source build, tag `v1.0.0`** (2026-11-13), tarball sha256 `3f5f750e36326aea4d65c7623e7d597a33e395d65f4d76e5e0532171f252532b` | **MEASURED** `llama-server --version` → `1.0.0-dev (build 0, commit unknown)` |
| built with | `-DGGML_VULKAN=ON -DGGML_NATIVE=ON -DLLAMA_OPENSSL=OFF -DLLAMA_CURL=OFF -DLLAMA_USE_PREBUILT_UI=OFF`, Release, `-j32` | `real/llamacpp/build-llamacpp.sh` |
| installed at | `/opt/llama.cpp-v1.0.0/bin` (`llama-server`, `llama-cli`, `llama-mtmd-cli`) | **MEASURED** |
| device seen by llama.cpp | `Vulkan0: AMD Radeon RX 9070 (RADV GFX1201) (16304 MiB)` | **MEASURED** `llama-server --list-devices` |

**WHY NOT THE PACKAGE.** `pacman -S llama-cpp` (0.9.0) installs — and its binaries
cannot run: **MEASURED** `llama-server: error while loading shared libraries:
libssl.so.4: cannot open shared object file`, with `ldd` naming `libssl.so.4` and
`libcrypto.so.4`; the installed openssl is 3.6.5 and the repo now ships 4.1.0.
The fix would be a full `pacman -Syu` on a shared container — refused as
collateral damage to another worker's measurement — so the source build is the
shipping path, which also gives the exact pin the brief wanted.

**TWO CONFIGURE TRAPS, both MEASURED** (they cost two failed builds here, so they
are written into `build-llamacpp.sh`):
1. `vulkan-radeon` does **not** pull in `vulkan-headers`; without it configure
   fails `Could NOT find Vulkan (missing: Vulkan_INCLUDE_DIR)`.
2. `LLAMA_USE_PREBUILT_UI=ON` (the default in 1.0.0) downloads a web UI from an HF
   bucket and then fails **its own** asset validation (`UI: missing required
   asset(s): workbox[hash].js`), which aborts `llama-server` before it links —
   the build reports success for the libraries and produces no server binary.

---

## 1. Seat A — RENDERER

The Interface Layer's voice: formal envelopes → prose for the human. Latency is
tolerable; prose is the requirement; it does no reasoning (and that property is
structural — the bus gives its output no channel back into the core loop).

```
repo/file   mistralai/Ministral-3-8B-Instruct-2512-GGUF
            Ministral-3-8B-Instruct-2512-Q4_K_M.gguf
size        5198911904 bytes
sha256      33e7a72cf5e6e2cfc2f2847075acc013d68bba023e35310cef86b5cf8fdca761
local       aion/models/renderer/Ministral-3-8B-Instruct-2512-Q4_K_M.gguf   (gitignored)
serve       llama-server -m <file> -ngl 99 -c 16384 -fa on \
              -ctk q8_0 -ctv q8_0 --host 127.0.0.1 --port 8081 --jinja -np 1 --temp 0.5
load        the 2512 Mistral3 arch loads in llama.cpp v1.0.0 (no mmproj needed for text)
```

**MEASURED** (the gate's own run: 300-token budget, a 200-word request so the rate is
a rate and not a 51-token burst):

| metric | gate run | cold first run |
| --- | --- | --- |
| TTFT | **506 ms** (includes prompt processing) | 763 ms |
| decode | **68.1 tok/s** sustained | 69.5 tok/s |
| tokens generated | **300** | 51 (stopped at EOS on a short prompt) |
| VRAM | **6031 MiB** loaded at ctx 16384 / KV `q8_0`; 6087 MiB peak request | same |
| idle before load | 65 MiB (card free) | 2179 MiB (another worker's share just released) |

The gate run is the faster one for one boring reason worth stating: the second load
reads 5 GB that is already in the page cache and runs on a warmed Vulkan pipeline
cache. **INTERPRETATION:** neither run is a "best case" — they bracket a warm box,
which is the steady state.

Qualitative answer from the gate run, verbatim: *"A neural-ODE regulator represents
a modern, data-driven alternative to the traditional PID
(Proportional-Integral-Derivative) controller, fundamentally redefining how
feedback systems are designed and optimized by integrating continuous-time
dynamics with deep learning. While a PID controller relies on a fixed mathematical
framework—comprising three discrete gains (proportional, integral, and
derivative)…"* — and from the cold run, on the proof/measurement prompt, *"A
**proof** is a logical demonstration—using axioms, definitions, and valid
reasoning—to show that a statement must necessarily be true, while a
**measurement** is an empirical process that quantifies a property of the physical
world using instruments or observations."* On-profile both times: correct,
pleasant, no deliberation. **VERDICT: GREEN.**

---

## 2. Seat B — DMN, and the open question this unit settled

The plan's DMN is `Qwen/Qwen3-VL-8B-Instruct` — picked for the firehose seat
because vLLM serves it natively. The unit's open question was narrower and
sharper: **does llama.cpp's qwen3-vl MULTIMODAL path actually serve image + text
on this box?** It does.

```
repo/file   unsloth/Qwen3-VL-8B-Instruct-GGUF
            Qwen3-VL-8B-Instruct-Q4_K_M.gguf
size        5027785568 bytes
sha256      108e7ff92b78eefd3db4741885104acba514255c11b617d3c7b197a5f46efe89
            mmproj-F16.gguf
size        1159030336 bytes
sha256      d406d03ebabefdef86a2c86bf0c1b65f9e046f7a81c218f25de4931b46a07fc4
local       aion/models/dmn/{Qwen3-VL-8B-Instruct-Q4_K_M.gguf,mmproj-F16.gguf}
serve       llama-server -m <file> -mm <mmproj> -ngl 99 -c 16384 -fa on \
              -ctk q8_0 -ctv q8_0 --host 127.0.0.1 --port 8082 --jinja -np 1 --temp 0.7
load        MEASURED in the server log:
            "load_model: loaded multimodal model, '.../mmproj-F16.gguf'"
```

**MEASURED**, text and image through the same OpenAI endpoint, gate run then cold run:

| run | modality | TTFT | decode | tokens |
| --- | --- | --- | --- | --- |
| gate | text (300-budget prompt) | **108 ms** | **91.2 tok/s** | 242 |
| gate | image | **114 ms** | **93.9 tok/s** | 17 |
| cold | text (short prompt) | 250 ms | 85.1 tok/s | 27 |
| cold | image | 795 ms | 83.7 tok/s | 17 |

VRAM: **7437 MiB** loaded with the tower resident at ctx 16384 (idle 65 MiB →
**+7372 MiB**), peak during the image request **7460 MiB**. **INTERPRETATION:** the
tower costs ≈1.1 GiB on top of the text-only footprint implied by the Q4_K_M
weights, which is what the mmproj file size predicts — so the vision path is
loaded, not merely accepted by the loader.

**A caveat about the image TTFT, stated rather than hidden:** it moved from 795 ms
(cold) to 114 ms (warm) for the same request. What changed is not the model but the
box: second load, page-cached weights, warmed Vulkan pipeline/shader cache. So do
not read "114 ms" as a property of vision prefill; read it as "after a warm-up
request, image-plus-text turns around in about a tenth of a second on this card".

The image is a generated PNG (red disc on a white field, blue bar along the
bottom; `openai_probe.py --png-out` draws it with zlib+struct, no imaging library)
sent as a base64 `data:` URL in the content array. The answer, verbatim:

> *"A red circle centered on a white background with a solid blue bar at the bottom."*

Two features, both named, both correct. A half-wired tower returns a plausible
wrong description or empty content; this is neither.

**VERDICT LINE — `llama.cpp qwen3-vl mmproj: GREEN + text TTFT 108.2 ms / 91.21
tok/s / 242 tok; image TTFT 114.0 ms / 93.86 tok/s / 17 tok; VRAM 7437 MiB loaded
(+7372 over idle), 7460 MiB peak.`** (gate run; the cold run measured text 250.1 ms
/ 85.13 tok/s and image 795.5 ms / 83.72 tok/s — both GREEN, and the difference is
the box warming up, not the model.) The DMN seat can be served on Vulkan with
vision, on this box, today.

---

## 3. Seat C (bonus, time-boxed) — SenseNova-Loop-9B community GGUF

The CEN seat is `SenseNova-Loop-9B` — the looped arch `B(B(h))`, 24 shared layers
executed twice — served by LightLLM/Transformers because it has no vLLM
implementation (plan risk R8). The bonus question: can llama.cpp load a community
GGUF of it, giving the CEN a cheap Vulkan option?

```
repo/file   guideboardlabs/SenseNova-Loop-9B-GGUF
            SenseNova-Loop-9B-Q4_K_M.gguf
size        5628723552 bytes
sha256      983a5899fe29c67a73953f40aa0219044aae80868f2de077f6adb004697b79da
local       aion/models/ces-gguf-probe/SenseNova-Loop-9B-Q4_K_M.gguf
```

**MEASURED — llama.cpp's own words:**

```
E llama_model_load: error loading model: unknown model architecture: 'sensenova_loop'
E common_fit_params: encountered an error while trying to fit params to free device memory: failed to load model
E srv server_run_i: exiting due to model loading error
```

**VERDICT: RED (expected).** The failure is exactly the predicted one and it is
load-time, not inference-time: the GGUF carries `general.architecture =
sensenova_loop` and llama.cpp 1.0.0 has no such architecture, so nothing is
allocated and no token is ever produced. The CEN stays on its custom-arch path
(LightLLM / Transformers, plan R8); **INTERPRETATION:** a llama.cpp CEN would need
an upstream arch implementation of the looped decoder plus the two-stream mHC
(Sinkhorn) plumbing — not a quantization or a config problem, so not a road this
unit walks.

---

## 4. Reproduce

```
bash aion/real/llamacpp/build-llamacpp.sh          # once: pinned source build → /opt/llama.cpp-v1.0.0
bash aion/scripts/check-real-llamacpp.sh           # the opt-in gate: all three seats, one at a time
bash aion/real/llamacpp/probe_renderer.sh          # or one seat on its own
bash aion/real/llamacpp/probe_dmn.sh
bash aion/real/llamacpp/probe_ces_gguf.sh
```

Downloads are **not** automated anywhere in this lane: fetch the four files from
the URLs above into `aion/models/<seat>/` (`curl -L -C -`), by hand, once. The gate
probing a seat whose weights are absent prints one `SKIP` line; with no weights at
all it exits 0 having done nothing.

**The GPU lock.** Every probe holds `/workspace/aion/models/.gpu.lock` (flock) for
its whole load+serve+probe phase and releases it between seats, because this box
has ONE 16 GB card and another worker measures on it. `AION_GPU_LOCK_TIMEOUT`
(default 3600 s) is how long a probe will wait for the card.

**What these numbers are not.** They are single-request timings on a card that a
second worker shares: TTFT includes prompt processing for a ~20-token prompt, so
these are the *floor*, not a throughput claim under batching (`-np 1`, one slot,
by design — a seat probe is not a load test). The DMN figure in particular is the
one the plan expects to be the throughput-critical path, and nothing here measures
it under concurrency, with a 16k context full, or against vLLM — that comparison
is a separate unit.
