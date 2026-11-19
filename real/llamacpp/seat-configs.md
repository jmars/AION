# Seat configs — the llama.cpp-Vulkan seat family (real tier, unit R1)

Everything below is what this box actually ran, with the numbers it produced. The
three seats are the plan's roster (REVISIONS 5/6, CEN swapped to the distill by
REVISION 7) served through **llama.cpp on Vulkan** instead of vLLM — a second
serving path for the same roster, chosen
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
| the second card (§4: run 3's split) | `Vulkan1: Intel(R) Arc(tm) A770 Graphics (DG2) (16288 MiB)`, PCI `8086:56A0`, **i915-bound** (ledger #1068), Vulkan driver = mesa **anvil** (`vulkaninfo --summary`: `deviceName = Intel(R) Arc(tm) A770 Graphics (DG2)`, driver "Intel open-source Mesa driver") | **MEASURED** `llama-server --list-devices`, `vulkaninfo --summary` |
| how the A770's VRAM is read | **not** the amdgpu sysfs node. `card1` in `/sys/class/drm` is now the **i915** card (`uevent`: `DRIVER=i915`, PCI `8086:56A0`) and exposes no `mem_info_vram_used`, so `lib.sh`'s `vram_mb()` answers 0 for it; `--list-devices`'s "free" is the Vulkan heap **budget**, which anvil reports statically — it printed 14659 MiB free before a 4.9 GiB load, during it, and after teardown. The A770 columns below are therefore the server's own `common_memory_breakdown_print` accounting, printed at `-lv 4` | **MEASURED** (all three, on this box) |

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
            (UNCHANGED on both cards: one file, one hash)
local       aion/models/renderer/Ministral-3-8B-Instruct-2512-Q4_K_M.gguf   (gitignored)
serve 9070  llama-server -m <file> -ngl 99 -c 16384 -fa on \
              -ctk q8_0 -ctv q8_0 --host 127.0.0.1 --port 8081 --jinja -np 1 --temp 0.5
serve A770  the SAME line + --device Vulkan1, on port 8091
            (real/llamacpp/probe_a770.sh also passes -lv 4 — logging only; it is what
            makes the server print the buffer accounting §4's VRAM column reads)
load        the 2512 Mistral3 arch loads in llama.cpp v1.0.0 (no mmproj needed for text)
```

**MEASURED** (the gate's own run: 300-token budget, a 200-word request so the rate is
a rate and not a 51-token burst; the A770 column is this unit's three generations of
the same shape):

| metric | 9070 gate run | 9070 cold first run | A770 (three generations) |
| --- | --- | --- | --- |
| TTFT | **506 ms** (includes prompt processing) | 763 ms | **793.8 ms first, then 152.0 / 151.8** (mean 365.9) |
| decode | **68.1 tok/s** sustained | 69.5 tok/s | **41.1 tok/s** sustained (41.13 / 41.14 / 41.15) |
| tokens generated | **300** | 51 (stopped at EOS on a short prompt) | **300 / 300 / 300** |
| VRAM | **6031 MiB** loaded at ctx 16384 / KV `q8_0`; 6087 MiB peak request | same | **5953 MiB** device-local (model 4662 + KV 1156 + rotation 2.7 + compute 132) |
| idle before load | 65 MiB (card free) | 2179 MiB (another worker's share just released) | 14659 MiB free of 16288 (the driver's static budget — §0) |

The gate run is the faster one for one boring reason worth stating: the second load
reads 5 GB that is already in the page cache and runs on a warmed Vulkan pipeline
cache. **INTERPRETATION:** neither run is a "best case" — they bracket a warm box,
which is the steady state.

**THE A770 COLUMN, AND ITS HONEST DELTA.** Decode is **41.1 tok/s against the 9070's
68.1** — the A770 runs the same file, same quant, same KV at **0.60×** the 9070's
rate, consistently across three generations (41.13 / 41.14 / 41.15, so it is a rate,
not a burst). VRAM is **5953 vs 6031 MiB**: the same footprint within 1.3%, which is
what one file and one quant policy predict. TTFT is **not** a cross-card quantity on
this prompt shape — it is dominated by fixed per-request cost, not by prompt length:
the A770's 793.8 ms first generation is a cold pipeline (first shader compile, first
touch of 5 GB of page-cached weights) and its steady state is 152 ms, while the
9070's own pair (506 ms warm / 763 ms cold) shows the same effect at a different
magnitude. Read TTFT here as a per-request latency on a warm box, for either card,
and do not read it as a prefill rate. **INTERPRETATION:** the split does not pay for
the A770's slower decode in latency terms — the renderer is prose-only and
latency-tolerant (§1's own profile) — so what the split buys is VRAM headroom on the
9070 (§4) and what it costs is a ~40% slower voice.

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

### 2.1 The DMN served as an EMBEDDER (port 8084) — the Judge's real features

The SAME weights as §2, served for a second purpose: `/v1/embeddings` is how the
Judge reads the DMN's last hidden state instead of the CPU tier's hash stub
(`aion/aion/judge/embedder.py`, `LlamaEmbedder`). Its own port and its own serve
line, because `--embeddings` is a serving MODE — llama.cpp's own help calls it
"restrict to only support embedding use case" — so one server does not do both
jobs, and a chat seat left in that mode is a seat that cannot talk.

```
repo/file   unsloth/Qwen3-VL-8B-Instruct-GGUF
            Qwen3-VL-8B-Instruct-Q4_K_M.gguf
size        5027785568 bytes                    (the §2 row's file, unchanged)
sha256      108e7ff92b78eefd3db4741885104acba514255c11b617d3c7b197a5f46efe89
            (UNCHANGED on both cards: one file, one hash)
local       aion/models/dmn/Qwen3-VL-8B-Instruct-Q4_K_M.gguf   (gitignored)
serve 9070  llama-server -m <file> -ngl 99 -c 4096 -fa on \
              -ctk q8_0 -ctv q8_0 --embeddings --pooling last \
              --host 127.0.0.1 --port 8084 -np 1
serve A770  the SAME line + --device Vulkan1, on port 8092
            (real/llamacpp/probe_a770.sh also passes -lv 4 for the buffer accounting)
no -mm      embedding text needs the text tower only, and the mmproj is ~1.2 GiB of
            the VRAM the chat line (§2, 7437 MiB) spends
endpoint    POST /v1/embeddings {"input": ["text", ...], "model": "dmn"}
         -> {"data": [{"index": i, "embedding": [4096 floats]}, ...],
             "usage": {"prompt_tokens": n, "total_tokens": n}}
```

The flags that are not optional, and the numbers they produce (**MEASURED** here;
the `--pooling last` row is read from the server's own log, and `--embeddings` was
also measured as a REFUSAL):

| what | 9070 (Vulkan0) | A770 (Vulkan1) |
| --- | --- | --- |
| `--embeddings` | the mode flag, **MEASURED as a refusal**: a server started without it answers `POST /v1/embeddings` with HTTP 501 and the message "This server does not support embeddings. Start it with --embeddings", in 0.4 ms | **the same refusal, MEASURED here**: HTTP **501 in 9.0 ms**, body ``{"error":{"code":501,"message":"This server does not support embeddings. Start it with `--embeddings`","type":"not_supported_error"}}`` |
| `--pooling last` | **REQUIRED**: this GGUF declares no pooling type — server log `model default pooling_type is [-1], but [3] was specified` — and `last` is "last hidden state" | **the same log line**, same requirement |
| dim | **4096**, L2 norm 1.0 (`--embd-normalize 2`, the server default) | **4096**, L2 norm **1.000000** |
| `/v1/embeddings` vs `/embedding` | the OpenAI path answers `data[i].embedding`; the native one answers a nested `[[[4096]]]`. The client uses the former | same endpoint, same shape |
| VRAM | **5014 MiB** loaded at ctx 4096 (idle 65 MiB), peak **5042 MiB** | **4936 MiB** device-local (model 4455 + KV 306 + rotation 2.8 + compute 172; the server's own accounting, §0) |
| batching | **46.1 ms/text at batch 1, 42.1 at 8, 37.0 at 32, 30.2 at 64, 29.4 at 128**; 128 rows in one request answered in 3.76 s. The client's default batch is 64 | **143.8 / 139.1 / 139.0 / 139.3 / 139.6 ms/text — FLAT**: batching buys nothing on this card, and 128 rows in one request take **17.86 s** |
| determinism | the same text across repeat requests returns byte-identical vectors, and a text duplicated inside one request embeds identically | **the same**: across requests max &#124;Δ&#124; = 0.000e+00, and inside one request max &#124;Δ&#124; = 0.000e+00 |
| coverage | the committed 6000-row Judge corpus (`fixtures/judge/corpus.jsonl`) embeds in **222 s (27.0 texts/s)** at batch 64 — the real-tier gate's dominant cost | **not re-measured on the A770**; the measured curve predicts **838 s (~14 min)** for the same 6000 rows at the client's batch 64 (94 requests × 8.92 s) — **PROJECTION** |
| empty input | refused by the server, HTTP 400 `Input content cannot be empty`; the client refuses it first, naming the row | not re-measured: the client refuses it before the wire, so the shape is card-independent |
| fail-closed | **MEASURED** through the shipped driver: with no endpoint the client raises a typed `EmbedderUnavailable` naming the URL and the bound, and `embed_bench.py` exits **2** rather than printing a one-column table | not re-measured: that seam is client-side and the card does not enter it |

**THE A770's EMBEDDING COST TRACKS THE NUMBER OF TEXTS, NOT THEIR TOKENS**
(**MEASURED**): the batch curve is flat — 143.8 ms for one text, 139.6 ms per text
with 128 of them in one request — where the 9070's falls 46.1 → 29.4. One long text
is the control that says why: a single **1231-token** text answers in **1.645 s, i.e.
1.34 ms/token**, so a 35-token text's token cost is ~47 ms and the other ~90 ms is
per-text. **INTERPRETATION:** the A770's embedding path does not amortize many SHORT
sequences, which is exactly the shape the Judge sends (one candidate at a time, and
the corpus at batch 64). The consequence is measured, not projected, for a single
call: ~139 ms per candidate against the 9070's ~46 ms at batch 1; for the whole
corpus it is the PROJECTION above (~14 min vs 222 s). The split moves this seat for
**VRAM** — DMN + CEN hold 13141 MiB of the 9070's 16304 (§4) and this seat's ~5 GB
does not fit beside them — so a 3× slower embedder is the price of the fit, and it is
recorded here rather than argued away.

**THE MEASUREMENT THIS SERVING LINE EXISTS FOR** — the hash-vs-real ECE table,
`bash aion/scripts/check-real-embedder.sh`, held-out split (n=1980), Venn-Abers
primary, same corpus / same split / same 400-step fit for both columns
(**MEASURED**, 2026-11-19):

| features | ECE (mean) | novelty | relevance | safety | mean interval width | acc |
| --- | --- | --- | --- | --- | --- | --- |
| hash(32) | **0.0127** | 0.0197 | 0.0104 | 0.0079 | 0.0096 | 0.9227 |
| real(4096) | **0.0170** | 0.0317 | 0.0097 | 0.0095 | 0.0093 | 0.9241 |

Both columns clear the Phase-3 bound (ECE ≤ 0.05). The real features land **+0.0043
ECE (worse) and +0.0014 accuracy (better)**, with slightly narrower intervals.
**INTERPRETATION:** both deltas sit inside one 15-bin ECE's noise at n=1980, so the
honest reading is "no measured advantage on this corpus" rather than "real is
worse". That is a fact about the corpus, not the seat: the fixture labels come from
a generator whose families (code / guard / prose / task / external / param) a
32-slot symbol hash already separates, so this corpus measures the embedder's TASK,
not its ADVANTAGE. Whether the DMN's own features help on real candidates is a
question only a real run can answer — the table makes the comparison reproducible,
which is what it can do.

---

## 3. Seat C — CEN, DeepSeek-R1-Distill-Llama-8B (REVISION 7: the substrate swap)

The CEN's job is narrow: fuzzy request → ONE strict Prolog goal the immutable axiom
core can actually solve, plus holding retrieved context. The human ruled
(`plan` REVISION 7): CEN = the distill on this same Vulkan stack, SenseNova dropped
from the roster entirely — its supportability never materialized (no vLLM, a
load-time GGUF refusal, a gated official repo, one open mirror WRONG by +1.0 on all
81 norm tensors — the record keeps it, `handoff-aion-cen-seat-result`).

```
repo/file   unsloth/DeepSeek-R1-Distill-Llama-8B-GGUF
            DeepSeek-R1-Distill-Llama-8B-Q4_K_M.gguf
size        4920737216 bytes
sha256      0addb1339a82385bcd973186cd80d18dcc71885d45eabd899781a118d03827d9
local       aion/models/cen-r1/DeepSeek-R1-Distill-Llama-8B-Q4_K_M.gguf   (gitignored)
serve       llama-server -m <file> -ngl 99 -c 16384 -fa on \
              -ctk q8_0 -ctv q8_0 --host 127.0.0.1 --port 8083 --jinja -np 1 --temp 0.6 \
              --reasoning-budget 512
prompt      translate._GOAL_PROMPT, variant **V3** of the prompt-shape benchmark
            (§3.1: vocabulary + 3 verified worked examples + strict output
            contract), served at **temp 0.6** — the temperature was measured and
            NOT changed
load        the standard Llama arch loads in llama.cpp v1.0.0; reasoning arrives in
            `reasoning_content` (MEASURED, captured by the probe) and the answer in `content`
```

**MEASURED** (the gate's own run; the bar is a CAPABILITY bar: plain answers 42, AND
at least one of three shaped samples yields a goal the real engine ANSWERS —
single-shot goal quality at temp 0.6 varies, so the hit rate is printed, not
hidden):

```
plain    first-token 47.6 ms / 101.61 tok/s — '42': yes (load-integrity probe)
shaped   first-token 120.7 ms / 99.43 tok/s — 2/3 goals SOLVED on the real axiom core
         (bindings {'Term': 'cand_derived_b'}); reasoning 2127 chars mean (reasoning_content)
4k       first-token 1313.0 ms / 93.72 tok/s — prompt 4085 tok; the sample goal arrived
         malformed (no-goal) — the 16k ctx holds, a longer budget is the lever
VRAM     5704 MiB loaded (+5639 over idle), 5784 MiB peak — FULLY RESIDENT, no offload
```

**VERDICT: GREEN.** Against the retired seat, measured on the same card: decode
**~100 tok/s vs 0.8** (≈125×), TTFT **120 ms vs 11 s** at the CEN-shaped probe,
VRAM **5.8 GiB resident vs 11–18 GiB offloaded** (half the card freed for DMN +
renderer), and the ctx ceiling of the old placement (~10k) is gone at the 16k
serving default. **INTERPRETATION:** what the swap bought was not just speed —
it is a standard architecture on the same stack as every other seat (one serving
path, one quant policy, no `trust_remote_code`, no provenance risk), and the
CEN's latency headroom means the ODE's cadence regulation stops being forced.

### 3.1 The prompt-shape benchmark — what the seat is ASKED, measured

The live M1–M7 run missed M6 (aggregate table hit-rate 0.4788 against the 0.60
band, final rung 0.3333) with **zero stale serves** — the hit rate was not a
memory fault but a TRANSLATION shortfall: the CEN declined 114 of 540 calls
(`real/metacircular/results.json`). The prompt shape is the lever the plan
sanctions for that, so it is measured like anything else:
`real/llamacpp/cen_prompt_bench.py` over a fixed 28-request corpus
(`cen_prompt_bench.jsonl`: 10 direct, 4 indirect, 4 negated, 6
vocabulary-misleading naming predicates the core lacks, 4 loaded behind ~4k
tokens of the probe's own retrieved-term filler).

**Method, so the numbers are attributable.** The bench serves THIS seat with the
pinned line above (`--temp` is its one parameter), sends the production request
body (`DistillCen.request_body`), reads the answer with the production reader
(`DistillCen.parse_reply` → `extract_goal_text`), and asks the REAL axiom core
whether the goal parses and answers — the same judgement the run makes. 3
samples per request per variant, 84 calls per cell. Every few-shot example is
solved on the core before it may enter a prompt.

**MEASURED** (2026-11-18, one GPU phase per temperature, `models/.gpu.lock`
held throughout; solved = the goal parsed AND the core answered it):

| variant | temp | solved | declined | unparseable | mean goal nodes | distinct goals | latency mean / p50 / p95 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| V0 baseline (pre-unit prompt) | 0.6 | **0.3214** (27/84) | 0.4524 (38) | 8 | 3.13 | 26/46 | 8989 / 5839 / 21370 |
| V1 = V0 + strict-format contract | 0.6 | 0.4048 (34/84) | 0.4524 (38) | 6 | 3.02 | 27/46 | 7726 / 5275 / 20937 |
| V2 = V0 + 3 few-shot examples | 0.6 | 0.4286 (36/84) | 0.2500 (21) | 7 | 2.98 | 27/63 | 7650 / 5440 / 20878 |
| **V3 = V0 + contract + examples (SHIPPED)** | 0.6 | **0.5119** (43/84) | **0.1548** (13) | 4 | 2.93 | **35/71** | 5876 / 4189 / 20987 |
| V0 control at the lower temp | 0.2 | 0.3810 (32/84) | 0.4286 (36) | 5 | 3.06 | 29/48 | 7759 / 5589 / 20786 |
| V4 = V3 at temp 0.2 | 0.2 | 0.5476 (46/84) | 0.1667 (14) | 3 | 2.97 | 30/70 | 6922 / 4737 / 20888 |

Decline reasons for V0 → V3 (**MEASURED**): `junk-prefix` (a conjunction in front
of the goal) 14 → 5, `no-goal` (prose) 15 → 3, `juxtaposed` (operands separated
by whitespace — the class that killed the diagnostic pass) 1 → 1, `unparseable`
(the engine rejected the goal: the only RED class) 8 → 4.

**WHAT SHIPPED, AND WHAT DID NOT.** V3, at the seat's existing **temp 0.6**. The
temperature was not lowered: V4's +0.036 over V3 is inside one binomial standard
error at this sample size (~0.055), and the V0@0.2 control shows **temperature
alone** moves solved rate by as much (+0.06) — so the shipped row is V3, whose
prompt change is worth +0.19 solved and −0.30 declines at the same temperature.
If a future run wants the lower temp it must band that decision itself; nothing
here resolves it.

**ANTI-GAMING (the R1 watch, MEASURED not asserted):** the rule was to REJECT a
variant whose distinct-goal count collapses >30% below V0 while solved rises.
V3's distinct count **rose** (26 → 35, 1.35× baseline) while mean goal nodes fell
6% (3.13 → 2.93) — shorter goals, not one repeated goal. **No variant was
gaming-shaped**; V3 is shippable on this criterion with margin.

**By-request-kind, V0 → V3** (**MEASURED**): direct 0.5667 → 0.6000, indirect
0.0000 → 0.5833, negated 0.2500 → 0.5000, vocabulary-misleading 0.2778 → 0.2222,
4k-context 0.1667 → 0.6667. The flagship gains are exactly the shapes the old
prompt had no contract for; the misleading kind did not improve (a prompt cannot
teach a predicate the core does not have — the honest reading is that those
requests SHOULD become declines, and they mostly still do).

**Re-measurement.** `python3 real/llamacpp/cen_prompt_bench.py --variants
V0,V1,V2,V3 --temp 0.6` reproduces the 0.6 table (sampling is unseeded, so
expect variation, not identical bytes); `--variants VSHIP --ship-check V3
--check-only` re-proves with NO GPU that the prompt `translate.py` ships is
byte-identical to the variant this table calls SHIPPED.


---

## 4. The A770 — run 3's placement, and what it costs

Run 3 splits the roster across the two cards: the 9070 keeps DMN + CEN + the
sleep-time twin, and the RENDERER and the EMBEDDER move to the A770. The split's
justification is **VRAM, not speed** — the two seats that move are the two whose
footprint does not fit beside DMN + CEN on a 15.9 GiB card — and the tables above
carry the speed consequence honestly (§1: −40% decode; §2.1: 3× slower per text).

| seat | card | VRAM (**MEASURED**) | why it is there |
| --- | --- | --- | --- |
| DMN (§2) | 9070 | 7437 MiB (vision tower resident) | the firehose seat; its mmproj path is measured in §2 |
| CEN (§3) | 9070 | 5704 MiB | the translate seat, same stack, fully resident |
| renderer (§1) | **A770** | 5953 MiB | prose-only and latency-tolerant; moves for the 9070's headroom |
| embedder (§2.1) | **A770** | 4936 MiB | ~5 GB does not fit beside DMN + CEN |

**The co-residency arithmetic** (**INTERPRETATION**, on the MEASURED numbers above):
DMN 7437 + CEN 5704 = **13141 MiB of the 9070's 16304** — run 3's "13.2 GiB" is that
pair plus the twin, which this unit did not measure — so ~3.1 GiB is left, less than
the embedder's 4936 MiB: the embedder cannot stay. On the A770, renderer 5953 +
embedder 4936 = **10889 MiB of 16288**, so both moved seats can be resident at once
with ~5.4 GiB to spare. That is the whole of the placement argument, and it is
arithmetic on measurements rather than a claim about them.

**What this unit did NOT measure**, so the run-3 protocol owns it: the sleep-time
twin's footprint on the 9070 (its weights are on disk, but this probe serves the
INSTRUCT weights only), any concurrency between the two cards' seats, and the
renderer's prose quality beyond the samples quoted in §1 (the same three prompts at
the same shape, judged by eye as before).

**Reproduce**: `bash aion/real/llamacpp/probe_a770.sh` — ports 8091 (renderer) /
8092 (embedder) / 8093 (refusal), every serve `--device Vulkan1`;
`SEATS=embedder` runs one phase, `DEVICE=Vulkan0` runs the same probe against the
9070 for a like-for-like comparison. It holds `models/.gpu.lock` for the whole run,
serves → measures → tears down every phase, and exits 0 only when all three phases
are GREEN.

---

## 5. Reproduce

```
bash aion/real/llamacpp/build-llamacpp.sh          # once: pinned source build → /opt/llama.cpp-v1.0.0
bash aion/scripts/check-real-llamacpp.sh           # the opt-in gate: all three seats, one at a time
bash aion/real/llamacpp/probe_renderer.sh          # or one seat on its own
bash aion/real/llamacpp/probe_dmn.sh
bash aion/real/llamacpp/probe_cen.sh
bash aion/real/llamacpp/probe_a770.sh              # the A770 column of §1/§2.1 (§4):
                                                   # renderer + embedder + the 501 refusal,
                                                   # all --device Vulkan1, ports 8091-8093
python3 aion/real/llamacpp/cen_prompt_bench.py --variants V0,V1,V2,V3 --temp 0.6
                                                   # the prompt-shape table (§3.1)
bash aion/scripts/check-real-embedder.sh           # the hash-vs-real ECE table (§2.1):
                                                   # serves the DMN as an embedder (port
                                                   # 8084), prints the table, tears down
```

Downloads are **not** automated anywhere in this lane: fetch the three files from
the URLs above into `aion/models/<seat>/` (`curl -L -C -`), by hand, once. The gate
probing a seat whose weights are absent prints one `SKIP` line; with no weights at
all it exits 0 having done nothing.

**The GPU lock.** Every probe holds `/workspace/aion/models/.gpu.lock` (flock) for
its whole load+serve+probe phase and releases it between seats. It covers BOTH
cards: the 9070 is shared with another worker's measurements and the A770 carries
the desktop, so a probe that loaded beside another seat would be measuring a
contended card. `AION_GPU_LOCK_TIMEOUT` (default 3600 s) is how long a probe will
wait for the lock.

**What these numbers are not.** They are single-request timings on a card that a
second worker shares: TTFT includes prompt processing for a ~20-token prompt, so
these are the *floor*, not a throughput claim under batching (`-np 1`, one slot,
by design — a seat probe is not a load test). The DMN figure in particular is the
one the plan expects to be the throughput-critical path, and nothing here measures
it under concurrency, with a 16k context full, or against vLLM — that comparison
is a separate unit.
