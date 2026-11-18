# The CEN seat on the RX 9070 — bring-up record

**Verdict line: `CEN seat on 9070: tight — 0.8 tok/s decode, TTFT 4.7 s at 26 tokens and
12.5 s at 97 tokens, with 14 of 32 layers in host RAM and a hard context ceiling of about
10k tokens; usable because the ODE regulates cadence by design, but the A770 is the fix.`**

Everything below is MEASURED on this box unless a line says INTERPRETATION or PROJECTION.
The measurement scripts are `real/cen/probe_cen.py` (the probes) and
`scripts/check-real-cen.sh` (the opt-in gate).

---

## 1. What the seat is

| | |
|---|---|
| model | `sensenova/SenseNova-Loop-9B` — looped decoder B(B(h)), 24 distinct → 32 physical layers run as **56 visits**, 2-stream mHC router (Sinkhorn, 20 iters), hybrid linear/full attention, text+image in, text out, 512k ctx |
| card | AMD Radeon RX 9070, 16 GB, gfx1201 — **17095983104 B = 15.92 GiB** total |
| stack | python 3.14.10, **torch 2.15.0 ROCm** (pacman `python-pytorch-rocm`), **transformers 5.18.0** (pinned, see §4), accelerate 1.16.0, safetensors 0.8.0 |
| loop setting | `loop_settings {start 4, end 28, eval_count 2, counts [2]}` — the release's loop 2 |
| thinking | ON (`enable_thinking=True` in the chat template) |
| context | 524288 declared, yarn factor 2 |

## 2. Where the weights came from (read this before re-running)

The official repo is **GATED**: `HTTP 401`, `x-error-code: GatedRepo`, "Access to model
sensenova/SenseNova-Loop-9B is restricted." The API metadata is public, the bytes are not,
and this box holds no HF token. The only accessible copy of the same weights is the
community re-export **`nativ-community/SenseNova-Loop-9B-bf16`** (16 files,
18852428131 B, 4 bf16 shards, ships the official `modeling_sensenova_loop.py` at exactly
18968 B, states it was converted from official revision `329a65f7…` — the sha the API
reports — and that its 96 mHC router tensors are byte-identical to the source FP32).

**That re-export does not load as-is, and it does not fail loudly.** Two defects, both
found by measurement, both fixed by `real/cen/convert_mlx_keys.py`:

1. **Names and conv layouts are MLX's**: `language_model.model.*` + `vision_tower.*` and
   channels-last convs, where the model wants `model.language_model.*` + `model.visual.*`.
   Loaded raw, every tensor is reported MISSING, the model is randomly initialised, and it
   generates `!!!!…` at full speed.
2. **The RMSNorm offset, which is the one that cost the bring-up**: `Qwen3_5RMSNorm`
   initialises `weight = zeros` and applies `x * (1.0 + weight)`, so the release's norm
   weights sit near zero. The MLX export rewrote them into MLX's plain `x * weight`
   convention — **+1.0 on 81 tensors**: every layer's `input_layernorm` and
   `post_attention_layernorm` (32+32), the 8 `q_norm` + 8 `k_norm` of the full-attention
   layers, and the final norm. Under the HF code that becomes `1 + (w+1) = w+2`: every
   pre-norm scale ~2× too strong, the residual stream grows monotonically
   (mean|x| 0.33 → 10.17 over the 56 visits) and the LM head decodes mojibake. No
   exception, no warning, full speed.

The second one is invisible to any key or shape check — the shapes are identical. What
found it was a **byte-level diff against an independent copy of the official tensors**:
`letechlead/SenseNova-Loop-9B-FP8` re-hosts the official keys (its shards 00001–00003 are
byte-size-identical to the official repo's, and it ships the official modeling file at the
same sha256 `26e11d35…`). Of the tensors comparable without FP8 dequantisation: **407
bit-identical, 81 differing by exactly +1.0, 24 differing by ≤ 0.002** (`dt_bias`, bf16
rounding). The 81 are exactly the five suffixes above. Exception handled: `linear_attn.norm`
is a `Qwen3_5RMSNormGated` (weight init ones, plain `x * w`) and is **not** in the +1 set,
so it must not be shifted.

`convert_mlx_keys.py` now does rename + 2 conv permutes + the norm shift, and **asserts**
rather than hopes: it builds the model on the meta device to read the expected state_dict
and requires a bijection onto it with an exact shape match for every tensor.
MEASURED output: `856 tensors, bijection onto the model's 856 state_dict entries, every
shape matches after 25 conv permutes; 81 (1+w) norm weights shift back by -1`.

### Files and hashes

Downloaded to `aion/models/cen/SenseNova-Loop-9B-bf16/` (gitignored), converted to
`aion/models/cen/SenseNova-Loop-9B-hf/` — **18.832 GB, 856 tensors, 5 shards**. The loader
must point at the `-hf` directory.

```
a4aeebafcf2e0711942cf848899be66016f8d14a889f9ede07bca099c28f715  chat_template.jinja
f6e8dbd1d5cf63d535d2d2198e2348caabb7f0c8351669627cf1ae3997f91389  config.json
f288bb4281580138395c6acc7b3adb62f45c21530bc0708cb2cf9edf093f6a4f  generation_config.json
ebf1b65bfa0afb1307634aeba7190140203e89f449a1f51161f85fc16356aae4  model-00001-of-00004.safetensors
8a6c4812a15c07dd7dda5727de4f392dc9368d69c25c35c025356c09cfa89efc  model-00002-of-00004.safetensors
34e8670852370d4b71f82923151e573643a29f8de28b1794b367222be89be271  model-00003-of-00004.safetensors
194a4416616c7e7d46b2e5d152f6500d1139a4e4ae7e4f59d302a3aaebf63a74  model-00004-of-00004.safetensors
f94f0180750798acdf0e6be8185d04cb596b75ab8bb6285c3c2a8e11cb90a197  model.safetensors.index.json
26e11d3522aa730c0ba031340ce42632bc2834da8cc0b6804006bb207d979a5b  modeling_sensenova_loop.py
06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523  tokenizer.json
```

## 3. The load strategy that worked

`device_map="auto"` **is not usable for this model on this stack**: accelerate leaves every
CPU-offloaded parameter on the **meta** device, `generate()` then raises
`Tensor.item() cannot be called on meta tensors`, and the eager attempt that does run
answers garbage (`!!!!…`) with no error at all. `dispatch_model()` without a weights map
cannot materialise those tensors back.

What works is **head-offload** — load into host RAM (`low_cpu_mem_usage=True`, no
`device_map`), then place explicitly and wrap each decoder layer so it moves its own inputs:

```python
model = AutoModelForCausalLM.from_pretrained(MODEL, trust_remote_code=True,
    dtype=torch.bfloat16, low_cpu_mem_usage=True, attn_implementation="sdpa")

# on the card: embedding, the TAIL of the layers, lm_head, final norm, rotary
for m in (model.model.visual, lm.embed_tokens, model.lm_head, lm.norm, lm.rotary_emb):
    m.to("cuda:0")
# the FIRST `cut` layers in host RAM (cut chosen so the card stays under budget)
for i, layer in enumerate(lm.layers):
    layer.to("cuda:0" if i >= cut else "cpu")
# each layer moves its own inputs: the text model builds position_embeddings and the
# masks ONCE and hands the same objects to all 32 layers, so a pre-hook on the boundary
# leaves the next layer mismatched (MEASURED: apply_rotary_pos_emb mixing cuda:0 and cpu)
lm.layers = nn.ModuleList([_DeviceWrap(l, dev(i)) for i, l in enumerate(lm.layers)])
```

Why the **tail** and not the head: the offload boundary is crossed ONCE per token instead
of once per offloaded layer, and the embedding (2.03 GB) costs nothing on the host because
its output is a few KB. Why the **embedding stays on the card**: `model.device` must be
the accelerator or `generate()` puts `input_ids` on the CPU and the first `embed_tokens`
fails. Budget used: `--gpu-mem 13.5GiB --vram-reserve-gib 1.5`, which puts **18 of 32
layers on the card, 14 in RAM**, `meta params 0`, 12456 MiB of VRAM after load, 40.7 s to
load.

## 4. Deps

| | |
|---|---|
| worked | `torch 2.15.0 ROCm` (already), `transformers==5.18.0`, `accelerate 1.16.0`, `safetensors 0.8.0`, `sentencepiece`, `protobuf` |
| **transformers must be 5.18.0** | 5.23.0 (pip head) breaks the remote code: `modeling_sensenova_loop.py:325` returns `hf.Qwen3_5ModelOutputWithPast`, **removed** in 5.23.0 (renamed `BaseModelOutputWithPast`). AttributeError at the first generation call, after a clean-looking load. 5.18.0 is what the checkpoint declares. 5.20.2 and 5.22.2 also run (same numbers); nothing above 5.22 works. |
| `autoawq` | **not installed, deliberately.** The checkpoint has no official quant variant (the API lists no AWQ/GPTQ/GGUF/FP8 file at all) and `autoawq` is CUDA-centric; quantising this custom arch would have been a second unknown on top of a bring-up that already had one. Its absence is a recorded choice, not a failure. |
| `torchvision` | not installed — and not needed for text-only. Installing it from pip would drag a pip `torch` over the pacman ROCm build. |
| `flash-linear-attention`, `causal_conv1d` | **not installed, and this is on the hot path**: 24 of 32 layers are linear-attention, and `transformers` falls back to reference PyTorch (`chunk_gated_delta_rule`, `causal_conv1d_fn`, …) with a warning. The 0.8 tok/s below is the **unoptimised** number; whether gfx1201 binaries of those kernels exist was not tested. |

## 5. The three probes (MEASURED)

`CNC_CEN_MODEL=aion/models/cen/SenseNova-Loop-9B-hf python3 real/cen/probe_cen.py
--probe all` — placement: 18 layers on the card, 14 in RAM, 0 meta params.

| probe | prompt tok | new tok | TTFT | decode | wall | VRAM peak |
|---|---|---|---|---|---|---|
| (a) plain, "what is 17+25" | 26 | 27 (stopped at eos) | **4679 ms** | **0.81 tok/s** | 37.0 s | 13843 MiB |
| (b) CEN-shaped, thinking ON | 97 | 512 (hit the cap) | **12529 ms** | **0.82 tok/s** | 635.0 s | 13869 MiB |
| (c) long context, **3997 tok** | 3997 | 128 (cap) | **408991 ms** | **0.64 tok/s** | 609 s | 14216 MiB |
| (c+) the same probe at 7485 tok | 7485 | 128 (cap) | **765813 ms** | **0.59 tok/s** | 981 s | 15200 MiB |

Row (c) is the brief's 4k-context probe; (c+) is the same ask at twice the context, added
because it is where the seat starts to bend. Prefill throughput is **~9.8 tok/s** at both
sizes (3997 tok in 409 s, 7485 tok in 766 s) — i.e. long context costs time LINEARLY at
about a tenth of the decode rate, which is the signature of the reference chunked kernel
running on a partly-host-resident model rather than of anything bandwidth-shaped.

Cold-call TTFT (the very first generate after load) is **24082 ms**; (a) above is the warm
one. The 24082 ms is kernel autotuning in the reference linear-attention path, not disk.

### (b) is the one that matters, and it passed

Asked to translate *"who is blocked from the effector?"* into one strict Prolog goal with
`enable_thinking=True`, it emitted a reasoning trace that **works the predicate arity out
loud** — "`blocked_from(X, effector)` treats `effector` as a constant, not using
`effector/1` … `blocked_from(X,Y), effector(Y)` would be two goals, not one" — and then
**`blocked_from(X, effector).`** The shape check confirms `goals_with_args: 1`,
`has_single_goal: true`. That is the CEN's actual job performed correctly, on the seat.

### (c) is the weak point, three ways

* **TTFT is minutes, not seconds.** 6.8 minutes at 4k tokens, 12.8 minutes at 7.5k. A
  prefill this slow is a prefill you plan around: the CEN can hold retrieved context, but
  it cannot be *given* fresh context on the ODE's cadence.
* **The goal it emits at 4k is parseable but WRONG**: `knows(agent_i, proposition_j).` —
  a single well-formed goal, lifted from a filler term instead of answering the question.
  The shape check passes and the answer is still bad, which is exactly why a shape check
  is not a quality metric. At 7.5k it does not even produce a single goal
  (`goals_with_args: 0`) inside 128 tokens. **The 97-token (b) probe is the seat's real
  operating point; the long-context regime is not.** Quality at 4k needs a goldset, which
  this unit did not build.
* **~15k tokens is a wall**: it **OOMs inside `torch_chunk_gated_delta_rule`** at 15.24 GiB
  allocated, twice — at 14 GiB and again at 13.5 GiB with `expandable_segments`. The
  `intra_chunk_attn` tensors are (chunk × heads × chunk) in the reference kernel; a fused
  kernel would not have this profile, and this is the single most likely place an
  `fla`/`causal_conv1d` install would move the ceiling.

## 6. Verdict

**`tight`.** Reasons, in the seat's own terms:

* **Decode 0.8 tok/s is genuinely slow** — but the CEN's latency is exactly what the ODE
  throttles around by design (the brief's own cadence argument), and a CEN reduction is a
  *discrete* event with a goal at the end, not a stream a human waits on. 512 tokens of
  thinking took 10.6 minutes; a real reduction at 512 tokens will too.
* **The card is the binding constraint, not the model.** 18.75 GB of bf16 in 15.92 GiB of
  VRAM cannot fit, and every GB of offload costs decode rate. The A770 is the right fix
  and it is not a maybe: two cards make the seat fully resident, and the 9070 then keeps
  the DMN + renderer.
* **Context is the hard ceiling**: ~10k tokens is where this placement dies, against a
  declared 512k. The CEN holds *retrieved* context (the plan's own `top-k` slots), so this
  is survivable, but it is not the model's stated capability and must not be reported as
  if it were.
* **Two cheap levers, neither tested** (PROJECTION, each worth a later measurement):
  (i) `flash-linear-attention`/`causal_conv1d` or the Hub `kernels` builds would cut the
  24 linear-attention layers' cost substantially and free the memory the chunked kernel
  burns; (ii) `loop_settings.eval_count = 1` is a **config edit the code explicitly
  supports** (`execution_plan` accepts any `eval_count >= 1` as long as
  `counts == [eval_count]`) and removes ~1.75× of the compute — the ablation arm the plan
  wants anyway.

**Not viable** would be the verdict if the CEN had to serve waking, human-latency turns or
had to hold the 512k the model claims. It does neither.

## 7. What this record does NOT establish

* No quality claim beyond the one arithmetic check (`42`) and the one Prolog goal. There is
  no benchmark run here: no GAIA, no Terminal-Bench, no goldset.
* Loop 1 was **not** measured (only the release's loop 2); the fast mode is an untested
  config edit.
* No LightLLM, no llama.cpp, no vLLM path — transformers only. The GGUF path is another
  worker's.
* Concurrency, batching and continuous serving were not tested: one request at a time.
* The fp8 dequant path was **not** used for the seat — I only read its official-key
  tensors for the cross-check. It remains an independent fall-back source if the MLX
  re-export ever disappears.
