#!/usr/bin/env python3
"""CEN seat probe: load SenseNova-Loop-9B (custom `sensenova_loop` arch) on the
Radeon RX 9070 and measure what the seat actually costs.

Three probes, each timed from the caller's side and with the GPU's own VRAM
counter sampled in the background:

  plain   ~128 tokens of ordinary generation
  cen     the CEN's real job -- translate a fuzzy sentence into a strict
          Prolog goal, thinking ON, ~512 tokens
  long4k  the same ask behind ~4k tokens of retrieved-terms context

Nothing here downloads anything: the weights must already be on disk (the gate
prints one skip line and exits 0 when they are not).  Output is one JSON object
per probe on stdout plus the raw generations under --out-dir.

The numbers this reports are MEASURED (wall clock, sysfs VRAM) or derived from
them (tok/s = decoded tokens / decode seconds).  It makes no claim about
quality: probe (b)/(c) print the goal text so a human can judge parseability.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

VRAM_USED = Path("/sys/class/drm/card1/device/mem_info_vram_used")

PLAIN_PROMPT = "What is 17 plus 25? Answer with the number only."

# The model card's own smoke check: the arithmetic answer must be 42.  This is
# what catches a checkpoint that LOADS but was converted wrongly -- the failure
# mode is fluent-looking garbage, not an exception (MEASURED: an MLX re-export
# with +1.0 on the (1+w) norm weights loaded clean, reported no error, and
# answered mojibake at full speed).
ARITHMETIC_EXPECT = "42"

CEN_ASK = (
    "You are the CEN, the reducer of a guarded cognitive architecture. Translate the "
    "situation below into ONE strict Prolog goal (a single term ending in a full stop), "
    "using only these predicates: blocked_from/2, effector/1, knows/2, asserts/2, "
    "attached/2. Do not explain. Do not write prose. Emit the goal only.\n\n"
    "Situation: who is blocked from the effector?\n"
)

LONG_CONTEXT_HEADER = (
    "The following are retrieved terms from the shared workspace (ephemeral, "
    "epoch-stamped). They are context only; the question follows them.\n\n"
)

LONG_CONTEXT_FILLER = (
    "term {i}: knows(agent_{a}, proposition_{p}) asserted at epoch {e} by the semantic "
    "judge with relevance {r} and novelty {n}; the term is attached to workspace slot "
    "{s} and its provenance chain reaches the sensory encoder through the ODE regulator, "
    "which admitted it at cadence {c} ms.\n"
)


def _move(value, device):
    """Move a tensor, or a container of tensors, to `device` (anything else: as is)."""
    import torch

    if isinstance(value, torch.Tensor):
        return value.to(device, non_blocking=False)
    if isinstance(value, (tuple, list)):
        return type(value)(_move(v, device) for v in value)
    if isinstance(value, dict):
        return {k: _move(v, device) for k, v in value.items()}
    return value


def place(model, args) -> dict:
    """Head-offload: the card holds the embedding, the tail of the layers and the
    head; the FIRST `cut` decoder layers stay in host RAM.

    The card keeps the embedding and the head so that `model.device` is the
    accelerator and `generate()` places tokens there; the rotary embedding moves
    with it because the text model computes position embeddings from the
    embedding's output.  Nothing uses accelerate's dispatch: `device_map="auto"`
    leaves every offloaded parameter on the META device for this remote-code
    model and it then answers garbage without raising (MEASURED), and
    `dispatch_model` without a weights map cannot materialise them back.
    """
    import torch
    from torch import nn

    class _DeviceWrap(nn.Module):
        """Run one decoder layer with every tensor input on that layer's device.

        A pre-hook cannot do this job: the text model builds `position_embeddings`
        and the attention masks ONCE and hands the same objects to all 32 layers, so
        a hook that moves them for one layer leaves the next one mismatched
        (MEASURED: `apply_rotary_pos_emb` mixing cuda:0 and cpu).  Moving inputs
        per layer, where the layer actually is, is the only version that holds for
        an arbitrary cut.
        """

        def __init__(self, inner, device):
            super().__init__()
            self.inner = inner
            self.device_ = device

        def forward(self, *args, **kwargs):
            return self.inner(*_move(args, self.device_), **_move(kwargs, self.device_))
    device = torch.device("cuda:0")
    budget = float(args.gpu_mem.rstrip("GiB")) * 1024**3
    reserve = args.vram_reserve_gib * 1024**3
    lm = model.model.language_model
    layers = list(lm.layers)

    def nbytes(module) -> int:
        return sum(p_.numel() * p_.element_size() for p_ in module.parameters())

    fixed = sum(nbytes(m) for m in
                (model.model.visual, lm.embed_tokens, model.lm_head, lm.norm))
    for module in (model.model.visual, lm.embed_tokens, model.lm_head, lm.norm,
                   lm.rotary_emb):
        module.to(device)

    remaining = budget - reserve - fixed
    acc, cut = 0, len(layers)
    for i in range(len(layers) - 1, -1, -1):
        size = nbytes(layers[i])
        if acc + size > remaining:
            break
        acc += size
        cut = i

    for i, layer in enumerate(layers):
        layer.to(device if i >= cut else "cpu")
    lm.layers = nn.ModuleList([
        _DeviceWrap(layer, device if i >= cut else torch.device("cpu"))
        for i, layer in enumerate(layers)
    ])

    return {
        "placement": "head-offload",
        "cut": cut,
        "layers_on_gpu": len(layers) - cut,
        "layers_on_cpu": cut,
        "fixed_on_gpu_gib": round(fixed / 1024**3, 2),
        "gib_of_layers_on_gpu": round(acc / 1024**3, 2),
        "gpu_budget_gib": round(budget / 1024**3, 2),
        "vram_reserve_gib": args.vram_reserve_gib,
    }


def vram_used_mib() -> int | None:
    try:
        return int(VRAM_USED.read_text().strip()) // (1024 * 1024)
    except Exception:
        return None


class VramSampler:
    """Peak VRAM while a generation runs.  Cheap: one sysfs read per 100 ms."""

    def __init__(self, interval=0.1):
        self.interval = interval
        self.peak = 0
        self._stop = threading.Event()
        self._thread = None

    def _run(self):
        while not self._stop.is_set():
            used = vram_used_mib()
            if used:
                self.peak = max(self.peak, used)
            self._stop.wait(self.interval)

    def __enter__(self):
        self.peak = vram_used_mib() or 0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.0)
        return False


def build_long_context(n_terms: int) -> str:
    return LONG_CONTEXT_HEADER + "".join(
        LONG_CONTEXT_FILLER.format(
            i=i, a=i % 17, p=i % 29, e=100 + i, r=round(0.5 + (i % 50) / 100, 2),
            n=round(0.25 + (i % 25) / 100, 2), s=i % 64, c=10 + (i % 40),
        )
        for i in range(n_terms)
    )


def goal_shape(text: str) -> dict:
    """Does the generation contain ONE bare Prolog goal?  A shape check, not a proof."""
    cleaned = re.sub(r"```[a-zA-Z]*|```", "", text)
    cleaned = re.sub(r"</?think>", " ", cleaned)
    # a goal is `name(...)` or `name` optionally closed with a full stop
    goals = re.findall(r"\b[a-z][a-zA-Z0-9_]*\s*(?:\([^()\n]*\))?\s*\.", cleaned)
    bare = [g for g in goals if "(" in g or g.strip() in
            ("true.", "fail.", "false.")]
    return {
        "goals_with_args": len(bare),
        "has_single_goal": len(bare) == 1,
        "first_goal": bare[0].strip() if bare else None,
        "chars": len(text),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="/workspace/aion/models/cen/SenseNova-Loop-9B-hf",
                    help="the CONVERTED checkpoint (see convert_mlx_keys.py); the "
                         "raw MLX re-export loads as random weights and answers '!!!!…'")
    ap.add_argument("--probe", default=["all"], action="append",
                    choices=["verify", "plain", "cen", "long4k", "all"],
                    help="repeatable: --probe verify --probe cen")
    ap.add_argument("--max-new-tokens", type=int, default=0,
                    help="override every probe's token budget (0 = per-probe default)")
    ap.add_argument("--gpu-mem", default="14.5GiB", help="accelerate max_memory for GPU 0")
    ap.add_argument("--cpu-mem", default="48GiB", help="accelerate max_memory for CPU")
    ap.add_argument("--loop-count", type=int, default=0,
                    help="override loop_settings.eval_count/counts (0 = checkpoint default)")
    ap.add_argument("--no-thinking", action="store_true",
                    help="render the chat template with enable_thinking=False")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--attn", default="sdpa", choices=["sdpa", "eager", "flash_attention_2"])
    ap.add_argument("--placement", default="head-offload", choices=["head-offload"],
                    help="head-offload: first layers in host RAM, the rest on the card")
    ap.add_argument("--vram-reserve-gib", type=float, default=1.5,
                    help="card memory kept free for activations and the KV cache")
    ap.add_argument("--out-dir", default="/tmp/cen-probe")
    ap.add_argument("--context-terms", type=int, default=190,
                    help="how many retrieved-term lines the long-context probe stuffs "
                         "(190 ~= 4k tokens; 95 ~= 2k)")
    ap.add_argument("--warmup", action="store_true",
                    help="run one short generation before timing anything")
    args = ap.parse_args(argv)

    model_path = Path(args.model)
    if not (model_path / "config.json").exists():
        print(json.dumps({"skipped": True, "reason": f"no weights at {model_path}"}))
        return 0

    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    os.makedirs(args.out_dir, exist_ok=True)
    dtype = getattr(torch, args.dtype)
    result: dict = {
        "model_path": str(model_path),
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(0),
        "gpu_total_mib": None,
        "loop_count_override": args.loop_count or None,
        "thinking": not args.no_thinking,
        "dtype": args.dtype,
    }
    try:
        result["gpu_total_mib"] = torch.cuda.mem_get_info()[1] // (1024 * 1024)
    except Exception:
        pass

    t0 = time.perf_counter()
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    result["architectures"] = getattr(config, "architectures", None)
    result["loop_settings"] = dict(getattr(config, "loop_settings", {}) or {})
    result["mhc"] = dict(getattr(config, "mhc", {}) or {})
    text_cfg = getattr(config, "text_config", None)
    result["num_hidden_layers"] = getattr(text_cfg, "num_hidden_layers", None)
    result["eval_count"] = (result["loop_settings"] or {}).get("eval_count")

    if args.loop_count:
        # The remote code requires counts == [eval_count]; both must move together.
        config.loop_settings["eval_count"] = args.loop_count
        config.loop_settings["counts"] = [args.loop_count]

    # Physical visits: layers before the loop run once, layers inside the loop
    # run eval_count times, layers after it run once (4 + 24*2 + 4 = 56 here).
    ls = dict(config.loop_settings)
    if result["num_hidden_layers"] and None not in (ls.get("start"), ls.get("end")):
        result["eval_count"] = ls["eval_count"]
        result["physical_visits"] = (
            ls["start"] + (ls["end"] - ls["start"]) * ls["eval_count"]
            + (result["num_hidden_layers"] - ls["end"])
        )
    else:
        result["physical_visits"] = None

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    max_memory = {0: args.gpu_mem, "cpu": args.cpu_mem}
    result["max_memory"] = max_memory
    result["placement"] = args.placement

    # Load into host RAM first (safetensors is memory-mapped, so this is fast and
    # nothing is left on the meta device), then place explicitly.
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        dtype=dtype,
        low_cpu_mem_usage=True,
        attn_implementation=args.attn,
        config=config,
    )
    placement = place(model, args)
    result["placement_detail"] = placement

    model.eval()
    result["load_seconds"] = round(time.perf_counter() - t0, 2)
    result["decoder_layers_on_cpu"] = placement["layers_on_cpu"]
    result["meta_params"] = sum(1 for _, p_ in model.named_parameters()
                                if p_.device.type == "meta")
    result["vram_after_load_mib"] = vram_used_mib()
    try:
        result["params_b"] = round(
            sum(p.numel() for p in model.parameters()) / 1e9, 3)
    except Exception:
        pass

    def render(user_text: str) -> str:
        messages = [{"role": "user", "content": user_text}]
        kwargs = {"add_generation_prompt": True, "tokenize": False}
        try:
            return tokenizer.apply_chat_template(
                messages, enable_thinking=not args.no_thinking, **kwargs)
        except TypeError:
            return tokenizer.apply_chat_template(messages, **kwargs)

    def run_probe(name: str, prompt: str, max_new: int, temperature: float) -> dict:
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        prompt_tokens = int(inputs["input_ids"].shape[1])
        gen_kwargs = dict(
            **inputs,
            max_new_tokens=max_new,
            do_sample=temperature > 0,
            temperature=temperature if temperature > 0 else None,
            top_p=0.95 if temperature > 0 else None,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
        gen_kwargs = {k: v for k, v in gen_kwargs.items() if v is not None}

        marks: dict[str, float] = {}

        class FirstToken:
            """Records the wall clock at the first decoded token."""

            def __init__(self):
                self.done = False

            def __call__(self, input_ids, scores):
                if not self.done:
                    self.done = True
                    marks["first"] = time.perf_counter()
                return scores

        from transformers import LogitsProcessorList

        with VramSampler() as sampler, torch.inference_mode():
            start = time.perf_counter()
            out = model.generate(
                logits_processor=LogitsProcessorList([FirstToken()]), **gen_kwargs)
            end = time.perf_counter()

        new_tokens = int(out.shape[1] - prompt_tokens)
        text = tokenizer.decode(out[0, prompt_tokens:], skip_special_tokens=True)
        first = marks.get("first", end)
        decode_seconds = max(end - first, 1e-9)
        record = {
            "probe": name,
            "prompt_tokens": prompt_tokens,
            "new_tokens": new_tokens,
            "ttft_ms": round((first - start) * 1000, 1),
            "decode_tok_s": round(max(new_tokens - 1, 1) / decode_seconds, 2),
            "e2e_tok_s": round(new_tokens / max(end - start, 1e-9), 2),
            "wall_s": round(end - start, 2),
            "vram_peak_mib": sampler.peak,
            "text": text,
        }
        if name in ("cen", "long4k"):
            record["goal_shape"] = goal_shape(text)
        if name == "verify":
            record["expected"] = ARITHMETIC_EXPECT
            record["contains_expected"] = ARITHMETIC_EXPECT in text
        (Path(args.out_dir) / f"{name}.txt").write_text(text)
        return record

    probes = []
    if "verify" in args.probe or "all" in args.probe:
        # 48, not 16: thinking is on by default and the answer lands at ~token
        # 27 (MEASURED) -- 16 tokens truncates the trace before the "42".
        probes.append(("verify", render(PLAIN_PROMPT), 48, 0.0))
    if "plain" in args.probe or "all" in args.probe:
        probes.append(("plain", render(PLAIN_PROMPT), 128, 0.0))
    if "cen" in args.probe or "all" in args.probe:
        probes.append(("cen", render(CEN_ASK), 512, 0.0))
    if "long4k" in args.probe or "all" in args.probe:
        long_prompt = render(build_long_context(args.context_terms) + "\n\n" + CEN_ASK)
        probes.append(("long4k", long_prompt, 512, 0.0))

    if args.max_new_tokens:
        probes = [(n, p, args.max_new_tokens, t) for (n, p, _, t) in probes]

    if args.warmup:
        run_probe("warmup", render(PLAIN_PROMPT), 8, 0.0)

    # The summary is printed BEFORE the probes: tearing this model down holds
    # ~15 GB of VRAM and 170 threads and can take longer than the measurement
    # itself (MEASURED: the interpreter hung for 17 minutes at exit after every
    # probe had already reported), so the load facts must not depend on it.
    print(json.dumps({"summary": {k: v for k, v in result.items()}}), flush=True)

    for name, prompt, max_new, temperature in probes:
        print(json.dumps(run_probe(name, prompt, max_new, temperature)), flush=True)

    # Skip the teardown entirely: every number is already on stdout and flushed.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    sys.exit(main())
