#!/usr/bin/env python3
"""Convert the MLX-layout SenseNova-Loop-9B re-export into the layout the HF
`modeling_sensenova_loop.py` remote code expects, and PROVE the conversion.

Why this exists: the official checkpoint (sensenova/SenseNova-Loop-9B) is a
gated repo (HTTP 401, GatedRepo) and this box has no HF token.  The only
accessible copy of the SAME weights is a community re-export that was produced
through MLX, so its tensor names and conv layouts are MLX's:

    language_model.model.layers.N.*   ->  model.language_model.layers.N.*
    language_model.lm_head.weight     ->  lm_head.weight
    vision_tower.*                    ->  model.visual.*
    linear_attn.conv1d.weight  (C, K, 1)      ->  (C, 1, K)      [depthwise]
    patch_embed.proj.weight    (O, D, H, W, I) ->  (O, I, D, H, W)

THE RMSNorm OFFSET, which cost the first bring-up attempt (MEASURED): qwen3_5's
`Qwen3_5RMSNorm.__init__` initialises `weight = zeros(dim)` and `forward`
applies `x * (1.0 + weight)`, so in the real checkpoint those norm weights sit
near ZERO.  The MLX export rewrote them into MLX's plain `x * weight`
convention, i.e. it added 1.0 to 81 tensors: every layer's input_layernorm and
post_attention_layernorm, the 8 q_norm and 8 k_norm of the full-attention
layers, and the final norm (32 + 32 + 8 + 8 + 1 = 81).  Measured against the
official keys re-hosted in letechlead/SenseNova-Loop-9B-FP8 (which carry the
release's own values for the unquantised tensors): 407 tensors bit-identical,
81 differing by exactly +1.0 with those five suffixes, 24 differing by <= 0.002
(linear_attn.dt_bias, bf16 rounding).  Loading +1 norms makes every pre-norm
scale ~2x too strong and the model emits mojibake while its hidden-state
magnitudes grow monotonically — a wrong answer, not a crash.  NOTE the
exception: `linear_attn.norm` is a `Qwen3_5RMSNormGated` (weight init ones,
plain `x * weight`), so it must NOT be shifted, and the measurement confirms it
is not in the shifted set.

Loading it unconverted does NOT fail loudly: every tensor is reported MISSING,
the model is randomly initialised, and generation emits garbage ("!!!!...") at
full speed.  That is why this script asserts instead of hoping: it instantiates
the model on the meta device to read the EXPECTED state_dict, then requires the
converted checkpoint to be a bijection onto it with an exact shape match for
every single tensor.  A wrong permute is a shape mismatch here, not a silent
bad answer later.

  --check   dry run: build the mapping and assert it, write nothing.
  --out DIR write the converted checkpoint (shards + index + the small files).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

# Files copied verbatim into the converted directory (everything the loader needs
# and nothing it does not: no README, no assets).
COPY_SUFFIXES = (".json", ".py", ".jinja", ".model", ".txt")
COPY_NAMES = {
    "config.json", "generation_config.json", "model.safetensors.index.json",
    "modeling_sensenova_loop.py", "tokenizer.json", "tokenizer_config.json",
    "chat_template.jinja", "processor_config.json", "preprocessor_config.json",
    "video_preprocessor_config.json",
}


def rename(key: str) -> str:
    """MLX tensor name -> HF tensor name.  Pure prefix surgery, no guessing."""
    if key.startswith("language_model.model."):
        return "model.language_model." + key[len("language_model.model."):]
    if key.startswith("language_model.lm_head."):
        return "lm_head." + key[len("language_model.lm_head."):]
    if key.startswith("vision_tower."):
        return "model.visual." + key[len("vision_tower."):]
    if key.startswith("model.") or key.startswith("lm_head."):
        return key  # already HF-layout
    raise KeyError(f"unmapped key: {key}")


def permute(key: str, tensor):
    """Fix the two channels-last conv layouts.  Identity everywhere else.

    `key` is the SOURCE name (the MLX side), which is what decides the layout.
    """
    if key.endswith("linear_attn.conv1d.weight") and tensor.dim() == 3:
        # MLX (channels, kernel, 1) -> torch depthwise (channels, 1, kernel)
        return tensor.permute(0, 2, 1)
    if key.endswith("patch_embed.proj.weight") and tensor.dim() == 5:
        # MLX (out, D, H, W, in) -> torch Conv3d (out, in, D, H, W)
        return tensor.permute(0, 4, 1, 2, 3)
    return tensor


# The five suffixes the MLX export rewrote from `x * (1 + w)` into `x * w`.
# `linear_attn.norm` is deliberately absent: it is the gated variant, whose
# weight is already in the plain convention.
NORM_SUFFIXES = (
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
    "self_attn.q_norm.weight",
    "self_attn.k_norm.weight",
    "language_model.norm.weight",
)


def shift_norm(dst_key: str, tensor):
    """Undo the +1.0 the MLX export added to qwen3_5's (1 + w) norm weights.

    `dst_key` is the HF name, so the final norm (`model.language_model.norm`)
    matches while `linear_attn.norm` and the vision tower's norms do not.
    Done in fp32: bf16 may have rounded `w + 1`, and only `w` is small enough
    for that rounding to matter.
    """
    if any(dst_key.endswith(s) for s in NORM_SUFFIXES):
        return (tensor.float() - 1.0).to(tensor.dtype)
    return tensor


def expected_shapes(model_path: Path) -> dict:
    """The state_dict the remote code will ask for, read off a meta-device build."""
    import torch
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(
            config, trust_remote_code=True, dtype=torch.bfloat16)
    return {k: tuple(v.shape) for k, v in model.state_dict().items()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default="/workspace/aion/models/cen/SenseNova-Loop-9B-bf16")
    ap.add_argument("--out", default="/workspace/aion/models/cen/SenseNova-Loop-9B-hf")
    ap.add_argument("--check", action="store_true", help="assert the mapping, write nothing")
    ap.add_argument("--shard-bytes", type=int, default=4 * 1024**3)
    args = ap.parse_args(argv)

    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    src, out = Path(args.src), Path(args.out)
    index = json.loads((src / "model.safetensors.index.json").read_text())
    weight_map = index["weight_map"]
    shards = sorted(set(weight_map.values()))

    # 1. What the checkpoint holds, and under which converted name.
    plan = []  # (src_shard, src_key, dst_key)
    seen = {}
    for shard in shards:
        with safe_open(src / shard, framework="pt", device="cpu") as f:
            for key in f.keys():
                dst = rename(key)
                if dst in seen:
                    raise SystemExit(f"duplicate destination key {dst} "
                                     f"({seen[dst]} and {key})")
                seen[dst] = key
                plan.append((shard, key, dst))

    # 2. What the model will ask for.
    want = expected_shapes(src)
    missing = sorted(set(want) - set(seen))
    extra = sorted(k for k in seen if k not in want and not k.startswith("mtp."))
    if missing or extra:
        print(f"check: {len(missing)} expected tensors have no source, "
              f"{len(extra)} source tensors have no consumer", file=sys.stderr)
        for k in missing[:20]:
            print("  MISSING " + k, file=sys.stderr)
        for k in extra[:20]:
            print("  EXTRA   " + k, file=sys.stderr)
        return 1

    # 3. Shape check THROUGH the permutes: this is what catches a wrong layout.
    bad = []
    for shard, key, dst in plan:
        with safe_open(src / shard, framework="pt", device="cpu") as f:
            shape = tuple(f.get_slice(key).get_shape())
            # cheap: build a meta tensor of the source shape and run the permute
            got = tuple(permute(key, torch.empty(shape, device="meta")).shape)
        if got != want[dst]:
            bad.append((dst, shape, got, want[dst]))
    if bad:
        print(f"check: {len(bad)} shape mismatches", file=sys.stderr)
        for dst, s, g, w in bad[:20]:
            print(f"  {dst}: src {s} -> {g} != expected {w}", file=sys.stderr)
        return 1

    permuted = sum(1 for _, k, _ in plan
                   if k.endswith(("conv1d.weight", "patch_embed.proj.weight")))
    shifted = sum(1 for _, _, d in plan if any(d.endswith(s) for s in NORM_SUFFIXES))
    print(f"check: OK — {len(plan)} tensors, bijection onto the model's "
          f"{len(want)} state_dict entries, every shape matches after "
          f"{permuted} conv permutes; {shifted} (1+w) norm weights shift back by -1")
    if args.check:
        return 0

    # 4. Write it: stream shard by shard, accumulate to --shard-bytes.
    out.mkdir(parents=True, exist_ok=True)
    by_shard: dict[str, list] = {}
    for shard, key, dst in plan:
        by_shard.setdefault(shard, []).append((key, dst))

    new_weight_map: dict[str, str] = {}
    buffer, buffer_bytes, shard_no = {}, 0, 1
    written = []

    def flush():
        nonlocal buffer, buffer_bytes, shard_no
        if not buffer:
            return
        name = f"model-{shard_no:05d}.safetensors"
        save_file(buffer, out / name, metadata={"format": "pt"})
        for k, nbytes in sizes.items():
            new_weight_map[k] = name
        written.append((name, buffer_bytes, len(buffer)))
        shard_no += 1
        buffer, buffer_bytes = {}, 0
        sizes.clear()

    sizes: dict[str, int] = {}
    for shard in shards:
        with safe_open(src / shard, framework="pt", device="cpu") as f:
            for key, dst in by_shard[shard]:
                tensor = permute(key, f.get_tensor(key))
                tensor = shift_norm(dst, tensor).contiguous()
                buffer[dst] = tensor
                nbytes = tensor.numel() * tensor.element_size()
                sizes[dst] = nbytes
                buffer_bytes += nbytes
                if buffer_bytes >= args.shard_bytes:
                    flush()
    flush()

    total = sum(b for _, b, _ in written)
    (out / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": total}, "weight_map": new_weight_map},
        indent=2, sort_keys=True))
    for name in COPY_NAMES:
        if name == "model.safetensors.index.json":
            continue
        if (src / name).exists():
            shutil.copy2(src / name, out / name)
    for name, nbytes, n in written:
        print(f"  {name}  {nbytes/1e9:.3f} GB  {n} tensors")
    print(f"wrote {len(written)} shards, {total/1e9:.3f} GB, "
          f"{len(new_weight_map)} tensors -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
