#!/usr/bin/env python3
"""aion/real/llamacpp/openai_probe.py — the ONE measurement, over the OpenAI wire.

Every seat probe (probe_renderer.sh, probe_dmn.sh, probe_cen.sh) ends here, so
"TTFT 412 ms, 24.3 tok/s" means the same thing for every seat. What it measures and
how, stated so nobody has to read the code to trust a number:

  TTFT      = time from request write to the FIRST streamed content chunk. It
              includes prompt processing (that is what a caller waits for), so a
              16k-context prompt and a 20-token prompt are not the same number.
  decode    = (n_content_chunks - 1) / (t_last_chunk - t_first_chunk). Steady-state
              tokens/s AFTER the first token — the number that answers "is this
              seat fast enough", not the number that rewards short prompts.
  total     = completion_tokens / whole-request wall time, the honest e2e rate.
  VRAM      = the amdgpu card's mem_info_vram_used (found by DRIVER= in the DRM
              uevent, never by card index — the rebuild moved it, ledger #1073),
              read before the request and after it, in MiB. Card-level (another
              worker may share the card — hence the lock, not the delta).

REASONING, kept separate from the answer because a thinking seat has two streams.
A reasoning model's chat template puts its deliberation in a think block, and
llama.cpp decides WHERE that text surfaces: with `--reasoning-format auto` (the
default) a template that declares the markers yields `delta.reasoning_content`,
while `none` leaves the raw tags inline in `delta.content`. This probe records
BOTH channels and reports which one carried the thinking (`thinking_field`), so
"the seat thinks" is a measurement about the wire, not an assumption. The answer
is what a caller acts on; the reasoning is what the CEN's record must show.

stdlib only (urllib): the machinery that measures must not be an install.
An assistant answer is printed as TEXT, not parsed: these are qualitative sanity
checks (does it answer in the right language, does it see the shape in the image),
and a probe that graded its own answer would be measuring itself.
"""

import argparse
import base64
import glob
import json
import re
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib

#: Where the AMD card's VRAM counter lives. Resolved by DRIVER, never by index: the
#: container rebuild re-enumerated the cards (MEASURED, ledger #1073) -- card1 is the
#: i915 A770 now and exposes no mem_info_vram_used, so a hardcoded index answers -1
#: and every VRAM line a probe prints would be a lie.
DRM_ROOT = "/sys/class/drm"

#: The markers a thinking template wraps its deliberation in, so a server that
#: leaves them inline (--reasoning-format none) is still recognised as thinking.
_THINK_MARK = re.compile(r"</?think(?:ing)?>", re.I)


def vram_path():
    """The amdgpu card's mem_info_vram_used, or None when no amdgpu card is bound."""

    for card in sorted(glob.glob(DRM_ROOT + "/card*/device/uevent")):
        try:
            with open(card) as f:
                lines = f.read().splitlines()
        except OSError:
            continue
        if "DRIVER=amdgpu" in lines:
            return card.rsplit("/", 1)[0] + "/mem_info_vram_used"
    return None


def vram_mb():
    path = vram_path()
    if path is None:
        return -1
    try:
        with open(path) as f:
            return int(f.read().strip()) // 1048576
    except OSError:
        return -1


def make_test_png(path, size=256):
    """A red disc on a white field, with a blue bar along the bottom.

    Two features, both named in the question, both trivially checkable by eye in
    the answer: a vision tower that is half-wired typically returns a plausible
    but WRONG description (or empty content), which is what RED looks like.
    Written by hand (zlib + struct) so the probe needs no imaging library.
    """
    w = h = size
    rows = []
    cx = cy = size // 2
    r = size // 4
    for y in range(h):
        row = bytearray([0])  # filter byte: none
        for x in range(w):
            if y > size - size // 8:
                row += bytes((30, 60, 200))          # blue bar
            elif (x - cx) ** 2 + (y - cy) ** 2 <= r * r:
                row += bytes((220, 30, 30))          # red disc
            else:
                row += bytes((255, 255, 255))        # white field
        rows.append(bytes(row))
    raw = b"".join(rows)

    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 9))
           + chunk(b"IEND", b""))
    with open(path, "wb") as f:
        f.write(png)
    return path


def chat(base, model, messages, max_tokens, temperature):
    """One streamed completion. Returns the metric dict; never raises on an HTTP
    error status — an error IS the measurement for the refusing seats."""
    body = json.dumps({
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        # Ask for the usage block on the final chunk: prompt_tokens is how a
        # "4k-context" claim is checked against what the server actually read,
        # and a stream that ends without it cannot report one.
        "stream_options": {"include_usage": True},
    }).encode()
    req = urllib.request.Request(
        base.rstrip("/") + "/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    ttft = None
    t_first = t_last = None
    chunks = 0
    parts = []
    r_ttft = None
    r_first = r_last = None
    r_chunks = 0
    r_parts = []
    usage = None
    try:
        with urllib.request.urlopen(req, timeout=900) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    ev = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                if ev.get("usage"):
                    usage = ev["usage"]
                for choice in ev.get("choices") or []:
                    delta = choice.get("delta") or {}
                    now = time.monotonic()
                    # The thinking stream. Counted separately: it is decode work
                    # the caller waits for but not the answer it acts on.
                    thought = delta.get("reasoning_content")
                    if thought:
                        if r_ttft is None:
                            r_ttft = now - t0
                            r_first = now
                        r_last = now
                        r_chunks += 1
                        r_parts.append(thought)
                    piece = delta.get("content")
                    if not piece:
                        continue
                    if ttft is None:
                        ttft = now - t0
                        t_first = now
                    t_last = now
                    chunks += 1
                    parts.append(piece)
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:2000]
        return {"http_error": e.code, "detail": detail,
                "wall_s": round(time.monotonic() - t0, 3), "text": ""}
    except Exception as e:  # noqa: BLE001 — a refused seat must still report
        return {"error": f"{type(e).__name__}: {e}",
                "wall_s": round(time.monotonic() - t0, 3), "text": ""}

    wall = time.monotonic() - t0
    decode = ((chunks - 1) / (t_last - t_first)) if (chunks > 1 and t_last > t_first) else 0.0
    r_decode = ((r_chunks - 1) / (r_last - r_first)) if (r_chunks > 1 and r_last > r_first) else 0.0
    tokens = (usage or {}).get("completion_tokens") or chunks
    text = "".join(parts).strip()
    reasoning = "".join(r_parts).strip()
    if r_chunks:
        thinking_field = "reasoning_content"
    elif _THINK_MARK.search(text):
        thinking_field = "content-inline"
    else:
        thinking_field = "none"
    # A thinking seat's first useful latency is the first token of EITHER stream:
    # waiting 4.5 s for the first thought token is the wait, whether or not the
    # answer has started.
    firsts = [t for t in (ttft, r_ttft) if t is not None]
    return {
        "first_token_ms": round(min(firsts) * 1000, 1) if firsts else None,
        "ttft_ms": round(ttft * 1000, 1) if ttft is not None else None,
        "decode_tok_s": round(decode, 2),
        "total_tok_s": round(tokens / wall, 2) if wall > 0 else 0.0,
        "completion_tokens": tokens,
        "prompt_tokens": (usage or {}).get("prompt_tokens"),
        "wall_s": round(wall, 3),
        "text": text,
        "reasoning": reasoning,
        "thinking_field": thinking_field,
        "reasoning_ttft_ms": round(r_ttft * 1000, 1) if r_ttft is not None else None,
        "reasoning_tok_s": round(r_decode, 2),
        "reasoning_chunks": r_chunks,
        "reasoning_chars": len(reasoning),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8081")
    ap.add_argument("--model", default="local")
    ap.add_argument("--prompt", default="In one sentence, what is the difference "
                                       "between a proof and a measurement?")
    ap.add_argument("--prompt-file", default=None,
                    help="read the user content from this file instead of --prompt "
                         "(a 4k-token filler prompt does not belong on a command line)")
    ap.add_argument("--system", default=None)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.5)
    ap.add_argument("--image", default=None,
                    help="path to a PNG; sent as a base64 data URL beside the text "
                         "(vision seats only)")
    ap.add_argument("--label", default="probe")
    ap.add_argument("--png-out", default=None,
                    help="write the generated test PNG here instead of asking for one")
    args = ap.parse_args()

    if args.png_out:
        make_test_png(args.png_out)
        print(json.dumps({"png": args.png_out}))
        return 0

    content = args.prompt
    if args.prompt_file:
        with open(args.prompt_file, encoding="utf-8") as f:
            content = f.read()
    if args.image:
        with open(args.image, "rb") as f:
            b64 = base64.b64encode(f.read()).decode()
        content = [
            {"type": "text", "text": args.prompt},
            {"type": "image_url",
             "image_url": {"url": f"data:image/png;base64,{b64}"}},
        ]
    messages = []
    if args.system:
        messages.append({"role": "system", "content": args.system})
    messages.append({"role": "user", "content": content})

    before = vram_mb()
    result = chat(args.base, args.model, messages, args.max_tokens, args.temperature)
    after = vram_mb()
    result.update({"label": args.label, "vram_before_mb": before, "vram_after_mb": after,
                   "max_tokens": args.max_tokens, "temperature": args.temperature,
                   "multimodal": bool(args.image)})
    print(json.dumps(result, indent=2))
    # Exit 0 only when a real completion came back: an HTTP error or a stream that
    # produced no content is a RED seat, and a caller must be able to `||` on it.
    return 0 if result.get("text") else 1


if __name__ == "__main__":
    sys.exit(main())
