#!/usr/bin/env python3
"""aion/real/llamacpp/openai_probe.py — the ONE measurement, over the OpenAI wire.

Every seat probe (probe_renderer.sh, probe_dmn.sh, probe_ces_gguf.sh) ends here, so
"TTFT 412 ms, 24.3 tok/s" means the same thing for every seat. What it measures and
how, stated so nobody has to read the code to trust a number:

  TTFT      = time from request write to the FIRST streamed content chunk. It
              includes prompt processing (that is what a caller waits for), so a
              16k-context prompt and a 20-token prompt are not the same number.
  decode    = (n_content_chunks - 1) / (t_last_chunk - t_first_chunk). Steady-state
              tokens/s AFTER the first token — the number that answers "is this
              seat fast enough", not the number that rewards short prompts.
  total     = completion_tokens / whole-request wall time, the honest e2e rate.
  VRAM      = /sys/class/drm/card1/device/mem_info_vram_used, read before the
              request and after it, in MiB. Card-level (this box has one GPU and
              another worker shares it — hence the lock, not the delta).

stdlib only (urllib): the machinery that measures must not be an install.
An assistant answer is printed as TEXT, not parsed: these are qualitative sanity
checks (does it answer in the right language, does it see the shape in the image),
and a probe that graded its own answer would be measuring itself.
"""

import argparse
import base64
import json
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib

VRAM_USED = "/sys/class/drm/card1/device/mem_info_vram_used"


def vram_mb():
    try:
        with open(VRAM_USED) as f:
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
                    piece = (choice.get("delta") or {}).get("content")
                    if not piece:
                        continue
                    now = time.monotonic()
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
    tokens = (usage or {}).get("completion_tokens") or chunks
    return {
        "ttft_ms": round(ttft * 1000, 1) if ttft is not None else None,
        "decode_tok_s": round(decode, 2),
        "total_tok_s": round(tokens / wall, 2) if wall > 0 else 0.0,
        "completion_tokens": tokens,
        "prompt_tokens": (usage or {}).get("prompt_tokens"),
        "wall_s": round(wall, 3),
        "text": "".join(parts).strip(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8081")
    ap.add_argument("--model", default="local")
    ap.add_argument("--prompt", default="In one sentence, what is the difference "
                                       "between a proof and a measurement?")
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
