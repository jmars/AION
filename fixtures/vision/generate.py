"""Regenerate the daytime image corpus (deterministic: same seed, same bytes).

The DMN's vision path is MEASURED GREEN (``real/llamacpp/seat-configs.md`` §2: the
mmproj answers a base64 ``data:`` URL correctly), and waking life never fed it. This
corpus is what the waking sensory edge carries: a handful of tiny PNGs, written by
hand so the gate needs no image library, no download and no network.

Why hand-written PNG and not a committed screenshot: the corpus is an INPUT to a
deterministic loop, so its bytes must be a function of this file. ``zlib.compress``
at a fixed level over fixed rows is byte-stable across runs and platforms, and
``tests/world`` regenerates the corpus in memory and fails if a committed file is not
byte-equal -- a corpus edit without a generator edit is a red gate, not a drift.

Every image is 16x16 and visually DISTINCT (a gradient, a checker, stripes, a cross,
noise, a border) so that "the image that reached the DMN" is identifiable from the
reference alone, and so a real seat has something whose content is not degenerate.

    python3 fixtures/vision/generate.py   # rewrites *.png + manifest.json
"""

from __future__ import annotations

import hashlib
import json
import struct
import zlib
from pathlib import Path
from typing import Any, Callable, Sequence

FIXTURE_ROOT = Path(__file__).resolve().parent
SIZE = 16

#: (name, colour function) -- one row per image. The functions are pure in (x, y).
PATTERNS: tuple[tuple[str, Callable[[int, int], tuple[int, int, int]]], ...] = (
    ("gradient", lambda x, y: (x * 16, y * 16, 128)),
    ("checker", lambda x, y: (255, 255, 255) if (x // 4 + y // 4) % 2 else (0, 0, 0)),
    ("stripes", lambda x, y: (200, 40, 40) if x % 4 < 2 else (40, 40, 200)),
    ("cross", lambda x, y: (240, 240, 60) if x in (7, 8) or y in (7, 8) else (20, 20, 20)),
    ("noise", lambda x, y: (((x * 37 + y * 91) * 53) % 256, (x * 11 + y * 29) % 256, (x ^ y) * 15 % 256)),
    ("border", lambda x, y: (90, 160, 90) if x in (0, SIZE - 1) or y in (0, SIZE - 1) else (250, 250, 240)),
)


def _chunk(tag: bytes, data: bytes) -> bytes:
    return (
        struct.pack(">I", len(data))
        + tag
        + data
        + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    )


def png(width: int, height: int, rows: Sequence[Sequence[tuple[int, int, int]]]) -> bytes:
    """An 8-bit RGB PNG, written by hand (no Pillow, no download)."""

    raw = bytearray()
    for row in rows:
        raw.append(0)  # filter type 0: none
        for red, green, blue in row:
            raw.extend((red & 0xFF, green & 0xFF, blue & 0xFF))
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", header)
        + _chunk(b"IDAT", zlib.compress(bytes(raw), 9))
        + _chunk(b"IEND", b"")
    )


def render(colour: Callable[[int, int], tuple[int, int, int]]) -> bytes:
    rows = [[colour(x, y) for x in range(SIZE)] for y in range(SIZE)]
    return png(SIZE, SIZE, rows)


def generate() -> dict[str, bytes]:
    """The corpus, as ``{filename: bytes}``. Pure: same bytes on every run."""

    return {f"{name}.png": render(colour) for name, colour in PATTERNS}


def manifest(files: dict[str, bytes]) -> dict[str, Any]:
    images = []
    for name, data in sorted(files.items()):
        digest = hashlib.sha256(data).hexdigest()
        images.append(
            {
                "id": f"img-{digest[:16]}",
                "path": name,
                "media_type": "image/png",
                "width": SIZE,
                "height": SIZE,
                "sha256": digest,
                "bytes": len(data),
            }
        )
    return {
        "generator": "fixtures/vision/generate.py",
        "count": len(images),
        "size": [SIZE, SIZE],
        "images": images,
    }


def main() -> None:
    files = generate()
    FIXTURE_ROOT.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (FIXTURE_ROOT / name).write_bytes(data)
    body = json.dumps(manifest(files), indent=2, sort_keys=True) + "\n"
    (FIXTURE_ROOT / "manifest.json").write_text(body, encoding="utf-8")
    print(f"wrote {len(files)} image(s) + manifest.json to {FIXTURE_ROOT}")


if __name__ == "__main__":
    main()
