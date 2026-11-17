#!/usr/bin/env python3
"""Generate aion/fixtures/memory_corpus/items.jsonl — seeded, deterministic.

320 synthetic memory items for the fixture tier. Each item carries the text, the
payload pointer, and ONE paraphrase used as a recall query (the pair the key
codec is trained *and* measured on). Nothing here touches a model: the fixture
tier is CPU-only, so "embedding" means the stand-in hashing embedder in
aion.memory.search.

Run from anywhere: python3 aion/fixtures/memory_corpus/generate.py
Writes items.jsonl next to this file. Seeded with 0, so re-running is a no-op
(byte-identical) and the committed file stays authoritative.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

TOPICS = [
    ("repair", ["the {tool} repair of the {part} took {n} minutes",
                "the {part} repair with the {tool} needed {n} minutes"]),
    ("purchase", ["a person bought {n} {part} units for the {tool} project",
                  "a person purchased {n} {part} units for the {tool} project"]),
    ("fault", ["a fault in the {part} appeared after {n} sessions",
               "a bug in the {part} showed up after {n} sessions"]),
    ("delivery", ["the {part} delivery was late by {n} days",
                  "the {part} shipment arrived {n} days late"]),
    ("session", ["the {part} meeting started {n} minutes after the {tool} review",
                 "the {part} session began {n} minutes after the {tool} review"]),
    ("write", ["the {tool} log writes the {part} state every {n} seconds",
               "the {tool} log records the {part} state every {n} seconds"]),
]

PARTS = ["rotor", "bearing", "manifold", "gasket", "actuator", "spindle",
         "sensor", "valve", "bracket", "coupler", "harness", "nozzle"]
TOOLS = ["lathe", "press", "drill", "welder", "cutter", "mill"]


def main() -> None:
    rng = random.Random(0)
    items = []
    for i in range(320):
        topic, (tpl, ptpl) = TOPICS[i % len(TOPICS)]
        part = PARTS[(i * 7 + i // len(PARTS)) % len(PARTS)]
        tool = TOOLS[(i * 5 + i // len(TOOLS)) % len(TOOLS)]
        n = 3 + (i * 13) % 97
        fields = {"part": part, "tool": tool, "n": n}
        items.append({
            "id": f"mem-{i:04d}",
            "topic": topic,
            "text": tpl.format(**fields),
            "paraphrase": ptpl.format(**fields),
            "payload_pointer": f"vae://slot/{i:04d}",
        })
    path = Path(__file__).with_name("items.jsonl")
    with path.open("w") as fh:
        for item in items:
            fh.write(json.dumps(item, sort_keys=True) + "\n")
    print(f"wrote {len(items)} items to {path}")


if __name__ == "__main__":
    main()
