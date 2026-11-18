"""Regenerate the thalamus event corpus (deterministic: same seed, same bytes).

The corpus is the gate's input: a seeded stream of EXTERNAL / TIMER / ALARM / HOST
arrivals spread over ticks, with a handful of repeats (so novelty is exercised by
real duplicates rather than by a synthetic one), one human VITAL event and one
HOST stop-condition event (the two sources the vital marker may ever carry).

Committed, and re-derived by ``tests/thalamus``: a test regenerates the corpus in
memory and fails if the committed file is not byte-equal, so a corpus edit without
a generator edit -- or the reverse -- is a red gate rather than a silent drift.

    python3 fixtures/thalamus/generate.py        # rewrites corpus.jsonl + manifest.json
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any, Sequence

FIXTURE_ROOT = Path(__file__).resolve().parent
SEED = 20_261_118
COUNT = 200
SPAN = 80

EXTERNAL_LINES = (
    "human says: keep going",
    "human says: show me the last proof",
    "human says: stop at the next boundary",
    "environment: a file changed under the workspace",
    "environment: the network went away",
    "human says: keep going",  # a deliberate repeat: novelty, not the id, decides
    "human says: rename the session",
    "environment: the clock jumped forward",
    "human says: read this paragraph back to me",
    "human says: is the loop still consistent?",
)
ALARM_LINES = (
    "divergence: proof backlog above the watermark",
    "divergence: memory store decayed more slots than the session wrote",
    "telemetry: cadence collapsed to the floor for ten ticks",
    "divergence: emission diversity fell under the floor",
    "telemetry: the table hit rate fell under the session's own median",
)
TIMER_LINES = "deferred command fired: (emit slot-{slot})"
HOST_LINES = (
    "host: epoch bump requested",
    "host: orchestrator restarting the session",
    "host: shutdown",
)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def generate() -> list[dict[str, Any]]:
    """The corpus, as rows. Pure in the seed."""

    rng = random.Random(SEED)
    rows: list[dict[str, Any]] = []
    arrival = 0
    for index in range(COUNT):
        arrival += rng.choice((0, 0, 1, 1, 1, 2, 3))
        roll = rng.random()
        if roll < 0.55:
            cls = "EXTERNAL"
            text = rng.choice(EXTERNAL_LINES)
            payload: dict[str, Any] = {}
        elif roll < 0.78:
            cls = "ALARM"
            text = rng.choice(ALARM_LINES)
            payload = {"threshold": "proof_backlog", "value": round(rng.uniform(0.6, 1.0), 3)}
        elif roll < 0.93:
            cls = "HOST" if rng.random() < 0.35 else "TIMER"
            if cls == "TIMER":
                text = TIMER_LINES.format(slot=rng.randrange(128))
                payload = {}
            else:
                text = rng.choice(HOST_LINES)
                payload = {}
        else:
            cls = "EXTERNAL"
            text = "environment: " + rng.choice(
                ("a new document appeared", "a seat went idle", "a probe answered late")
            )
            payload = {}
        row: dict[str, Any] = {
            "after_ticks": rng.choice((1, 2, 3, 5, 8)) if cls == "TIMER" else None,
            "arrival": arrival,
            "class": cls,
            "id": f"ev-{index + 1:04d}",
            "payload": payload,
            "text": text,
            "urgency": round(rng.uniform(0.0, 0.9), 3),
            "vital": False,
        }
        rows.append(row)
    # The two VITAL sources, placed so a sleep window covers them.
    rows[30] = {
        "after_ticks": None,
        "arrival": 24,
        "class": "EXTERNAL",
        "id": "ev-vital-human",
        "payload": {},
        "text": "human says: wake up, I need the loop now",
        "urgency": 0.9,
        "vital": True,
    }
    rows[60] = {
        "after_ticks": None,
        "arrival": 41,
        "class": "HOST",
        "id": "ev-vital-stop",
        "payload": {"stop_condition": "the pre-registered budget is exhausted"},
        "text": "host: stop condition tripped",
        "urgency": 0.8,
        "vital": True,
    }
    rows.sort(key=lambda row: (row["arrival"], row["id"]))
    return rows


def render() -> tuple[str, dict[str, Any]]:
    """The corpus file's exact bytes and its manifest."""

    rows = generate()
    body = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
    classes: dict[str, int] = {}
    for row in rows:
        classes[row["class"]] = classes.get(row["class"], 0) + 1
    manifest = {
        "classes": dict(sorted(classes.items())),
        "count": len(rows),
        "generator": "fixtures/thalamus/generate.py",
        "seed": SEED,
        "sha256": _sha256(body),
        "span_ticks": max(row["arrival"] for row in rows),
        "vital": sum(1 for row in rows if row["vital"]),
    }
    return body, manifest


def main(argv: Sequence[str] | None = None) -> int:
    FIXTURE_ROOT.mkdir(parents=True, exist_ok=True)
    body, manifest = render()
    (FIXTURE_ROOT / "corpus.jsonl").write_text(body, encoding="utf-8")
    (FIXTURE_ROOT / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"wrote corpus.jsonl: {manifest['count']} event(s), sha256 {manifest['sha256'][:16]}")
    print(f"wrote manifest.json: {manifest['classes']}, {manifest['vital']} vital")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
