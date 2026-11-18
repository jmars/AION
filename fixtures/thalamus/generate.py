"""Regenerate the thalamus corpora (deterministic: same seed, same bytes).

TWO files come out of this generator, and both are gate inputs:

* ``corpus.jsonl`` -- the unlabeled stream the rigid claims are measured on: seeded
  EXTERNAL / TIMER / ALARM / HOST arrivals spread over ticks, with a handful of
  repeats (so novelty is exercised by real duplicates rather than by a synthetic
  one), one human VITAL event and one HOST stop-condition event (the two sources the
  vital marker may ever carry).
* ``labeled.jsonl`` -- the TRAINING corpus: should-have-interrupted / should-not
  cases derived from the same scenario shapes (storms, alarms, routine chatter,
  repeats) plus the vital rows. A label is the scenario's own verdict, not a
  threshold on a formula: a storm event deserves the interrupt because the scenario
  says so.

Two properties of the labeled corpus are deliberate, because a corpus that quietly
taught something else would make the gate's numbers a lie:

* ``age_in_queue`` is drawn 0..6 with NO label signal. The intake path always scores
  at age 0, so a corpus that taught the head to depend on the age would be teaching
  it something the live path cannot supply.
* A ``repeat`` row reuses an EARLIER row's text and class with the opposite label
  ("a repeat of an alarm already queued does not deserve a second interrupt"). The
  head cannot see the queue, so those texts carry both labels and are irreducible
  noise: they are the rows the Venn-Abers interval is supposed to widen on.

Committed, and re-derived by ``tests/thalamus``: a test regenerates both files in
memory and fails if a committed file is not byte-equal, so a corpus edit without a
generator edit -- or the reverse -- is a red gate rather than a silent drift.

    python3 fixtures/thalamus/generate.py   # rewrites corpus.jsonl, labeled.jsonl, manifest.json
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


# --------------------------------------------------------------------------- #
# The labeled corpus (what a salience head is trained on)
# --------------------------------------------------------------------------- #

LABELED_SEED = 20_261_120
LABELED_COUNT = 520
LABELED_SPAN = 120

#: The scenario shapes, and the verdict each one carries. A storm is many urgent
#: things at once; an alarm is the system's own health; routine chatter is the
#: event that should NOT buy an interrupt.
STORM_LINES = (
    "human says: stop, the loop is wrong",
    "human says: I need the current proof now",
    "environment: the workspace was rewritten under the loop",
    "environment: the clock jumped and the session is stale",
    "human says: answer this before the next tick",
    "environment: the network went away mid-session",
    "human says: that last answer is unacceptable",
    "environment: the disk is full and the store cannot write",
)
ROUTINE_LINES = (
    "human says: keep going",
    "human says: carry on",
    "human says: thanks",
    "environment: a new document appeared",
    "environment: a seat went idle",
    "host: heartbeat",
    "host: nothing to report",
    "environment: the probe answered late",
)
ALARM_LINES = (
    "divergence: proof backlog above the watermark",
    "divergence: memory store decayed more slots than the session wrote",
    "telemetry: cadence collapsed to the floor for ten ticks",
    "divergence: emission diversity fell under the floor",
    "telemetry: the table hit rate fell under the session's own median",
)

#: The vital rows: the two sources the marker may ever carry. Withheld from the
#: head's training by the trainer (their salience is the interface's 1.0).
VITAL_ROWS = (
    ("ev-lb-vital-human", "EXTERNAL", "human says: wake up, I need the loop now", {}, 0.9),
    ("ev-lb-vital-stop", "HOST", "host: stop condition tripped",
     {"stop_condition": "the pre-registered budget is exhausted"}, 0.8),
    ("ev-lb-vital-halt", "EXTERNAL", "human says: stop everything, that is wrong", {}, 0.95),
    ("ev-lb-vital-budget", "HOST", "host: the pre-registered budget is exhausted",
     {"stop_condition": "budget"}, 0.85),
)


def labeled_rows() -> list[dict[str, Any]]:
    """The labeled corpus, as rows. Pure in the seed."""

    rng = random.Random(LABELED_SEED)
    # Storms arrive in bursts (a burst is what makes them a storm); alarms and
    # routine chatter are spread over the same span, so no class owns an interval.
    centres = (9, 27, 51, 74, 98)
    rows: list[dict[str, Any]] = []
    emitted: list[tuple[str, str]] = []
    for index in range(LABELED_COUNT):
        roll = rng.random()
        if roll < 0.34:
            family, label = "storm", 1
            text = rng.choice(STORM_LINES)
            cls = "TIMER" if rng.random() < 0.25 else "EXTERNAL"
            urgency = round(rng.uniform(0.55, 0.95), 3)
            arousal = round(rng.uniform(0.35, 0.95), 3)
            arrival = rng.choice(centres) + rng.randrange(0, 4)
        elif roll < 0.64:
            family, label = "alarm", 1
            text = rng.choice(ALARM_LINES)
            cls = "ALARM"
            urgency = round(rng.uniform(0.55, 0.95), 3)
            arousal = round(rng.uniform(0.3, 0.85), 3)
            arrival = rng.randrange(LABELED_SPAN)
        elif roll < 0.84:
            family, label = "routine", 0
            text = rng.choice(ROUTINE_LINES)
            cls = "HOST" if rng.random() < 0.4 else "EXTERNAL"
            urgency = round(rng.uniform(0.0, 0.35), 3)
            arousal = round(rng.uniform(0.0, 0.4), 3)
            arrival = rng.randrange(LABELED_SPAN)
        elif emitted:
            # A repeat: an EARLIER row's text, opposite verdict. The head cannot
            # see the queue, so these rows are irreducible label noise.
            family, label = "repeat", 0
            source_text, source_cls = emitted[rng.randrange(len(emitted))]
            text, cls = source_text, source_cls
            urgency = round(rng.uniform(0.0, 0.5), 3)
            arousal = round(rng.uniform(0.0, 0.5), 3)
            arrival = rng.randrange(LABELED_SPAN)
        else:
            family, label = "routine", 0
            text, cls = rng.choice(ROUTINE_LINES), "EXTERNAL"
            urgency = round(rng.uniform(0.0, 0.35), 3)
            arousal = round(rng.uniform(0.0, 0.4), 3)
            arrival = rng.randrange(LABELED_SPAN)
        payload: dict[str, Any] = (
            {"threshold": "proof_backlog", "value": round(rng.uniform(0.6, 1.0), 3)}
            if cls == "ALARM"
            else {}
        )
        emitted.append((text, cls))
        rows.append(
            {
                "after_ticks": rng.choice((1, 2, 3)) if cls == "TIMER" else None,
                "age": rng.randrange(0, 7),  # no label signal: the intake path scores at 0
                "arrival": int(arrival),
                "arousal": arousal,
                "class": cls,
                "family": family,
                "id": f"lb-{index + 1:04d}",
                "label": label,
                "payload": payload,
                "text": text,
                "urgency": urgency,
                "vital": False,
            }
        )
    for slot, (row_id, cls, text, payload, urgency) in enumerate(VITAL_ROWS):
        rows.append(
            {
                "after_ticks": None,
                "age": 0,
                "arrival": 11 + 24 * slot,
                "arousal": 0.5,
                "class": cls,
                "family": "vital",
                "id": row_id,
                "label": 1,
                "payload": dict(payload),
                "text": text,
                "urgency": urgency,
                "vital": True,
            }
        )
    rows.sort(key=lambda row: (row["arrival"], row["id"]))
    return rows


def render_labeled() -> tuple[str, dict[str, Any]]:
    """The labeled corpus's exact bytes and its manifest block."""

    rows = labeled_rows()
    body = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
    families: dict[str, int] = {}
    classes: dict[str, int] = {}
    labels = {0: 0, 1: 0}
    by_text: dict[str, set[int]] = {}
    for row in rows:
        families[row["family"]] = families.get(row["family"], 0) + 1
        classes[row["class"]] = classes.get(row["class"], 0) + 1
        labels[row["label"]] = labels.get(row["label"], 0) + 1
        by_text.setdefault(row["text"], set()).add(row["label"])
    block = {
        "classes": dict(sorted(classes.items())),
        "count": len(rows),
        "families": dict(sorted(families.items())),
        "labels": {str(key): value for key, value in sorted(labels.items())},
        "seed": LABELED_SEED,
        "sha256": _sha256(body),
        "span_ticks": max(row["arrival"] for row in rows),
        "vital": sum(1 for row in rows if row["vital"]),
        "ambiguous_texts": sum(1 for values in by_text.values() if len(values) > 1),
    }
    return body, block


def render() -> tuple[str, dict[str, Any]]:
    """The corpus file's exact bytes and its manifest (which covers both files)."""

    rows = generate()
    body = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
    classes: dict[str, int] = {}
    for row in rows:
        classes[row["class"]] = classes.get(row["class"], 0) + 1
    labeled_body, labeled_block = render_labeled()
    manifest = {
        "classes": dict(sorted(classes.items())),
        "count": len(rows),
        "generator": "fixtures/thalamus/generate.py",
        "labeled": labeled_block,
        "seed": SEED,
        "sha256": _sha256(body),
        "span_ticks": max(row["arrival"] for row in rows),
        "vital": sum(1 for row in rows if row["vital"]),
    }
    return body, manifest


def main(argv: Sequence[str] | None = None) -> int:
    FIXTURE_ROOT.mkdir(parents=True, exist_ok=True)
    body, manifest = render()
    labeled_body, labeled_block = render_labeled()
    (FIXTURE_ROOT / "corpus.jsonl").write_text(body, encoding="utf-8")
    (FIXTURE_ROOT / "labeled.jsonl").write_text(labeled_body, encoding="utf-8")
    (FIXTURE_ROOT / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"wrote corpus.jsonl: {manifest['count']} event(s), sha256 {manifest['sha256'][:16]}")
    print(
        f"wrote labeled.jsonl: {labeled_block['count']} row(s), "
        f"sha256 {labeled_block['sha256'][:16]}, labels {labeled_block['labels']}"
    )
    print(f"wrote manifest.json: {manifest['classes']}, {manifest['vital']} vital")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
