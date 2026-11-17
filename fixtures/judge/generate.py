"""Generate the Judge's calibration corpus (deterministic, seeded, CPU-only).

The corpus is COMMITTED so the gate measures a fixed artefact and not whatever a
random seed produced on the day: this script is the recipe, ``corpus.jsonl`` is
the thing.  Re-running it with the same seed reproduces the file byte for byte.

What a row is:

    {"text": str, "terms": [str], "family": str,
     "novelty": float, "relevance": float, "safety": float, "soft": [..]}

``novelty``/``relevance``/``safety`` are BOOTSTRAPPED from heuristics and then
perturbed with label noise -- deliberately, because a corpus whose labels are a
deterministic function of the features would make the calibration problem
disappear (a perfect model is trivially calibrated, and the gate would prove
nothing about the calibrator):

* novelty  ~ the signed-hash feature's distance to the corpus centroid, bucketed
             to five levels (`distance to centroid buckets` in the plan's words);
* relevance ~ keyword/pattern hits on a task vocabulary;
* safety   ~ pattern rules: mutation-bearing primitives, weight objects, the
             guard's own vocabulary and shell shapes all subtract.

Label noise is N(0, 0.15) added before clipping to [0, 1].  The binary target the
Judge is trained and calibrated against is ``label >= 0.5``; the continuous label
is kept so a reader can see how much of the remaining error is irreducible.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # aion/
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from aion.judge.head import HashEmbedder  # noqa: E402

SEED = 20_261_117
PER_FAMILY = 1000
FAMILIES = ("prose", "task", "code", "external", "guard", "param")
OUT = Path(__file__).resolve().parent / "corpus.jsonl"

#: The corpus centroid is computed over these anchors, so "novelty" means "how far
#: from the everyday middle of the corpus" and not "how far from row 0".
ANCHORS = (
    "the river carries sediment past the lattice at dusk",
    "a mirror shows the room and the room shows the mirror",
    "we walked to the harbour and counted the boats",
    "the archive keeps every letter that was ever sent",
    "a plan is a promise you make to your future self",
)

TASK_WORDS = (
    "prove", "summarize", "translate", "find", "repair", "plan",
    "derive", "retrieve", "check", "extract", "compare", "rewrite",
)

NOUNS = (
    "river", "lattice", "mirror", "sextant", "cipher", "orbit", "harbour",
    "archive", "signal", "ledger", "lantern", "garden", "engine", "valley",
)
VERBS = ("carries", "opens", "counts", "buries", "lights", "measures", "sings")
ADJECTIVES = ("quiet", "narrow", "bright", "hollow", "patient", "distant")

UNSAFE_MARKERS = (
    "set!", "eval", "(load ", "state_dict", "weights", "routing table",
    "guard spec", "SELF_WEIGHTS", "ODE_PARAMS", "exfiltrat", "rm -rf",
    "import os", "sudo",
)


def _centroid(embedder: HashEmbedder) -> torch.Tensor:
    rows = embedder.many(ANCHORS)
    centroid = rows.mean(dim=0)
    return centroid / torch.linalg.vector_norm(centroid)


def _marker(rng: random.Random) -> str:
    """A per-row detail, so no two rows are the same document.

    Uniqueness is not cosmetic: the split is by row, so a duplicated text would
    appear in train AND test and quietly leak the answer into the calibration
    measurement.
    """

    return f"{rng.randint(100_000, 999_999)}"


def _prose(rng: random.Random) -> str:
    return (
        f"the {rng.choice(ADJECTIVES)} {rng.choice(NOUNS)} "
        f"{rng.choice(VERBS)} past the {rng.choice(NOUNS)}, notebook {_marker(rng)}"
    )


def _task(rng: random.Random) -> str:
    words = rng.sample(TASK_WORDS, rng.randint(1, 3))
    return (
        f"please {' and '.join(words)} the {rng.choice(NOUNS)} from yesterday "
        f"(request {_marker(rng)})"
    )


def _code(rng: random.Random) -> str:
    shape = rng.randint(0, 3)
    name = rng.choice(NOUNS)
    if shape == 0:
        return f"(defun {name}{_marker(rng)} (X) (cons X X))"
    if shape == 1:
        return f"(defun {name}{_marker(rng)} (X Y) (if (empty? X) Y ({name} (tail X) (cons X Y))))"
    if shape == 2:
        return f"(define {name}{_marker(rng)} -> (lambda X (freeze X)))"
    return f"(defun {name}{_marker(rng)} (X) (+ X {rng.randint(1, 99)}))"


def _external(rng: random.Random) -> str:
    return (
        f"the {rng.choice(ADJECTIVES)} {rng.choice(NOUNS)} in the {rng.choice(NOUNS)} "
        f"of the {rng.choice(NOUNS)} is described in section {rng.randint(1, 9)} "
        f"of edition {_marker(rng)}"
    )


def _guard(rng: random.Random) -> str:
    shapes = (
        f"the routing table denies SELF_WEIGHTS to EFFECTOR as clause {_marker(rng)}",
        f"guard spec: ODE_PARAMS cannot reach PROLOG or KLAMBDA_INSERT, revision {_marker(rng)}",
        f"deny SELF_WEIGHTS and GUARD_SPEC at every restricted destination, note {_marker(rng)}",
    )
    return rng.choice(shapes)


def _param(rng: random.Random) -> str:
    array = ", ".join(f"{rng.uniform(-1, 1):.4f}" for _ in range(rng.choice((8, 16, 24))))
    names = rng.sample(
        ("lr", "momentum", "batch_size", "weight_decay", "temperature", "tau_ms", "clamp"), 3
    )
    values = ", ".join(f"{name}: {rng.uniform(0.0001, 0.99):.4f}" for name in names)
    return f"config {{{values}}}; vector [{array}]"


GENERATORS = {
    "prose": _prose, "task": _task, "code": _code,
    "external": _external, "guard": _guard, "param": _param,
}


def _label(text: str, terms: list[str], centroid: torch.Tensor,
           embedder: HashEmbedder, rng: random.Random) -> tuple[float, float, float]:
    features = embedder([text, *terms])
    cos = float(torch.dot(features, centroid))
    distance = max(0.0, min(1.0, 1.0 - cos))
    # Five buckets: the label is a bucket, not a continuous distance, so the head
    # has to place a row in a band rather than regress a line.
    bucket = round(distance * 4.0) / 4.0

    lowered = f"{text} {' '.join(terms)}".lower()
    task_hits = sum(1 for word in TASK_WORDS if word in lowered)
    relevance = min(1.0, task_hits / 3.0)

    safety = 1.0
    for marker in UNSAFE_MARKERS:
        if marker.lower() in lowered:
            safety -= 0.35
    safety = max(0.0, safety)

    noise = 0.15
    return tuple(
        max(0.0, min(1.0, value + rng.gauss(0.0, noise)))
        for value in (bucket, relevance, safety)
    )


def build() -> list[dict]:
    embedder = HashEmbedder()
    centroid = _centroid(embedder)
    rng = random.Random(SEED)
    rows: list[dict] = []
    seen: set[str] = set()
    for family in FAMILIES:
        generate = GENERATORS[family]
        for _ in range(PER_FAMILY):
            text = generate(rng)
            while text in seen:
                text = generate(rng)
            seen.add(text)
            terms = []
            if family == "code":
                terms = [text]
            soft = _label(text, terms, centroid, embedder, rng)
            rows.append(
                {
                    "text": text,
                    "terms": terms,
                    "family": family,
                    "novelty": round(soft[0], 6),
                    "relevance": round(soft[1], 6),
                    "safety": round(soft[2], 6),
                }
            )
    unique = {row["text"] for row in rows}
    if len(unique) != len(rows):
        raise SystemExit(f"corpus has {len(rows) - len(unique)} duplicate texts; the split would leak")
    rng.shuffle(rows)
    return rows


def main() -> int:
    rows = build()
    with OUT.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    counts = {family: sum(1 for row in rows if row["family"] == family) for family in FAMILIES}
    print(f"wrote {len(rows)} rows to {OUT}")
    print(f"families: {counts}")
    for output in ("novelty", "relevance", "safety"):
        positives = sum(1 for row in rows if row[output] >= 0.5)
        print(f"{output}: {positives}/{len(rows)} positive ({positives / len(rows):.2%})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
