"""Shared fixtures for the memory/prolog gate.

Everything here is CPU-only and seeded: the fixture tier is the tier CI runs, so
a number that cannot be reproduced from this file is not a number.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]      # aion/
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aion.memory import codecs as memory_codecs        # noqa: E402
from aion.memory import search                        # noqa: E402
from aion.prolog import PrologServer                  # noqa: E402

CORPUS_PATH = ROOT / "fixtures" / "memory_corpus" / "items.jsonl"


@pytest.fixture(scope="session")
def corpus() -> list[dict]:
    with CORPUS_PATH.open() as fh:
        items = [json.loads(line) for line in fh if line.strip()]
    assert len(items) >= 300, f"corpus is too small: {len(items)}"
    return items


@pytest.fixture(scope="session")
def embeddings(corpus: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    return (search.embed_many([i["text"] for i in corpus]),
            search.embed_many([i["paraphrase"] for i in corpus]))


@pytest.fixture(scope="session")
def trained(corpus: list[dict], embeddings) -> SimpleNamespace:
    """Codecs trained once per session: ~5s, seeded, reproducible."""
    text_emb, query_emb = embeddings
    pairs = np.array([[i, i] for i in range(len(corpus))])
    key_codec, key_losses = memory_codecs.train_key_codec(
        text_emb, pairs, query_embeddings=query_emb, seed=0)
    value_codec, value_losses = memory_codecs.train_value_codec(
        text_emb, seed=0, steps=200)
    return SimpleNamespace(
        key_codec=key_codec, value_codec=value_codec,
        text_embeddings=text_emb, query_embeddings=query_emb,
        key_losses=key_losses, value_losses=value_losses,
    )


@pytest.fixture
def server():
    with PrologServer() as srv:
        yield srv
