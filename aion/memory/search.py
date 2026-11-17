"""Fuzzy memory search: exact cosine top-k over the slot keys.

Brute force on purpose (plan R10). The keys are 128-d and sparse, so a full pass
over thousands of slots is a single matmul; FAISS-class indexing only pays above
~100k slots, and the growth path when it does is: replace ``cosine_topk``'s body
with an ANN index behind the same signature (the sleep cycle re-sparsifies at the
same time, which is what keeps the index honest).

``hashing_embed`` is a CPU stand-in for the DMN embedder so the fixture tier can
run without a model. It is *not* the plan's sensory encoder: it canonicalises a
small synonym table and hashes character n-grams into 384 buckets, so a
paraphrase lands near its source. Every number measured through it is
fixture-tier, not a claim about Qwen3-VL's embedding space.
"""

from __future__ import annotations

import hashlib
import re
from typing import Iterable

import numpy as np

from .store import MemoryStore

EMBED_DIM = 384

_TOKEN = re.compile(r"[a-z0-9]+")

#: Canonicalisation used only by the stand-in embedder (a real embedder learns it).
_SYNONYMS = {
    "big": "large", "huge": "large", "small": "little", "tiny": "little",
    "quick": "fast", "rapid": "fast", "speedy": "fast",
    "purchase": "buy", "bought": "buy", "buys": "buy",
    "starts": "begin", "started": "begin", "start": "begin",
    "fix": "repair", "fixed": "repair", "mends": "repair",
    "writes": "write", "wrote": "write", "written": "write",
    "user": "person", "users": "person", "people": "person", "human": "person",
    "error": "fault", "errors": "fault", "bug": "fault", "bugs": "fault",
    "day": "session", "days": "session", "meeting": "session",
    "took": "carried", "take": "carried", "takes": "carried",
    "ship": "deliver", "ships": "deliver", "shipped": "deliver",
}


def _tokens(text: str) -> list[str]:
    out = []
    for tok in _TOKEN.findall(text.lower()):
        out.append(_SYNONYMS.get(tok, tok))
    return out


def _stable_index(token: str, dim: int) -> tuple[int, float]:
    digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
    value = int.from_bytes(digest, "big")
    return value % dim, 1.0 if (value >> 63) & 1 else -1.0


def hashing_embed(text: str, dim: int = EMBED_DIM) -> np.ndarray:
    """Deterministic text -> unit-norm 384-d vector (CPU stand-in embedder)."""
    vec = np.zeros(dim, dtype=np.float32)
    toks = _tokens(text)
    for i, tok in enumerate(toks):
        idx, sign = _stable_index(tok, dim)
        w = 1.0 if i < 4 else 0.6          # early tokens carry the topic
        vec[idx] += sign * w
        if i + 1 < len(toks):
            bidx, bsign = _stable_index(tok + "_" + toks[i + 1], dim)
            vec[bidx] += bsign * 0.5
    norm = float(np.linalg.norm(vec))
    if norm == 0.0:
        return vec
    return vec / norm


def embed_many(texts: Iterable[str], dim: int = EMBED_DIM) -> np.ndarray:
    return np.stack([hashing_embed(t, dim) for t in texts]) if texts else \
        np.zeros((0, dim), dtype=np.float32)


def cosine_topk(store: MemoryStore, query_key: np.ndarray, k: int = 10,
                *, use_priority: bool = True) -> list[tuple[str, float]]:
    """Exact cosine top-k. Returns [(slot_id, score)], best first."""
    ids, matrix = store.key_matrix
    if not ids:
        return []
    q = np.asarray(query_key, dtype=np.float32).reshape(-1)
    qn = float(np.linalg.norm(q))
    if qn == 0.0:
        return []
    scores = (matrix @ (q / qn)).astype(np.float32)
    if use_priority:
        pri = np.array([store.get(i).priority for i in ids], dtype=np.float32)
        scores = scores * pri
    k = min(k, len(ids))
    top = np.argpartition(-scores, k - 1)[:k] if k < len(ids) else np.arange(len(ids))
    order = top[np.argsort(-scores[top])]
    return [(ids[int(i)], float(scores[int(i)])) for i in order]
