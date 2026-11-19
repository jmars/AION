"""The DMN's memory feed: retrieve -> decode -> use -> reconsolidate (edges 10/11).

The DMN's association-generation role is the loop's one dataflow edge that was
stub-shaped: the world handed the generator synthetic ids (``tick % 97``) and the
generator never saw a byte of the store. This module is the real edge, and it is
built to the CEN's own pattern (edge 7, ``cen/wm.py``): retrieve the store's top-k
for the CURRENT context key, decode the hits into the material the generator is
conditioned on, and -- because access is a write, not a read -- reconsolidate
every slot that was used with the context of that use.

FOUR DESIGN POINTS, all of them consequences of a measured or recorded law:

1. **Cosine only, never importance-ranked.** ``search.cosine_topk`` multiplies the
   scores by ``Slot.priority`` by default; this feed passes ``use_priority=False``.
   P23's selection ban (ledger #981) is exactly this: gravity may act on RATE (k,
   thoroughness), never on SELECTION (the ranking key). A priority-weighted
   argmax re-feeds the slots that were fed before -- the Polya urn -- and the
   failure is silent because recall@k *rises* while the retrieved set narrows.
   ``tests/dmn/test_feed.py`` holds the property: decay a slot's priority to
   nothing and its retrieval order does not move.

2. **The CPU tier's cortical codec is the fold the ingest path writes with.**
   ``curriculum.ingest`` writes ``key = fold(embed, KEY_DIM)`` and
   ``value = fold(embed, VALUE_DIM)``; ``codecs.reconsolidate`` re-encodes both
   after the blend. So the codec adapters here are that same fold (plus its
   block-expansion adjoint for decode) rather than a trained ``KeyCodec``: a
   trained codec's key lives in a DIFFERENT space from every slot already in the
   store, and a reconsolidated key would stop being comparable with its
   neighbours -- retrieval would silently degrade. The fold's decode is exact at
   the block grain and lossy inside a block (the block's mean survives, its
   within-block variation does not), which is what makes the blend-SNR floor a
   real test rather than a tautology.

3. **The R4 guards are the library's, unweakened.** ``codecs.reconsolidate``
   enforces the per-slot rate limit and the blend-SNR floor; a context unrelated
   to the slot leaves the slot untouched. This module supplies the policy, the
   limiter and the codecs -- never a second, weaker copy of the check.

4. **The per-slot epoch is NOT a global clock bump.** ``EpochBook.reconsolidate``
   advances the persisted clock, and the clock is the tier-3 invalidation
   trigger: every tabled goal older than the newest write is stale. Bumping it
   once per accepted blend would stale every table on every tick and take M6's
   measured hit rate to zero. The slot's own ``epoch`` field is the per-slot
   event (``store.py``: "epochs are stamped on the slot, not on the codec, because
   reconsolidation is a per-slot event"), and ``note_slot`` records it in the
   book's ledger without moving the clock.

The DIVERSITY PRINT is here too, because it is a property of a retrieved SET and
nothing else measures it: the mean pairwise cosine among the keys a single
retrieval returned. 1.0 means every hit is the same memory re-fed (the urn);
near 0 means the set spans the store. It is PRINTED and recorded, never gated:
P23 is a property the record reports, and a gate on it would become a number to
tune rather than a symptom to read.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np

from ..memory.codecs import (
    ReconsolidationPolicy,
    ReconsolidationResult,
    SessionLimiter,
    reconsolidate,
)
from ..memory.search import EMBED_DIM, cosine_topk, hashing_embed
from ..memory.store import KEY_DIM, VALUE_DIM, MemoryStore

#: The reason stamped on every blend this feed causes (it rides ``provenance``).
FEED_REASON = "dmn-emission"


# --------------------------------------------------------------------------- #
# The CPU tier's codec adapters: the fold, and its adjoint
# --------------------------------------------------------------------------- #


def fold(vector: Any, dim: int) -> np.ndarray:
    """Fold an embedding onto ``dim`` by block sums, unit-normalised.

    The same arithmetic ``training.curriculum.code_key`` writes slots with; it is
    restated here as the codec's ENCODE so the two cannot drift apart silently --
    ``tests/dmn/test_feed.py`` asserts they agree.
    """

    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    blocks = [float(np.sum(vector[start: start + 8]))
              for start in range(0, len(vector), 8)]
    out = np.zeros(dim, dtype=np.float32)
    for index, value in enumerate(blocks[:dim]):
        out[index] = value
    norm = float(np.linalg.norm(out))
    return out if norm == 0.0 else out / norm


def unfold(coded: Any, dim: int = EMBED_DIM) -> np.ndarray:
    """The fold's adjoint: each block's mean over its eight coordinates.

    ``fold(unfold(z)) == z`` exactly, so a decode/re-encode round trip does not
    move a slot's value; what the round trip loses is the within-block variation,
    which is why the blend's SNR is measured against a decoded vector and not
    against the original embedding.
    """

    coded = np.asarray(coded, dtype=np.float32).reshape(-1)
    out = np.zeros(dim, dtype=np.float32)
    for index, value in enumerate(coded[: dim // 8]):
        out[index * 8: (index + 1) * 8] = value / 8.0
    norm = float(np.linalg.norm(out))
    return out if norm == 0.0 else out / norm


class FoldKeyCodec:
    """``codecs.KeyCodec``'s interface over the fold the store is written with."""

    def __init__(self, in_dim: int = EMBED_DIM, code_dim: int = KEY_DIM):
        self.in_dim, self.code_dim = in_dim, code_dim

    def encode(self, x: Any) -> np.ndarray:
        rows = np.atleast_2d(np.asarray(x, dtype=np.float32))
        return np.stack([fold(row, self.code_dim) for row in rows])

    encode_np = encode


class FoldValueCodec:
    """``codecs.ValueCodec``'s interface over the fold, with the adjoint decode."""

    def __init__(self, in_dim: int = EMBED_DIM, value_dim: int = VALUE_DIM):
        self.in_dim, self.value_dim = in_dim, value_dim

    def encode_np(self, x: Any) -> np.ndarray:
        rows = np.atleast_2d(np.asarray(x, dtype=np.float32))
        return np.stack([fold(row, self.value_dim) for row in rows])

    encode = encode_np

    def decode_np(self, z: Any) -> np.ndarray:
        rows = np.atleast_2d(np.asarray(z, dtype=np.float32))
        return np.stack([unfold(row, self.in_dim) for row in rows])

    decode = decode_np


# --------------------------------------------------------------------------- #
# What one retrieval is
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Association:
    """One decoded hit: the slot's cortical metadata, as the generator sees it."""

    slot_id: str
    text: str
    payload_pointer: str
    score: float

    def line(self) -> str:
        """The association material, one line: content plus its payload pointer."""
        if self.payload_pointer:
            return f"{self.text} (payload: {self.payload_pointer})"
        return self.text


@dataclass(frozen=True)
class Retrieval:
    """One tick's retrieval: the key it was made with, and what came back."""

    context: str
    key: Optional[np.ndarray]
    associations: tuple[Association, ...] = ()
    #: Mean pairwise cosine among the retrieved keys: the diversity print.
    diversity: float = 0.0

    @property
    def ids(self) -> list[str]:
        return [a.slot_id for a in self.associations]

    def material(self) -> tuple[str, ...]:
        """The decoded association material, in retrieval order."""
        return tuple(a.line() for a in self.associations)

    def __len__(self) -> int:
        return len(self.associations)


def diversity_of(store: MemoryStore, slot_ids: Sequence[str]) -> float:
    """Mean pairwise cosine among these slots' keys (0.0 for fewer than two).

    This is the concentration of ONE retrieved set: 1.0 is the same memory fed
    back k times, 0.0 is a set spanning the store. It is a print, never a bar.
    """

    if len(slot_ids) < 2:
        return 0.0
    keys = [np.asarray(store.get(slot_id).key, dtype=np.float32)
            for slot_id in slot_ids if slot_id in store]
    if len(keys) < 2:
        return 0.0
    scores: list[float] = []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = keys[i], keys[j]
            denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
            if denominator == 0.0:
                continue
            scores.append(float(np.dot(a, b)) / denominator)
    return sum(scores) / len(scores) if scores else 0.0


# --------------------------------------------------------------------------- #
# The feed
# --------------------------------------------------------------------------- #


@dataclass
class MemoryFeed:
    """Retrieve by the context key, decode, and reconsolidate what was used."""

    store: MemoryStore
    k: int = 4
    policy: ReconsolidationPolicy = field(default_factory=ReconsolidationPolicy)
    key_codec: Any = None
    value_codec: Any = None
    limiter: SessionLimiter = None            # type: ignore[assignment]
    #: What the run reports about the feed it actually drove.
    stats: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.key_codec is None:
            self.key_codec = FoldKeyCodec()
        if self.value_codec is None:
            self.value_codec = FoldValueCodec()
        if self.limiter is None:
            self.limiter = SessionLimiter(self.policy)
        self.stats = {
            "retrievals": 0, "hits": 0, "empty": 0,
            "blends_accepted": 0, "blends_rate_limited": 0, "blends_snr_rejected": 0,
            "diversity_sum": 0.0, "diversity_n": 0,
            "snr_sum": 0.0,
        }

    # -- the edge -------------------------------------------------------- #
    def retrieve(self, context: str) -> Retrieval:
        """The store's top-k for ``context`` -- cosine similarity, and nothing else."""

        if len(self.store) == 0:
            self.stats["empty"] += 1
            return Retrieval(context=context, key=None)
        key = fold(hashing_embed(context), KEY_DIM)
        hits = cosine_topk(self.store, key, self.k, use_priority=False)
        associations = tuple(
            Association(slot_id=slot_id, text=self.store.get(slot_id).text,
                        payload_pointer=self.store.get(slot_id).payload_pointer,
                        score=score)
            for slot_id, score in hits
        )
        retrieval = Retrieval(
            context=context, key=key, associations=associations,
            diversity=diversity_of(self.store, [a.slot_id for a in associations]),
        )
        self.stats["retrievals"] += 1
        self.stats["hits"] += len(associations)
        if associations:
            self.stats["diversity_sum"] += retrieval.diversity
            self.stats["diversity_n"] += 1
        return retrieval

    def reconsolidate(self, retrieval: Retrieval, context: str, tick: int, *,
                      book: Any = None) -> tuple[ReconsolidationResult, ...]:
        """Blend each used slot with the context of this use (access IS a write).

        ``context`` is the emission's context -- what the DMN was conditioned on
        when it used these slots. A blend below the policy's SNR floor is
        REJECTED and the slot keeps its bytes: an unrelated context does not get
        to poison a memory that merely happened to be retrieved.
        """

        if not retrieval.associations:
            return ()
        vector = hashing_embed(context)
        results: list[ReconsolidationResult] = []
        for association in retrieval.associations:
            if association.slot_id not in self.store:
                # Sleep may have pruned the slot between the retrieve and the
                # blend; a vanished slot is not an error, it is a race the
                # single-threaded loop cannot lose -- but the guard is cheap.
                continue
            result = reconsolidate(
                self.store, association.slot_id, vector,
                key_codec=self.key_codec, value_codec=self.value_codec,
                limiter=self.limiter, tick=tick, book=None, clock=None,
                policy=self.policy, reason=FEED_REASON,
            )
            results.append(result)
            if result.accepted:
                self.stats["blends_accepted"] += 1
                self.stats["snr_sum"] += result.snr
                if book is not None:
                    # The slot's epoch, in the book's ledger, WITHOUT a clock bump:
                    # see the module docstring, point 4.
                    book.note_slot(association.slot_id, result.epoch or 0)
            elif result.reason == "rate_limit":
                self.stats["blends_rate_limited"] += 1
            elif result.reason == "snr_below_threshold":
                self.stats["blends_snr_rejected"] += 1
        return tuple(results)

    # -- reporting ------------------------------------------------------- #
    @property
    def mean_diversity(self) -> float:
        n = int(self.stats.get("diversity_n") or 0)
        return float(self.stats.get("diversity_sum") or 0.0) / n if n else 0.0

    @property
    def mean_snr(self) -> float:
        n = int(self.stats.get("blends_accepted") or 0)
        return float(self.stats.get("snr_sum") or 0.0) / n if n else 0.0

    def summary(self) -> dict[str, Any]:
        """The feed's own numbers, for a gate's print or a run's report."""
        out = {key: value for key, value in self.stats.items()
               if key not in ("diversity_sum", "diversity_n", "snr_sum")}
        out["mean_diversity"] = round(self.mean_diversity, 6)
        out["mean_snr"] = round(self.mean_snr, 6)
        out["slots"] = len(self.store)
        out["k"] = self.k
        out["policy"] = {
            "max_blends": self.policy.max_blends,
            "window": self.policy.window,
            "snr_threshold": self.policy.snr_threshold,
            "blend_alpha": self.policy.blend_alpha,
        }
        return out

    def as_lines(self) -> list[str]:
        s = self.summary()
        return [
            f"  memory feed: {s['retrievals']} retrieval(s), {s['hits']} hit(s) "
            f"from {s['slots']} slot(s) at k={s['k']}, {s['empty']} empty",
            f"  memory feed: {s['blends_accepted']} blend(s) accepted "
            f"(mean SNR {s['mean_snr']:.4f}), {s['blends_rate_limited']} rate-limited, "
            f"{s['blends_snr_rejected']} SNR-rejected",
            f"  memory feed: retrieved-set diversity {s['mean_diversity']:.4f} "
            f"(mean pairwise cosine; 1.0 = the same memory re-fed -- a PRINT, not a bar)",
        ]


def make_feed(store: MemoryStore, k: int = 4,
              policy: Optional[ReconsolidationPolicy] = None) -> MemoryFeed:
    return MemoryFeed(store=store, k=k, policy=policy or ReconsolidationPolicy())
