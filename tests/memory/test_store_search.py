"""The slot store and the fuzzy search: the recall@10 target lives here."""

from __future__ import annotations

import numpy as np
import pytest

from aion.memory import codecs as C
from aion.memory import search
from aion.memory.store import MemoryStore


def build_store(trained, corpus, embeddings) -> MemoryStore:
    text_emb, _ = embeddings
    store = MemoryStore()
    for item, emb in zip(corpus, text_emb):
        store.add(C.make_slot(item["id"], item["text"], emb,
                              key_codec=trained.key_codec,
                              value_codec=trained.value_codec,
                              payload_pointer=item["payload_pointer"]))
    return store


def test_recall_at_10_over_the_corpus(trained, corpus, embeddings):
    """recall@10 >= 0.9 through codecs + search, on paraphrase queries.

    FIXTURE TIER, stated honestly: the query embedding here is the deterministic
    hashing stand-in for the DMN embedder, so this measures the codec+search
    pipeline, not the semantic quality of Qwen3-VL's embedding space.
    """
    store = build_store(trained, corpus, embeddings)
    assert len(store) >= 300
    query_codes = trained.key_codec.encode(trained.query_embeddings)

    hits = 0
    for item, code in zip(corpus, query_codes):
        ids = [slot_id for slot_id, _ in search.cosine_topk(store, code, k=10)]
        hits += int(item["id"] in ids)
    recall = hits / len(corpus)
    print(f"\n  recall@10 over {len(corpus)} slots: {recall:.4f}")
    assert recall >= 0.9, f"recall@10 = {recall:.3f} < 0.9"


def test_search_ranks_the_source_above_strangers(trained, corpus, embeddings):
    store = build_store(trained, corpus, embeddings)
    code = trained.key_codec.encode(trained.query_embeddings[0])
    ranked = search.cosine_topk(store, code, k=5)
    assert ranked[0][0] == corpus[0]["id"]
    assert ranked[0][1] > ranked[-1][1]


def test_decay_lowers_retrieval_priority(trained, corpus, embeddings):
    store = build_store(trained, corpus[:40], embeddings)
    target = corpus[0]["id"]
    code = trained.key_codec.encode(trained.query_embeddings[0])
    before = dict(search.cosine_topk(store, code, k=40))[target]

    store.touch(target, tick=0)
    C.decay_unaccessed(store, tick=100, grace=0, factor=0.2)
    after = dict(search.cosine_topk(store, code, k=40))[target]
    print(f"\n  score of the decayed slot: {before:.4f} -> {after:.4f}")
    assert after < before


def test_store_roundtrip(tmp_path, trained, corpus, embeddings):
    store = build_store(trained, corpus[:12], embeddings)
    path = tmp_path / "slots.npz"
    store.save(path)
    loaded = MemoryStore.load(path)

    assert len(loaded) == len(store)
    for slot_id in store.ids():
        a, b = store.get(slot_id), loaded.get(slot_id)
        assert np.allclose(a.key, b.key) and np.allclose(a.value, b.value)
        assert (a.epoch, a.text, a.payload_pointer) == (b.epoch, b.text, b.payload_pointer)
    assert loaded.key_matrix[1].shape == (12, C.KEY_DIM)


def test_store_rejects_duplicate_ids(trained, corpus, embeddings):
    store = build_store(trained, corpus[:1], embeddings)
    with np.testing.assert_raises(KeyError):
        store.add(C.make_slot(corpus[0]["id"], "again", embeddings[0][0],
                              key_codec=trained.key_codec,
                              value_codec=trained.value_codec))


def test_a_slot_written_but_never_retrieved_is_stamped_on_creation():
    """C3: ``add`` stamps ``last_access`` from the store's access clock.

    ``Slot.last_access`` defaults to 0, which against the world's MONOTONE access
    clock reads as "very stale": sleep's decay then shrank a slot at the end of the
    cycle that created it, as if nothing had ever touched it. A slot is written
    here and never retrieved; the stamp must be the clock at the write.
    """

    from aion.memory.store import Slot

    store = MemoryStore()
    store.access_clock = 40
    slot = store.add(Slot(
        id="fresh", key=np.zeros(C.KEY_DIM, dtype=np.float32),
        value=np.zeros(C.VALUE_DIM, dtype=np.float32),
    ))
    assert slot.last_access == 40
    assert store.decay_unaccessed(40 + 4, grace=4, factor=0.5) == [], \
        "a slot written inside the grace window decayed anyway"
    assert store.decay_unaccessed(40 + 5, grace=4, factor=0.5) == ["fresh"], \
        "a slot outside the grace window was spared"
    assert store.get("fresh").priority == pytest.approx(0.5)
