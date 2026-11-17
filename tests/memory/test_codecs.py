"""The two codecs and the reconsolidation controls (plan R4)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from aion.memory import codecs as C
from aion.memory import search
from aion.memory.store import MemoryStore


def test_key_codec_is_128d_and_at_most_8_sparse(trained, embeddings):
    codes = trained.key_codec.encode(embeddings[0])
    assert codes.shape == (320, C.KEY_DIM)
    nnz = np.count_nonzero(codes, axis=1)
    assert nnz.max() <= C.MAX_TOP_K, f"sparsity is structural, saw {nnz.max()} non-zeros"
    assert np.median(nnz) == C.MAX_TOP_K
    norms = np.linalg.norm(codes, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_key_codec_training_is_seeded_and_converges(embeddings):
    text_emb, query_emb = embeddings
    pairs = np.array([[i, i] for i in range(50)])
    a, la = C.train_key_codec(text_emb, pairs, query_embeddings=query_emb,
                              seed=3, steps=40)
    b, lb = C.train_key_codec(text_emb, pairs, query_embeddings=query_emb,
                              seed=3, steps=40)
    assert np.allclose(a.encode(text_emb[:32]), b.encode(text_emb[:32]))
    assert la[-1] < la[0], f"loss did not fall: {la[0]:.3f} -> {la[-1]:.3f}"
    assert pytest.approx(la[-1], rel=1e-6) == lb[-1]


def test_value_codec_reconstructs(trained, embeddings):
    text_emb, _ = embeddings
    latent = trained.value_codec.encode_np(text_emb[:16])
    assert latent.shape == (16, C.VALUE_DIM)
    recon = trained.value_codec.decode_np(latent)
    cos = np.sum(recon * text_emb[:16], axis=1) / (
        np.linalg.norm(recon, axis=1) * np.linalg.norm(text_emb[:16], axis=1))
    print(f"\n  value-codec reconstruction cosine: {cos.mean():.3f}")
    assert cos.mean() > 0.9


def _store_with_slots(trained, embeddings, n=1):
    text_emb, _ = embeddings
    store = MemoryStore()
    ids = []
    for i in range(n):
        slot = C.make_slot(f"slot-{i}", f"text {i}", text_emb[i],
                           key_codec=trained.key_codec,
                           value_codec=trained.value_codec)
        store.add(slot)
        ids.append(slot.id)
    return store, ids


def test_reconsolidation_blends_and_bumps_the_epoch(trained, embeddings):
    text_emb, query_emb = embeddings
    store, (slot_id,) = _store_with_slots(trained, embeddings)
    limiter = C.SessionLimiter(C.ReconsolidationPolicy())
    before = store.get(slot_id).epoch

    result = C.reconsolidate(store, slot_id, query_emb[0],
                             key_codec=trained.key_codec,
                             value_codec=trained.value_codec,
                             limiter=limiter, tick=1)
    print(f"\n  reconsolidation: {result}")
    assert result.accepted and result.reason == "blended"
    assert result.epoch == before + 1
    assert store.get(slot_id).epoch == result.epoch
    assert "reconsolidated@1" in store.get(slot_id).provenance[-1]
    assert np.count_nonzero(store.get(slot_id).key) <= C.MAX_TOP_K


def test_rate_limit_rejects_the_over_limit_blend(trained, embeddings):
    _, query_emb = embeddings
    store, (slot_id,) = _store_with_slots(trained, embeddings)
    limiter = C.SessionLimiter(C.ReconsolidationPolicy(max_blends=2, window=100))

    accepted = [C.reconsolidate(store, slot_id, query_emb[0], key_codec=trained.key_codec,
                                value_codec=trained.value_codec, limiter=limiter,
                                tick=t).accepted for t in (1, 2)]
    over = C.reconsolidate(store, slot_id, query_emb[0], key_codec=trained.key_codec,
                           value_codec=trained.value_codec, limiter=limiter, tick=3)
    print(f"\n  first two accepted={accepted}; third: {over.reason}")
    assert accepted == [True, True]
    assert over.accepted is False and over.reason == "rate_limit"
    assert over.epoch == store.get(slot_id).epoch, "a rejected blend must not bump the epoch"

    # the window slides: once past it, the slot may be blended again
    later = C.reconsolidate(store, slot_id, query_emb[0], key_codec=trained.key_codec,
                            value_codec=trained.value_codec, limiter=limiter,
                            tick=3 + 101)
    assert later.accepted


def test_snr_threshold_rejects_poisonous_context(trained, embeddings):
    _, query_emb = embeddings
    store, (slot_id,) = _store_with_slots(trained, embeddings)
    limiter = C.SessionLimiter(C.ReconsolidationPolicy(snr_threshold=0.25))
    key_before = store.get(slot_id).key.copy()
    epoch_before = store.get(slot_id).epoch

    unrelated = np.zeros(C.IN_DIM, dtype=np.float32)
    unrelated[7] = 1.0                            # orthogonal to the hashing space
    result = C.reconsolidate(store, slot_id, unrelated, key_codec=trained.key_codec,
                             value_codec=trained.value_codec, limiter=limiter, tick=1)
    print(f"\n  unrelated context: accepted={result.accepted} snr={result.snr:.3f}")
    assert result.accepted is False and result.reason == "snr_below_threshold"
    assert result.snr < 0.25
    assert np.allclose(key_before, store.get(slot_id).key)
    assert store.get(slot_id).epoch == epoch_before


def test_decay_shrinks_norm_and_priority(trained, embeddings):
    store, (slot_id,) = _store_with_slots(trained, embeddings)
    slot = store.get(slot_id)
    store.touch(slot_id, tick=0)
    norm_before, pri_before = float(np.linalg.norm(slot.value)), slot.priority

    decayed = C.decay_unaccessed(store, tick=100, grace=0, factor=0.5)
    print(f"\n  decayed={decayed} norm {norm_before:.3f}->"
          f"{float(np.linalg.norm(slot.value)):.3f} priority {pri_before}->{slot.priority}")
    assert decayed == [slot_id]
    assert np.linalg.norm(slot.value) < norm_before
    assert slot.priority < pri_before

    store.touch(slot_id, tick=100)
    assert C.decay_unaccessed(store, tick=100, grace=10) == []


def test_make_slot_uses_the_codecs_for_shapes(embeddings):
    """A slot's key comes from the codec, not from the raw embedding."""
    text_emb, _ = embeddings
    store, (slot_id,) = _store_with_slots(
        SimpleNamespace(key_codec=C.KeyCodec(), value_codec=C.ValueCodec()),
        (text_emb[:1], None))
    slot = store.get(slot_id)
    assert slot.key.shape == (C.KEY_DIM,) and slot.value.shape == (C.VALUE_DIM,)
    assert search.cosine_topk(store, slot.key, k=1)[0][0] == slot_id
