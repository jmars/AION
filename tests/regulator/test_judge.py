"""The Judge's interface: ranges, determinism, and the embedder seam."""

from __future__ import annotations

import hashlib
import math

import pytest
import torch

from aion.bus.envelope import GuardTag, Kind, Node, SemVecPayload
from aion.judge.head import (
    FEATURE_DIM,
    OUTPUTS,
    HashEmbedder,
    Judge,
    judge_fingerprint,
    semvec_from_scores,
)


def test_embedder_is_deterministic_and_unit_norm():
    embedder = HashEmbedder()
    first = embedder("(defun lattice (X) (cons X X))")
    second = embedder("(defun lattice (X) (cons X X))")
    assert torch.equal(first, second)
    assert first.shape == (FEATURE_DIM,)
    assert math.isclose(float(torch.linalg.vector_norm(first)), 1.0, rel_tol=1e-9)
    # An empty payload must not divide by zero.
    assert float(torch.linalg.vector_norm(embedder(""))) == 0.0


def test_embedder_ignores_process_hash_salt():
    """blake2b, not hash(): the slot for a token cannot move between processes.

    The expected bucket is recomputed here from blake2b directly, so this test
    fails if the embedder ever falls back to ``hash()`` (which is salted per
    process and would make every golden number in the gate unstable).
    """

    embedder = HashEmbedder()
    digest = hashlib.blake2b(b"river", digest_size=8).digest()
    expected = (int.from_bytes(digest[:4], "big") % FEATURE_DIM, 1.0 if digest[4] & 1 else -1.0)
    assert embedder._hash("river") == expected
    assert HashEmbedder(7)._hash("river")[0] < 7


def test_judge_is_seeded_and_does_not_touch_the_global_rng():
    before = torch.get_rng_state().clone()
    first = Judge(FEATURE_DIM, seed=7)
    after = torch.get_rng_state()
    assert torch.equal(before, after), "Judge.__init__ moved the process RNG"

    second = Judge(FEATURE_DIM, seed=7)
    other = Judge(FEATURE_DIM, seed=8)
    features = HashEmbedder()("the quiet river carries sediment")
    assert torch.equal(first.probabilities(features), second.probabilities(features))
    assert not torch.equal(first.probabilities(features), other.probabilities(features))
    assert judge_fingerprint(first) == judge_fingerprint(second)
    assert judge_fingerprint(first) != judge_fingerprint(other)


@pytest.mark.parametrize("text", ["", "the river", "(defun f (X) X)", "x" * 500])
def test_score_returns_a_semvec_in_range(text, tmp_path):
    judge = Judge()
    semvec = judge.score_payload(text)
    for output in OUTPUTS:
        value = getattr(semvec, output)
        assert 0.0 <= value <= 1.0
    assert 0.0 < semvec.conf < 1.0
    assert len(semvec.intervals) == len(OUTPUTS)
    for (low, high), output in zip(semvec.intervals, OUTPUTS):
        assert 0.0 <= low <= high <= 1.0
        # With no calibrator attached the interval is degenerate: the raw read is
        # reported as-is, not decorated with a precision it does not have.
        assert low == getattr(semvec, output) == high


def test_score_rejects_a_matrix_and_score_many_takes_one():
    judge = Judge()
    with pytest.raises(ValueError):
        judge.score(torch.zeros(4, FEATURE_DIM))
    semvecs = judge.score_many(torch.zeros(4, FEATURE_DIM))
    assert len(semvecs) == 4


def test_payload_is_the_existing_bus_model():
    semvec = semvec_from_scores(0.7, 0.2, 0.9, 0.8)
    payload = semvec.to_payload()
    assert isinstance(payload, SemVecPayload)
    assert payload.novelty == pytest.approx(0.7)
    assert payload.conf == pytest.approx(0.8)
    # SemVecPayload is frozen and strict: a bad value is refused by pydantic, which
    # is the point of emitting the bus's model rather than a local one.
    with pytest.raises(Exception):
        SemVecPayload(novelty=1.5, relevance=0.2, safety=0.3, conf=0.5)


def test_envelope_lands_on_the_jev_out_edge():
    semvec = semvec_from_scores(0.6, 0.6, 0.9, 0.7)
    envelope = semvec.to_envelope(id="e-1", ts=1.0, epoch=0)
    assert envelope.kind is Kind.SEMVEC
    assert envelope.src is Node.JEV
    assert envelope.dst is Node.ODE
    assert envelope.tag is GuardTag.DERIVED
    assert isinstance(envelope.payload, SemVecPayload)


def test_semvec_rejects_out_of_range_values_and_conf_at_the_bounds():
    with pytest.raises(ValueError):
        semvec_from_scores(1.4, 0.2, 0.3, 0.5)
    # A conf of exactly 0/1 would violate SemVecPayload's (0, 1) bound, so it is
    # clamped into the open interval rather than allowed to reach the bus.
    assert semvec_from_scores(0.2, 0.2, 0.3, 0.0).conf > 0.0
    assert semvec_from_scores(0.2, 0.2, 0.3, 1.0).conf < 1.0


def test_the_embedder_seam_accepts_a_replacement():
    """The real DMN embedder is a drop-in: same call shape, same dim attribute."""

    class ConstantEmbedder:
        dim = FEATURE_DIM

        def __call__(self, payload):
            vector = torch.zeros(self.dim, dtype=torch.float64)
            vector[0] = 1.0
            return vector

    judge = Judge(FEATURE_DIM, embedder=ConstantEmbedder())
    first = judge.score_payload("anything")
    second = judge.score_payload("something else entirely")
    assert first.values() == second.values(), "the replacement embedder was bypassed"

    with pytest.raises(ValueError):
        Judge(FEATURE_DIM, embedder=HashEmbedder(16))
