"""Calibration: the corpus, the split, both calibrators, and the ECE metric itself.

The metric gets tested first.  An ECE implementation that cannot detect a
miscalibrated predictor would make every later number meaningless, so
:func:`test_ece_sees_miscalibration` feeds it a deliberately over-confident
predictor and asserts a large gap.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from aion.judge import calibration as cal
from aion.judge.head import OUTPUTS, HashEmbedder, Judge


def test_corpus_is_big_enough_and_labelled():
    corpus = cal.load_corpus()
    assert len(corpus) >= cal.MIN_EXAMPLES
    assert corpus.features.shape == (len(corpus), HashEmbedder().dim)
    assert corpus.labels.shape == (len(corpus), len(OUTPUTS))
    for k, output in enumerate(OUTPUTS):
        positives = float(corpus.labels[:, k].mean())
        # No output may be degenerate: a constant target measures nothing.
        assert 0.02 < positives < 0.98, f"{output} positives {positives:.3f}"
    assert set(corpus.families) == {"prose", "task", "code", "external", "guard", "param"}


def test_corpus_reproduces_byte_for_byte():
    """The gate measures a committed artefact, not a fresh draw."""

    first = cal.load_corpus().texts
    second = cal.load_corpus().texts
    assert first == second
    assert len(set(first)) == len(first), "a duplicated text would leak across the split"


def test_split_is_disjoint_and_complete():
    parts = cal.split(1000, seed=3)
    everything = np.concatenate([parts.train, parts.cal, parts.test])
    assert len(everything) == len(set(everything.tolist())) == 1000
    assert set(everything.tolist()) == set(range(1000))
    assert len(parts.train) >= 300 and len(parts.cal) >= 300 and len(parts.test) >= 300


def test_ece_sees_miscalibration_and_is_near_zero_when_calibrated():
    rng = np.random.default_rng(0)
    confidence = rng.uniform(0.0, 1.0, size=20_000)
    # `confidence` is the honest rate, so its own ECE must be small...
    labels = (rng.uniform(0.0, 1.0, size=20_000) < confidence).astype(float)
    assert cal.ece(confidence, labels) < 0.02
    # ...and a predictor that pushes the SAME beliefs away from 0.5 must be caught.
    over = np.clip(0.5 + (confidence - 0.5) * 2.0, 1e-6, 1 - 1e-6)
    assert cal.ece(over, labels) > 0.05
    # And the pathological case: nothing but confident wrongness.
    wrong = np.full(5_000, 0.99)
    assert cal.ece(wrong, np.zeros(5_000)) > 0.9


def test_reliability_table_counts_sum_to_n():
    probs = np.linspace(0.01, 0.99, 300)
    labels = (probs > 0.5).astype(float)
    table = cal.reliability_table(probs, labels)
    assert len(table) == 15
    assert sum(row["count"] for row in table) == 300


def test_both_calibrators_are_measured_and_venn_abers_ships(bundle):
    assert bundle.va.name == "venn-abers"
    assert bundle.temp.name == "temperature"
    assert bundle.raw.name == "uncalibrated"

    shipped, reason = bundle.shipped()
    assert shipped == "venn-abers", reason

    # The bound the gate asserts, per output: an average is not good enough when
    # one output can be badly miscalibrated and hide behind two good ones.
    for output, value in bundle.va.ece_per_output.items():
        assert value <= cal.ECE_BOUND, f"{output} ECE {value:.4f} over {cal.ECE_BOUND}"
    assert bundle.va.ece_mean <= bundle.raw.ece_mean, "calibration made it worse"

    # Both numbers are recorded, shipped or not: the fallback is a measured
    # alternative, not an untested story.
    assert 0.0 <= bundle.temp.ece_mean <= 1.0
    assert bundle.raw.mean_width == 0.0
    assert bundle.va.mean_width > 0.0
    assert bundle.va.n == len(bundle.parts.test)


def test_the_attached_calibrator_is_the_shipped_one(bundle):
    """The Judge must use the calibrator whose ECE the gate asserts.

    A build that attaches the *lower-ECE* calibrator while ``shipped()`` reports the
    preferred one would let the gate quote a number the system does not use.
    """

    shipped, reason = bundle.shipped()
    attached = bundle.judge.calibrator
    assert attached is not None
    assert attached.name == shipped, f"attached {attached.name}, shipped {shipped} ({reason})"


def test_venn_abers_interval_contains_its_point_estimate(bundle):
    with torch.no_grad():
        probs = bundle.judge.probabilities(bundle.corpus.features[torch.as_tensor(bundle.parts.test)])
    calibrated = bundle.venn_abers.calibrate(probs.numpy())
    assert np.all(calibrated.lows <= calibrated.points + 1e-9)
    assert np.all(calibrated.points <= calibrated.highs + 1e-9)
    assert np.all(calibrated.confs > 0.0) and np.all(calibrated.confs < 1.0)
    # A validity interval is not decoration: it must have width.
    assert float(np.mean(calibrated.highs - calibrated.lows)) > 0.0


def test_temperature_is_a_monotone_rescale():
    rng = np.random.default_rng(1)
    probs = rng.uniform(0.05, 0.95, size=(400, 3))
    labels = (rng.uniform(0.0, 1.0, size=(400, 3)) < probs).astype(float)
    scaler = cal.TemperatureCalibrator().fit(probs, labels)
    calibrated = scaler.calibrate(probs)
    assert scaler.temperature is not None
    assert np.all(scaler.temperature > 0.0)
    order = np.argsort(probs[:, 0])
    assert np.all(np.diff(calibrated.points[order, 0]) >= -1e-12)


def test_attached_calibrator_drives_the_judges_confidence(bundle):
    """The Judge's ``conf`` must come from the calibrator, not from a constant."""

    judge = bundle.judge
    features = bundle.corpus.features[torch.as_tensor(bundle.parts.test[:64])]
    semvecs = judge.score_many(features)
    confs = np.array([semvec.conf for semvec in semvecs])
    assert confs.std() > 0.0, "conf is constant -- the calibrator is not in the path"
    for semvec in semvecs:
        assert 0.0 < semvec.conf < 1.0
        for (low, high), output in zip(semvec.intervals, OUTPUTS):
            assert low <= getattr(semvec, output) + 1e-9
            assert getattr(semvec, output) <= high + 1e-9


def test_judge_training_reduces_the_loss(bundle):
    assert bundle.training["steps"] > 0
    assert np.isfinite(bundle.training["final_loss"])
    assert bundle.training["final_loss"] < bundle.training["losses"][0]


def test_accuracy_is_above_chance_but_below_perfection(bundle):
    """Both bounds matter: a perfect model would make calibration a no-op."""

    assert 0.6 < bundle.va.accuracy < 0.999
    assert bundle.va.accuracy < 1.0
