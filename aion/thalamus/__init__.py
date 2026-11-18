"""The LEARNED thalamus: the salience head and the discrete choices, trained.

This package is the trainable half of ``aion.interface.thalamus`` -- the rigid
relay, its queue and its arousal read stay there and stay the shipped default.
Nothing in ``aion.interface`` imports this package: the seam is duck-typed, so the
default path drags in neither torch nor a policy.

* :mod:`aion.thalamus.head` -- the salience head (a seeded MLP over an event's
  embedding, its class, urgency, arousal and queue age, Venn-Abers calibrated) and
  the declared boundary of its input surface: the vital marker, the sleep mask, the
  quarantine verdict and the channel table are not features, not outputs, and the
  interface computes a vital event's 1.0 before any head is consulted.
* :mod:`aion.thalamus.train` -- the labeled corpus, the trainer, REINFORCE over the
  three discrete choices on ``-windowed F``, the trained-vs-rigid comparison and the
  P23 guard at attention grain.

The gate (``tests/thalamus/gate.py`` section 9) trains a policy IN-GATE and asserts
every property the rigid gate asserts of the trained one, because a checkpoint on
disk proves that a policy was trained once, not that training is survivable.
"""

from .head import (
    CLASS_ORDER,
    FEATURES,
    HEAD_HIDDEN,
    HEAD_SEED,
    SCALARS,
    UNREACHABLE,
    SalienceHead,
    head_fingerprint,
)
from .train import (
    AROUSAL_LEVELS,
    AROUSAL_SWEEP,
    CHOICES,
    COLLAPSE,
    DIVERSITY_WINDOW,
    DRAIN_OPTIONS,
    EPISODES_PER_BUCKET,
    LABELED_PATH,
    PROBE_DEADLINE,
    PROBE_TICKS,
    GuardVerdict,
    HeadTraining,
    LabeledRow,
    MonocultureScorer,
    ProbeSummary,
    Softmax,
    ThalamusPolicy,
    Training,
    bucket_of,
    load_labeled,
    p23_guard,
    probe,
    train_head,
    train_policy,
    train_thalamus,
)

__all__ = [
    "AROUSAL_LEVELS",
    "AROUSAL_SWEEP",
    "CHOICES",
    "CLASS_ORDER",
    "COLLAPSE",
    "DIVERSITY_WINDOW",
    "DRAIN_OPTIONS",
    "EPISODES_PER_BUCKET",
    "FEATURES",
    "GuardVerdict",
    "HEAD_HIDDEN",
    "HEAD_SEED",
    "HeadTraining",
    "LABELED_PATH",
    "LabeledRow",
    "MonocultureScorer",
    "PROBE_DEADLINE",
    "PROBE_TICKS",
    "ProbeSummary",
    "SCALARS",
    "Softmax",
    "ThalamusPolicy",
    "Training",
    "UNREACHABLE",
    "SalienceHead",
    "bucket_of",
    "head_fingerprint",
    "load_labeled",
    "p23_guard",
    "probe",
    "train_head",
    "train_policy",
    "train_thalamus",
]
