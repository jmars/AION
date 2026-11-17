"""The Semantic Judge (Jev): a calibrated three-output head that never generates text.

``head`` holds the interface (``Judge.score`` -> ``SemVec``) and the synthetic
feature function the DMN embedder will replace.  ``calibration`` holds the
Venn-Abers primary, the temperature fallback, and the ECE measurement -- it is NOT
imported here, because it imports ``venn_abers``/``sklearn`` and the hot path must
not pay for that at import time.
"""

from .head import (
    FEATURE_DIM,
    OUTPUTS,
    Embedder,
    HashEmbedder,
    Judge,
    SemVec,
    judge_fingerprint,
    semvec_from_scores,
)

__all__ = [
    "FEATURE_DIM",
    "OUTPUTS",
    "Embedder",
    "HashEmbedder",
    "Judge",
    "SemVec",
    "judge_fingerprint",
    "semvec_from_scores",
]
