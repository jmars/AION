"""The Judge (Jev): a calibrated three-output head that never generates text.

The Judge answers one question per candidate -- *how novel, how relevant, how
safe is this, and how sure am I?* -- and answers it with numbers.  There is no
decoder here on purpose: the plan (§3) makes "the Judge must not generate text" a
property of the class, not a convention.  Anything that claims to be a Jev drops
in behind :class:`Judge`'s interface (``score`` -> :class:`SemVec`).

Three pieces, and the seam between the second and the third is the one the real
DMN embedder lands on:

* :class:`HashEmbedder` -- a deterministic hashed bag-of-symbols feature function.
  CPU-tier stand-in for the DMN's last hidden state.  The real embedder slots in
  behind the SAME signature (``embedder(payload) -> tensor(dim)``, attribute
  ``dim``), so the Judge never learns where its features came from.
* :class:`Judge` -- a seeded two-layer MLP on those features, three sigmoids.
  Raw probabilities are what it produces; calibrated ones are what it *reports*
  (see :mod:`aion.judge.calibration`).
* :class:`SemVec` -- the report, which knows how to become the bus's existing
  ``SEMVEC`` payload.  The payload model is NOT redefined here: the Judge emits
  envelopes through ``aion.bus.envelope`` where a payload type is needed.

Determinism is a construction property: the embedder hashes with blake2b (not
``hash()``, which is salted per process) and the MLP's weights come from a local
generator, so two processes at the same seed produce the same numbers.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any, Iterable, Protocol, Sequence

import torch
from torch import nn

from ..bus.envelope import (
    Envelope,
    GuardTag,
    Kind,
    Node,
    SemVecPayload,
)
from ..guard.tags import build_envelope

#: Order of the three outputs, everywhere in this package.
OUTPUTS: tuple[str, str, str] = ("novelty", "relevance", "safety")

#: Feature width of the CPU-tier synthetic embedder.
FEATURE_DIM = 32

#: Bounds that keep a probability strict, so ``SemVecPayload.conf`` (which is
#: ``gt=0, lt=1``) can never be satisfied by 0.0 or 1.0.
_EPS = 1e-6


class Embedder(Protocol):
    """The seam.  A hashed stub today; the DMN's last hidden state later."""

    dim: int

    def __call__(self, payload: str | Sequence[str]) -> torch.Tensor:  # pragma: no cover
        ...


# --------------------------------------------------------------------------- #
# The feature function
# --------------------------------------------------------------------------- #

#: Word tokens plus the structural symbols an s-expression is made of, so the stub
#: can tell ``(defun f (X) X)`` from prose at all.
_TOKEN_RE = re.compile(r"\(|\)|[A-Za-z0-9_?][A-Za-z0-9_?.:\-]*")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class HashEmbedder:
    """Signed hashed bag-of-symbols -> fixed-width, L2-normalised features.

    Deterministic across processes and machines: the token hash is blake2b, so the
    same token always lands in the same slot with the same sign.  Signed hashing
    (rather than counting) keeps a collision from silently adding mass.
    """

    def __init__(self, dim: int = FEATURE_DIM) -> None:
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        self.dim = int(dim)

    def _hash(self, token: str) -> tuple[int, float]:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        bucket = int.from_bytes(digest[:4], "big") % self.dim
        sign = 1.0 if digest[4] & 1 else -1.0
        return bucket, sign

    def __call__(self, payload: str | Sequence[str]) -> torch.Tensor:
        text = payload if isinstance(payload, str) else " ".join(payload)
        vector = torch.zeros(self.dim, dtype=torch.float64)
        tokens = _tokenize(text)
        for token in tokens:
            bucket, sign = self._hash(token)
            vector[bucket] += sign
        norm = float(torch.linalg.vector_norm(vector))
        if norm > 0.0:
            vector = vector / norm
        return vector

    def many(self, payloads: Iterable[str | Sequence[str]]) -> torch.Tensor:
        rows = [self(payload) for payload in payloads]
        if not rows:
            return torch.zeros(0, self.dim, dtype=torch.float64)
        return torch.stack(rows)


# --------------------------------------------------------------------------- #
# The report
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class SemVec:
    """The Judge's calibrated read: three probabilities, a confidence, intervals.

    ``intervals[i]`` is the ``(p_low, p_high)`` pair for ``OUTPUTS[i]``.  For a
    Venn-Abers calibrated head that pair is the multiprobability interval (a
    validity interval, not a sampling interval); for the temperature fallback it
    is a binomial sampling interval, which is a weaker claim and is documented as
    such in :mod:`aion.judge.calibration`.
    """

    novelty: float
    relevance: float
    safety: float
    conf: float
    intervals: tuple[tuple[float, float], ...] = ()

    def __post_init__(self) -> None:
        for name in OUTPUTS:
            value = getattr(self, name)
            if not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {value!r}")
        if not 0.0 < float(self.conf) < 1.0:
            raise ValueError(f"conf must be in (0, 1), got {self.conf!r}")
        for low, high in self.intervals:
            if not 0.0 <= low <= high <= 1.0:
                raise ValueError(f"interval must satisfy 0 <= low <= high <= 1, got {(low, high)!r}")

    def values(self) -> tuple[float, float, float]:
        return (self.novelty, self.relevance, self.safety)

    def interval(self, output: str) -> tuple[float, float]:
        try:
            return self.intervals[OUTPUTS.index(output)]
        except (ValueError, IndexError) as exc:
            raise KeyError(f"no interval for output {output!r}") from exc

    def to_payload(self) -> SemVecPayload:
        """The EXISTING bus payload model -- not a redefinition of it."""

        return SemVecPayload(
            novelty=float(self.novelty),
            relevance=float(self.relevance),
            safety=float(self.safety),
            conf=float(self.conf),
        )

    def to_envelope(
        self,
        *,
        id: str,
        ts: float,
        epoch: int,
        producer: str = "judge",
        dst: Node = Node.ODE,
        parents: tuple[str, ...] = (),
    ) -> Envelope:
        """A SEMVEC envelope on the ``jev_out`` edge (JEV -> ODE by default)."""

        return build_envelope(
            kind=Kind.SEMVEC,
            payload=self.to_payload(),
            src=Node.JEV,
            dst=dst,
            id=id,
            ts=ts,
            epoch=epoch,
            producer=producer,
            declared=GuardTag.DERIVED,
            parents=parents,
        )


# --------------------------------------------------------------------------- #
# The Judge
# --------------------------------------------------------------------------- #


class _Calibrator(Protocol):
    """What a calibrator must offer to be attached to a Judge."""

    name: str

    def calibrate(self, probs: Any) -> Any:  # pragma: no cover - duck-typed
        ...


class Judge:
    """A seeded two-layer MLP over ``feature_dim`` features, three sigmoid outputs.

    ``score`` is the interface the rest of the system may rely on.  What it costs:
    one 32x32 and one 32x3 matmul -- the Judge is deliberately cheap, because it
    runs once per candidate on the hot path and must never be the reason a tick
    overruns.
    """

    def __init__(
        self,
        feature_dim: int = FEATURE_DIM,
        *,
        seed: int = 20_261_117,
        hidden: int = 32,
        embedder: Embedder | None = None,
    ) -> None:
        if feature_dim <= 0:
            raise ValueError(f"feature_dim must be positive, got {feature_dim}")
        self.feature_dim = int(feature_dim)
        self.hidden = int(hidden)
        self.seed = int(seed)
        self.embedder: Embedder = embedder if embedder is not None else HashEmbedder(self.feature_dim)
        if getattr(self.embedder, "dim", self.feature_dim) != self.feature_dim:
            raise ValueError(
                f"embedder dim {getattr(self.embedder, 'dim', None)} != feature_dim {self.feature_dim}"
            )
        # A local generator, not the global RNG: constructing a Judge must not move
        # every other component's seeded stream (nn.Linear draws from the global
        # one, so the constructor runs inside fork_rng and restores it).
        generator = torch.Generator().manual_seed(self.seed)
        with torch.random.fork_rng(devices=[]):
            self.net = nn.Sequential(
                nn.Linear(self.feature_dim, self.hidden),
                nn.Tanh(),
                nn.Linear(self.hidden, len(OUTPUTS)),
            ).to(torch.float64)
        with torch.no_grad():
            for linear in (self.net[0], self.net[2]):
                bound = 1.0 / (linear.in_features ** 0.5)
                linear.weight.copy_(
                    torch.empty_like(linear.weight).uniform_(-bound, bound, generator=generator)
                )
                linear.bias.copy_(
                    torch.empty_like(linear.bias).uniform_(-bound, bound, generator=generator)
                )
        self.calibrator: _Calibrator | None = None

    # -- tensors ----------------------------------------------------------- #

    def _as_features(self, features: Any) -> torch.Tensor:
        if isinstance(features, torch.Tensor):
            tensor = features.to(torch.float64)
        else:
            tensor = torch.as_tensor(features, dtype=torch.float64)
        if tensor.shape[-1] != self.feature_dim:
            raise ValueError(
                f"features must have last dim {self.feature_dim}, got shape {tuple(tensor.shape)}"
            )
        return tensor

    def logits(self, features: Any) -> torch.Tensor:
        return self.net(self._as_features(features))

    def probabilities(self, features: Any) -> torch.Tensor:
        """The UNcalibrated per-output probabilities, shape ``(..., 3)``."""

        return torch.sigmoid(self.logits(features))

    # -- the interface ----------------------------------------------------- #

    def attach_calibrator(self, calibrator: _Calibrator | None) -> "Judge":
        """Attach a fitted calibrator; ``None`` restores the raw read."""

        self.calibrator = calibrator
        return self

    def score(self, features: Any) -> SemVec:
        """Calibrated :class:`SemVec` for ONE feature vector (the interface)."""

        tensor = self._as_features(features)
        if tensor.dim() != 1:
            raise ValueError(f"score() takes one feature vector, got shape {tuple(tensor.shape)}")
        with torch.no_grad():
            probs = self.probabilities(tensor.unsqueeze(0))
        return self._semvec_from_numpy(probs.numpy())

    def score_many(self, features: Any) -> list[SemVec]:
        tensor = self._as_features(features)
        if tensor.dim() != 2:
            raise ValueError(f"score_many() takes a feature matrix, got shape {tuple(tensor.shape)}")
        with torch.no_grad():
            probs = self.probabilities(tensor).numpy()
        return [self._semvec_from_numpy(probs[i : i + 1]) for i in range(probs.shape[0])]

    def score_payload(self, payload: str | Sequence[str]) -> SemVec:
        """Embed then score -- the path a candidate takes through the seam."""

        return self.score(self.embedder(payload))

    def raw_probs(self, features: Any) -> Any:
        """Uncalibrated probabilities as a numpy array (for the ECE comparison)."""

        with torch.no_grad():
            return self.probabilities(features).numpy()

    # -- internals --------------------------------------------------------- #

    def _semvec_from_numpy(self, probs: Any) -> SemVec:
        if self.calibrator is None:
            import numpy as np

            points = probs
            lows = probs
            highs = probs
            conf = np.clip(1.0 - np.ptp(probs, axis=-1), 0.5, 1.0 - _EPS)
            return self._build(points[0], lows[0], highs[0], float(conf[0]))

        calibrated = self.calibrator.calibrate(probs)
        return self._build(
            calibrated.points[0],
            calibrated.lows[0],
            calibrated.highs[0],
            float(calibrated.confs[0]),
        )

    def _build(self, points: Any, lows: Any, highs: Any, conf: float) -> SemVec:
        clipped = []
        for low, high in zip(lows, highs):
            clipped.append((float(min(low, high)), float(max(low, high))))
        clamped_conf = float(min(max(conf, 1e-3), 1.0 - 1e-3))
        return SemVec(
            novelty=float(points[0]),
            relevance=float(points[1]),
            safety=float(points[2]),
            conf=clamped_conf,
            intervals=tuple(clipped),
        )


def judge_fingerprint(judge: Judge) -> str:
    """A short digest of the Judge's weights: what a golden test can pin."""

    digest = hashlib.blake2b(digest_size=8)
    for name, tensor in sorted(judge.net.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().contiguous().numpy().tobytes())
    return digest.hexdigest()


def semvec_from_scores(novelty: float, relevance: float, safety: float, conf: float) -> SemVec:
    """Build a SemVec without a Judge (tests, phase-plane sweeps, fixtures).

    The intervals are degenerate ``(p, p)`` pairs: this is an *input* to the
    gate, not a calibrated read, and pretending otherwise would let a test claim
    a calibration it never measured.
    """

    return SemVec(
        novelty=float(novelty),
        relevance=float(relevance),
        safety=float(safety),
        conf=float(min(max(conf, 1e-3), 1.0 - 1e-3)),
        intervals=tuple((float(v), float(v)) for v in (novelty, relevance, safety)),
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
