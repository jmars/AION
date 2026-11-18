"""The salience head: the rigid map's stand-in, trained instead of hand-set.

``aion.interface.thalamus`` hand-sets ``salience = clip01(class + 0.25*novelty +
0.20*urgency)``. This module is the same decision, learned: a small seeded MLP over
an event's embedding and four scalars, calibrated with Venn-Abers -- the shape
``aion.judge`` ships for the Jev head, on one output instead of three.

Three decisions this file keeps, and they are the reason it is a separate module
from the interface it plugs into:

1. **THE INPUT SURFACE IS THE LAW'S BOUNDARY.** The head scores
   :data:`FEATURES` -- ``(embed, class, urgency, arousal, age_in_queue)`` -- and
   nothing else. The vital marker, the sleep mask, the quarantine verdict and the
   channel table are not features and not outputs: :data:`UNREACHABLE` names them,
   :data:`CLASS_ORDER` omits ``VITAL`` (it is a MARKER, never a class of a
   submitted event), and :meth:`SalienceHead.features` raises on it. The interface
   computes a vital event's salience as 1.0 **before** consulting any head, so the
   top-salience promise is not a number this object can move.
2. **IT IS THE SAME SEAM.** A head is duck-typed by the interface: one method,
   ``salience(cls=, embed=, urgency=, arousal=, age=)``. The rigid formula needs no
   adapter and no flag: ``Thalamus(scorer=None)`` is the shipped behaviour, byte for
   byte. The real embedder swaps in on both sides by one argument, because the head
   is handed the SAME vector the interface already computed for novelty.
3. **DETERMINISM IS A CONSTRUCTION PROPERTY.** Weights come from a local generator
   inside ``fork_rng`` (constructing a head must not move anyone else's seeded
   stream), training is full-batch Adam over a fixed order, and
   :func:`head_fingerprint` is what a gate can pin.

The calibration is Venn-Abers, reused from :mod:`aion.judge.calibration` rather
than re-implemented: a one-output head is the three-output calibrator with one
machine. What it buys is the interval -- on the corpus's deliberately ambiguous
rows (the same text labelled both ways, because a repeat's salience depends on
what is already queued, which the head cannot see) the calibrated read widens
instead of pretending to a number.
"""

from __future__ import annotations

import hashlib
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn

from ..interface.thalamus import EventClass, clip01
from ..memory.search import EMBED_DIM

__all__ = [
    "CLASS_ORDER",
    "FEATURES",
    "HEAD_HIDDEN",
    "HEAD_SEED",
    "MEMO_LIMIT",
    "SCALARS",
    "UNREACHABLE",
    "SalienceHead",
    "head_fingerprint",
]

#: The head's input surface, in the order it is laid out. This tuple is the
#: boundary ``tests/thalamus`` asserts: nothing about the vital marker, the sleep
#: mask, the quarantine verdict or the channel table is in it.
FEATURES = ("embed", "class", "urgency", "arousal", "age_in_queue")

#: The scalar features (everything after the embedding block).
SCALARS = ("urgency", "arousal", "age_in_queue")

#: The classes the head may score. ``VITAL`` is absent BY CONSTRUCTION: it is a
#: marker on an EXTERNAL/HOST event, the interface refuses it as a class, and its
#: salience is 1.0 before a head is consulted.
CLASS_ORDER: tuple[EventClass, ...] = (
    EventClass.EXTERNAL,
    EventClass.TIMER,
    EventClass.ALARM,
    EventClass.HOST,
)

#: What the head is structurally unable to see or move. Named so the claim can be
#: asserted instead of asserted-about: each of these is a value the interface owns.
UNREACHABLE = ("vital", "sleep_mask", "quarantine", "channel", "tau_ms")

HEAD_HIDDEN = 32
HEAD_SEED = 20_261_119

#: How many distinct reads the head remembers. ``score`` is a PURE function of its
#: input, and the gate trains dozens of sessions over one corpus, so the calibrated
#: read (a Venn-Abers query, ~3 ms) is computed once per distinct input instead of
#: once per submission. 4 x the corpus fits; a full table is cleared, not grown.
MEMO_LIMIT = 4096


def _seeded_net(feature_dim: int, hidden: int, seed: int) -> nn.Sequential:
    """The Judge's construction: two layers, a local generator, fork_rng."""

    generator = torch.Generator().manual_seed(int(seed))
    with torch.random.fork_rng(devices=[]):
        net = nn.Sequential(
            nn.Linear(feature_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        ).to(torch.float64)
    with torch.no_grad():
        for linear in (net[0], net[2]):
            bound = 1.0 / (linear.in_features ** 0.5)
            linear.weight.copy_(
                torch.empty_like(linear.weight).uniform_(-bound, bound, generator=generator)
            )
            linear.bias.copy_(
                torch.empty_like(linear.bias).uniform_(-bound, bound, generator=generator)
            )
    return net


class SalienceHead:
    """One sigmoid over ``(embedding, class one-hot, urgency, arousal, age)``.

    ``salience`` is the method the thalamus's seam calls (``SalienceScorer``). It costs one
    ``feature_dim x 32`` and one ``32 x 1`` matmul plus, when a calibrator is
    attached, one Venn-Abers read: the head runs once per event at intake, never
    per tick, so it cannot be the reason a tick overruns.
    """

    def __init__(
        self,
        *,
        embed_dim: int = EMBED_DIM,
        hidden: int = HEAD_HIDDEN,
        seed: int = HEAD_SEED,
        classes: Sequence[EventClass] = CLASS_ORDER,
    ) -> None:
        if embed_dim <= 0:
            raise ValueError(f"embed_dim must be positive, got {embed_dim}")
        if EventClass.VITAL in classes:
            raise ValueError(
                "VITAL is a marker, not a scored class: a vital event's salience is "
                "1.0 by construction in aion.interface.thalamus, never a head output"
            )
        self.embed_dim = int(embed_dim)
        self.hidden = int(hidden)
        self.seed = int(seed)
        self.classes = tuple(classes)
        self.feature_dim = self.embed_dim + len(self.classes) + len(SCALARS)
        self.net = _seeded_net(self.feature_dim, self.hidden, self.seed)
        self.calibrator: Any = None
        self._memo: dict[Any, float] = {}

    # -- features ----------------------------------------------------------- #

    def feature_matrix(
        self,
        embeds: Sequence[Sequence[float]],
        classes: Sequence[EventClass],
        urgency: Sequence[float],
        arousal: Sequence[float],
        age: Sequence[float],
    ) -> torch.Tensor:
        """The (n, feature_dim) input matrix. Layout: ``FEATURES``, in order."""

        n = len(classes)
        for name, column in (
            ("embeds", embeds),
            ("urgency", urgency),
            ("arousal", arousal),
            ("age", age),
        ):
            if len(column) != n:
                raise ValueError(f"{name} has {len(column)} rows, classes has {n}")
        out = np.zeros((n, self.feature_dim), dtype=np.float64)
        for row in range(n):
            embed = np.asarray(embeds[row], dtype=np.float64).reshape(-1)
            if embed.shape[0] != self.embed_dim:
                raise ValueError(
                    f"an event embedding is {self.embed_dim}-dimensional, got {embed.shape[0]}"
                )
            out[row, : self.embed_dim] = embed
            offset = self.embed_dim
            cls = EventClass(classes[row])
            if cls not in self.classes:
                raise ValueError(
                    f"{cls.value} is not a scored class ({[c.value for c in self.classes]}): "
                    f"the vital marker is 1.0 by construction, never a head output"
                )
            out[row, offset + self.classes.index(cls)] = 1.0
            offset += len(self.classes)
            out[row, offset] = clip01(float(urgency[row]))
            out[row, offset + 1] = clip01(float(arousal[row]))
            out[row, offset + 2] = max(0.0, float(age[row]))
        return torch.from_numpy(out)

    def features(
        self,
        *,
        embed: Sequence[float],
        cls: EventClass,
        urgency: float,
        arousal: float,
        age: float = 0.0,
    ) -> torch.Tensor:
        """ONE event's feature vector (the shape ``score`` consumes)."""

        return self.feature_matrix([embed], [cls], [urgency], [arousal], [age])[0]

    # -- the head ----------------------------------------------------------- #

    def logits(self, features: Any) -> torch.Tensor:
        tensor = features if isinstance(features, torch.Tensor) else torch.as_tensor(features)
        tensor = tensor.to(torch.float64)
        if tensor.shape[-1] != self.feature_dim:
            raise ValueError(
                f"features must have last dim {self.feature_dim}, got {tuple(tensor.shape)}"
            )
        return self.net(tensor)

    def raw_probs(self, features: Any) -> np.ndarray:
        """The UNCALIBRATED probability, shape ``(n, 1)`` (for the ECE comparison)."""

        with torch.no_grad():
            return torch.sigmoid(self.logits(features)).numpy()

    def attach_calibrator(self, calibrator: Any) -> "SalienceHead":
        self.calibrator = calibrator
        self._memo.clear()
        return self

    def salience(
        self,
        *,
        embed: Sequence[float],
        cls: EventClass,
        urgency: float,
        arousal: float,
        age: float = 0.0,
    ) -> float:
        """The calibrated salience in [0, 1] -- the one number the interface reads."""

        key = (
            EventClass(cls),
            round(float(urgency), 9),
            round(float(arousal), 9),
            round(float(age), 9),
            hashlib.blake2b(
                np.asarray(embed, dtype=np.float64).tobytes(), digest_size=8
            ).digest(),
        )
        cached = self._memo.get(key)
        if cached is not None:
            return cached
        vector = self.features(embed=embed, cls=cls, urgency=urgency, arousal=arousal, age=age)
        with torch.no_grad():
            raw = float(torch.sigmoid(self.net(vector)).reshape(-1)[0])
        if self.calibrator is not None:
            raw = float(self.calibrator.calibrate(np.array([[raw]], dtype=float)).points[0, 0])
        value = round(clip01(raw), 9)
        if len(self._memo) >= MEMO_LIMIT:
            self._memo.clear()
        self._memo[key] = value
        return value

    # -- training ----------------------------------------------------------- #

    def fit(
        self,
        features: torch.Tensor,
        labels: Sequence[float] | np.ndarray,
        *,
        steps: int = 300,
        lr: float = 0.05,
    ) -> dict[str, Any]:
        """Full-batch BCE over the binary labels; deterministic, no shuffling."""

        self._memo.clear()
        optimiser = torch.optim.Adam(self.net.parameters(), lr=lr)
        loss_fn = nn.BCEWithLogitsLoss()
        x = features.to(torch.float64)
        y = torch.as_tensor(np.asarray(labels, dtype=np.float64).reshape(-1, 1))
        losses: list[float] = []
        for _ in range(int(steps)):
            optimiser.zero_grad()
            loss = loss_fn(self.net(x), y)
            loss.backward()
            optimiser.step()
            losses.append(float(loss.detach()))
        return {"steps": int(steps), "final_loss": losses[-1] if losses else float("nan")}


def head_fingerprint(head: SalienceHead) -> str:
    """A short digest of the head's weights: what a gate pins for determinism."""

    digest = hashlib.blake2b(digest_size=8)
    for name, tensor in sorted(head.net.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().contiguous().numpy().tobytes())
    return digest.hexdigest()
