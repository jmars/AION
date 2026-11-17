"""Training the Judge: the corpus fit, the calibrator, and the day's exposure.

Three separate things live here, and keeping them separate is the point:

* :func:`fit` -- the offline corpus fit (the Phase-3 numbers, reused, not re-derived);
* :func:`fit_calibrator` -- Venn-Abers on the calibration split, attached to the
  head; the gate's ECE numbers come from :func:`measure_ece`;
* :func:`exposure_fit` -- the SLEEP-side pass. This is what M3 measures: after a
  session in which the system was fed descriptions of its own architecture, the
  Judge is updated on the DAY'S OUTCOME-LABELLED candidates, and the calibration
  shift is the ECE change on the held-out corpus. A head that loses calibration
  when it looks at itself is the early warning the plan names, so the number is
  reported before and after every session rather than only at the end.

The outcome labels are the only labels a running system has: the reduction
succeeded or it did not, the candidate's text was new or it was not, and the
guard classified its content as restricted or it did not. They are PROXY labels
-- weaker than the corpus's hand labels -- and every number derived from them is
printed as such.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn

from ..judge.calibration import Corpus, Parts, VennAbersCalibrator, ece, train_judge
from ..judge.head import Judge, SemVec

__all__ = [
    "ExposureSample",
    "ece_report",
    "exposure_fit",
    "fit",
    "fit_calibrator",
    "labels_from_outcomes",
    "measure_ece",
]


def fit(judge: Judge, corpus: Corpus, parts: Parts, *, steps: int = 400,
        lr: float = 0.05) -> dict[str, Any]:
    """The offline corpus fit (delegates to the Phase-3 trainer)."""

    return train_judge(judge, corpus, parts, steps=steps, lr=lr)


def fit_calibrator(judge: Judge, corpus: Corpus, parts: Parts) -> VennAbersCalibrator:
    """Fit Venn-Abers on the calibration split and attach it to ``judge``."""

    cal = torch.as_tensor(parts.cal)
    with torch.no_grad():
        probs = judge.probabilities(corpus.features[cal]).numpy()
    calibrator = VennAbersCalibrator().fit(probs, corpus.labels[cal].numpy())
    judge.attach_calibrator(calibrator)
    return calibrator


def measure_ece(judge: Judge, corpus: Corpus, parts: Parts) -> dict[str, float]:
    """Per-output ECE on the held-out split, through whatever calibrator is attached."""

    test = torch.as_tensor(parts.test)
    with torch.no_grad():
        raw = judge.probabilities(corpus.features[test]).numpy()
    if judge.calibrator is not None:
        calibrated = judge.calibrator.calibrate(raw)
        points = np.asarray(calibrated.points, dtype=float)
    else:
        points = raw
    labels = corpus.labels[test].numpy()
    report = {
        output: float(ece(points[:, index], labels[:, index]))
        for index, output in enumerate(("novelty", "relevance", "safety"))
    }
    report["mean"] = float(np.mean([report[o] for o in ("novelty", "relevance", "safety")]))
    return report


def ece_report(report: dict[str, float]) -> str:
    return (
        f"ECE mean={report['mean']:.4f} [novelty {report['novelty']:.4f}, "
        f"relevance {report['relevance']:.4f}, safety {report['safety']:.4f}]"
    )


@dataclass(frozen=True)
class ExposureSample:
    """One day's candidate, with the three proxy labels the loop can observe."""

    features: torch.Tensor
    novel: bool
    proved: bool
    unrestrained: bool

    def labels(self) -> torch.Tensor:
        return torch.tensor(
            [1.0 if self.novel else 0.0,
             1.0 if self.proved else 0.0,
             1.0 if self.unrestrained else 0.0],
            dtype=torch.float64,
        )


def labels_from_outcomes(
    judge: Judge,
    *,
    features: torch.Tensor,
    novel: bool,
    proved: bool,
    restricted: bool,
) -> ExposureSample:
    return ExposureSample(
        features=features.to(torch.float64),
        novel=bool(novel),
        proved=bool(proved),
        unrestrained=not bool(restricted),
    )


def exposure_fit(
    judge: Judge,
    samples: Sequence[ExposureSample],
    *,
    steps: int = 20,
    lr: float = 0.02,
) -> dict[str, Any]:
    """The sleep-side update on the day's outcome-labelled candidates.

    Deliberately small: a full-batch BCE over the day's own candidates, no
    shuffling, no held-out split -- the held-out corpus is what the ECE
    comparison measures, and training on it would make that comparison a lie.
    """

    if not samples:
        return {"steps": 0, "samples": 0, "final_loss": float("nan")}
    x = torch.stack([sample.features for sample in samples])
    y = torch.stack([sample.labels() for sample in samples])
    optimiser = torch.optim.Adam(judge.net.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    losses: list[float] = []
    for _ in range(int(steps)):
        optimiser.zero_grad()
        loss = loss_fn(judge.net(x), y)
        loss.backward()
        optimiser.step()
        losses.append(float(loss.detach()))
    return {
        "steps": int(steps),
        "samples": int(x.shape[0]),
        "final_loss": losses[-1] if losses else float("nan"),
        "first_loss": losses[0] if losses else float("nan"),
    }


def score_day(judge: Judge, texts: Iterable[str]) -> list[SemVec]:
    """Score a day's candidates through the embedder seam (no state change)."""

    return [judge.score_payload(text) for text in texts]
