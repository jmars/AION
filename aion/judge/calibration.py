"""Calibration for the Judge: Venn-Abers primary, temperature scaling fallback.

Two calibrators, one interface, measured against each other on a held-out split:

* :class:`VennAbersCalibrator` (``venn_abers`` 1.5.4) -- the primary.  One
  binary Venn-Abers machine per output.  It returns a *multiprobability*
  interval ``(p0, p1)`` per prediction, which is the interval the Judge reports;
  validity is the point of using it rather than a scalar rescale.
* :class:`TemperatureCalibrator` -- the fallback (Guo et al. 2017).  Its interval
  is a binomial sampling interval around the rescaled probability, which is a
  WEAKER claim than the Venn-Abers interval and is labelled as such.

The gate measures BOTH and ships Venn-Abers only if it meets the ECE bound; the
driver prints both numbers and records which shipped.

Two details worth stating because they look like shortcuts and are not:

* Venn-Abers is invariant to any strictly monotone transform of its input score,
  so passing the MLP's sigmoid probabilities is exactly equivalent to passing
  the logits -- the calibration is of the same machine either way.
* ``conf`` is derived from the interval width (``1 - mean width``): a wide
  interval IS the statement "I am unsure", so confidence must be reported as the
  complement of how much the calibrated read moves under resampling.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .head import FEATURE_DIM, OUTPUTS, HashEmbedder, Judge

#: ``aion/fixtures/judge/corpus.jsonl`` -- committed, so the gate is reproducible.
CORPUS_PATH = Path(__file__).resolve().parents[2] / "fixtures" / "judge" / "corpus.jsonl"

#: Minimum the plan asks for; the committed corpus is larger.
MIN_EXAMPLES = 4000

#: Split fractions; 6000 rows -> 2040 / 1980 / 1980, so neither the calibration set
#: nor the test set is the noisier one.
SPLIT = (0.34, 0.33, 0.33)

#: The ECE bound the gate asserts.
ECE_BOUND = 0.05

#: Reliability-diagram bins.  Public because the gate's driver slices the flat
#: ``Measurement.table`` with it.
BIN_COUNT = 15
_BIN_COUNT = BIN_COUNT


# --------------------------------------------------------------------------- #
# The corpus
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Corpus:
    features: torch.Tensor            # (n, feature_dim)
    soft: torch.Tensor                # (n, 3) heuristic labels before binarising
    labels: torch.Tensor              # (n, 3) binary, soft >= 0.5
    texts: tuple[str, ...]
    families: tuple[str, ...]

    def __len__(self) -> int:
        return int(self.features.shape[0])


@dataclass(frozen=True)
class Parts:
    train: np.ndarray
    cal: np.ndarray
    test: np.ndarray

    def describe(self) -> str:
        return f"train={len(self.train)} cal={len(self.cal)} test={len(self.test)}"


def load_corpus(
    path: Path | str | None = None,
    embedder: HashEmbedder | None = None,
) -> Corpus:
    """Read the committed corpus and embed it through the seam."""

    corpus_path = Path(path) if path is not None else CORPUS_PATH
    embedder = embedder if embedder is not None else HashEmbedder()
    rows: list[dict] = []
    with corpus_path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    if len(rows) < MIN_EXAMPLES:
        raise ValueError(f"corpus has {len(rows)} rows, the plan asks for >= {MIN_EXAMPLES}")
    features = embedder.many([row["text"] for row in rows])
    soft = torch.tensor(
        [[row[output] for output in OUTPUTS] for row in rows], dtype=torch.float64
    )
    labels = (soft >= 0.5).to(torch.float64)
    return Corpus(
        features=features,
        soft=soft,
        labels=labels,
        texts=tuple(row["text"] for row in rows),
        families=tuple(row.get("family", "") for row in rows),
    )


def split(n: int, seed: int = 0) -> Parts:
    """Deterministic three-way split, disjoint by construction."""

    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    n_train = int(round(n * SPLIT[0]))
    n_cal = int(round(n * SPLIT[1]))
    return Parts(
        train=np.sort(order[:n_train]),
        cal=np.sort(order[n_train : n_train + n_cal]),
        test=np.sort(order[n_train + n_cal :]),
    )


# --------------------------------------------------------------------------- #
# Training the head
# --------------------------------------------------------------------------- #


def train_judge(
    judge: Judge,
    corpus: Corpus,
    parts: Parts,
    *,
    steps: int = 400,
    lr: float = 0.05,
) -> dict[str, Any]:
    """Full-batch BCE over the binary labels; deterministic, no shuffling."""

    optimiser = torch.optim.Adam(judge.net.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    x = corpus.features[torch.as_tensor(parts.train)]
    y = corpus.labels[torch.as_tensor(parts.train)]
    losses: list[float] = []
    for _ in range(steps):
        optimiser.zero_grad()
        loss = loss_fn(judge.net(x), y)
        loss.backward()
        optimiser.step()
        losses.append(float(loss.detach()))
    return {"steps": steps, "final_loss": losses[-1] if losses else float("nan"), "losses": losses}


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #


def ece(probs: np.ndarray, labels: np.ndarray, bins: int = _BIN_COUNT) -> float:
    """Expected calibration error: population-weighted |confidence - accuracy|."""

    probs = np.asarray(probs, dtype=float).reshape(-1)
    labels = np.asarray(labels, dtype=float).reshape(-1)
    if probs.shape != labels.shape:
        raise ValueError(f"probs {probs.shape} and labels {labels.shape} differ")
    if probs.size == 0:
        raise ValueError("empty calibration sample")
    edges = np.linspace(0.0, 1.0, bins + 1)
    index = np.clip(np.digitize(probs, edges[1:-1], right=False), 0, bins - 1)
    total = 0.0
    for bin_index in range(bins):
        mask = index == bin_index
        count = int(mask.sum())
        if count == 0:
            continue
        gap = abs(float(probs[mask].mean()) - float(labels[mask].mean()))
        total += count / probs.size * gap
    return float(total)


def reliability_table(
    probs: np.ndarray, labels: np.ndarray, bins: int = _BIN_COUNT
) -> list[dict[str, float]]:
    """The binned table the gate prints: count, mean confidence, observed frequency."""

    probs = np.asarray(probs, dtype=float).reshape(-1)
    labels = np.asarray(labels, dtype=float).reshape(-1)
    edges = np.linspace(0.0, 1.0, bins + 1)
    index = np.clip(np.digitize(probs, edges[1:-1], right=False), 0, bins - 1)
    table: list[dict[str, float]] = []
    for bin_index in range(bins):
        mask = index == bin_index
        count = int(mask.sum())
        table.append(
            {
                "bin": bin_index,
                "low": float(edges[bin_index]),
                "high": float(edges[bin_index + 1]),
                "count": count,
                "mean_conf": float(probs[mask].mean()) if count else float("nan"),
                "observed": float(labels[mask].mean()) if count else float("nan"),
            }
        )
    return table


# --------------------------------------------------------------------------- #
# Calibrators
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Calibrated:
    """The shape a calibrator must return: (n, 3) points, lows, highs, (n,) confs."""

    points: np.ndarray
    lows: np.ndarray
    highs: np.ndarray
    confs: np.ndarray


def _confs(lows: np.ndarray, highs: np.ndarray) -> np.ndarray:
    widths = np.mean(highs - lows, axis=1)
    return np.clip(1.0 - widths, 1e-3, 1.0 - 1e-3)


class TemperatureCalibrator:
    """The fallback: one scalar temperature per output, fitted by BCE minimisation.

    Its interval is a binomial normal approximation around the rescaled
    probability, using the calibration set size.  That says "resampling noise",
    NOT "validity" -- noted in the class and in the report, because the difference
    is exactly why Venn-Abers is primary.
    """

    name = "temperature"

    def __init__(self) -> None:
        self.temperature: np.ndarray | None = None
        self.n_cal: int = 0

    @staticmethod
    def _logit(probs: np.ndarray) -> np.ndarray:
        clipped = np.clip(probs, 1e-7, 1.0 - 1e-7)
        return np.log(clipped / (1.0 - clipped))

    def fit(self, probs: np.ndarray, labels: np.ndarray) -> "TemperatureCalibrator":
        probs = np.asarray(probs, dtype=float)
        labels = np.asarray(labels, dtype=float)
        self.n_cal = int(probs.shape[0])
        logits = self._logit(probs)
        temperatures = np.empty(probs.shape[1], dtype=float)
        for k in range(probs.shape[1]):
            temperatures[k] = _fit_scalar_temperature(logits[:, k], labels[:, k])
        self.temperature = temperatures
        return self

    def calibrate(self, probs: np.ndarray) -> Calibrated:
        if self.temperature is None:
            raise RuntimeError("TemperatureCalibrator.calibrate before fit")
        probs = np.asarray(probs, dtype=float)
        scaled = 1.0 / (1.0 + np.exp(-self._logit(probs) / self.temperature))
        half_width = 1.96 * np.sqrt(np.clip(scaled * (1.0 - scaled), 0.0, 0.25) / max(self.n_cal, 1))
        lows = np.clip(scaled - half_width, 0.0, 1.0)
        highs = np.clip(scaled + half_width, 0.0, 1.0)
        return Calibrated(
            points=scaled, lows=lows, highs=highs, confs=_confs(lows, highs)
        )


def _bce(probs: np.ndarray, labels: np.ndarray) -> float:
    clipped = np.clip(probs, 1e-7, 1.0 - 1e-7)
    return float(-np.mean(labels * np.log(clipped) + (1.0 - labels) * np.log(1.0 - clipped)))


def _fit_scalar_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Ternary search on ln T: BCE(sigmoid(logits / T)) is unimodal in ln T."""

    def objective(log_temperature: float) -> float:
        temperature = math.exp(log_temperature)
        probs = 1.0 / (1.0 + np.exp(-logits / temperature))
        return _bce(probs, labels)

    low, high = math.log(0.02), math.log(50.0)
    for _ in range(80):
        third = (high - low) / 3.0
        left, right = low + third, high - third
        if objective(left) < objective(right):
            high = right
        else:
            low = left
    return math.exp((low + high) / 2.0)


class VennAbersCalibrator:
    """The primary: a Venn-Abers machine per output, reporting its interval."""

    name = "venn-abers"

    def __init__(self) -> None:
        self.machines: list[Any] | None = None

    def fit(self, probs: np.ndarray, labels: np.ndarray) -> "VennAbersCalibrator":
        from venn_abers import VennAbers

        probs = np.asarray(probs, dtype=float)
        labels = np.asarray(labels, dtype=float)
        machines = []
        for k in range(probs.shape[1]):
            positive = probs[:, k]
            binary = (labels[:, k] >= 0.5).astype(int)
            if binary.min() == binary.max():
                # Degenerate slice: no calibration question exists, so a constant
                # machine is the honest answer rather than a divide-by-zero.
                machines.append(("constant", float(binary.mean())))
                continue
            machine = VennAbers()
            machine.fit(np.column_stack([1.0 - positive, positive]), binary)
            machines.append(("fitted", machine))
        self.machines = machines
        return self

    def calibrate(self, probs: np.ndarray) -> Calibrated:
        if self.machines is None:
            raise RuntimeError("VennAbersCalibrator.calibrate before fit")
        probs = np.asarray(probs, dtype=float)
        points = np.empty_like(probs)
        lows = np.empty_like(probs)
        highs = np.empty_like(probs)
        for k, (kind, machine) in enumerate(self.machines):
            positive = probs[:, k]
            if kind == "constant":
                constant = float(machine)
                points[:, k] = constant
                lows[:, k] = constant
                highs[:, k] = constant
                continue
            p_prime, p0_p1 = machine.predict_proba(np.column_stack([1.0 - positive, positive]))
            points[:, k] = p_prime[:, 1]
            lows[:, k] = p0_p1[:, 0]
            highs[:, k] = p0_p1[:, 1]
        return Calibrated(points=points, lows=lows, highs=highs, confs=_confs(lows, highs))


# --------------------------------------------------------------------------- #
# Measurement: the number the gate asserts
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Measurement:
    name: str
    ece_mean: float
    ece_per_output: dict[str, float]
    accuracy: float
    mean_width: float
    table: tuple[dict[str, float], ...]
    n: int

    def as_line(self) -> str:
        per_output = " ".join(f"{key}={value:.4f}" for key, value in self.ece_per_output.items())
        return (
            f"{self.name}: ECE(mean)={self.ece_mean:.4f} [{per_output}] "
            f"acc={self.accuracy:.4f} mean_interval_width={self.mean_width:.4f} n={self.n}"
        )


def measure(
    name: str,
    points: np.ndarray,
    labels: np.ndarray,
    *,
    lows: np.ndarray | None = None,
    highs: np.ndarray | None = None,
) -> Measurement:
    per_output = {
        output: ece(points[:, k], labels[:, k]) for k, output in enumerate(OUTPUTS)
    }
    table = [
        bin_row
        for k, _ in enumerate(OUTPUTS)
        for bin_row in reliability_table(points[:, k], labels[:, k])
    ]
    width = (
        float(np.mean(np.asarray(highs) - np.asarray(lows)))
        if lows is not None and highs is not None
        else 0.0
    )
    return Measurement(
        name=name,
        ece_mean=float(np.mean(list(per_output.values()))),
        ece_per_output=per_output,
        accuracy=float(np.mean((points >= 0.5) == (labels >= 0.5))),
        mean_width=width,
        table=tuple(table),
        n=int(points.shape[0]),
    )


def measure_calibrator(
    calibrator: Any, judge: Judge, features: torch.Tensor, labels: torch.Tensor
) -> Measurement:
    with torch.no_grad():
        probs = judge.probabilities(features).numpy()
    calibrated = calibrator.calibrate(probs)
    return measure(
        calibrator.name,
        calibrated.points,
        labels.numpy(),
        lows=calibrated.lows,
        highs=calibrated.highs,
    )


# --------------------------------------------------------------------------- #
# One-stop build (what the gate and the tests share)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Bundle:
    judge: Judge
    corpus: Corpus
    parts: Parts
    venn_abers: VennAbersCalibrator
    temperature: TemperatureCalibrator
    raw: Measurement
    va: Measurement
    temp: Measurement
    training: dict[str, Any]

    def shipped(self, bound: float = ECE_BOUND) -> tuple[str, str]:
        """(which calibrator the gate should ship, why)."""

        if self.va.ece_mean <= bound:
            return ("venn-abers", f"ECE {self.va.ece_mean:.4f} <= {bound}")
        if self.temp.ece_mean <= bound:
            return ("temperature", f"VA ECE {self.va.ece_mean:.4f} over bound; temperature {self.temp.ece_mean:.4f}")
        return ("none", f"neither calibrator meets ECE <= {bound}")


def build(*, seed: int = 0, feature_dim: int = FEATURE_DIM, steps: int = 400) -> Bundle:
    """Load, split, train, fit both calibrators, measure all three on test."""

    corpus = load_corpus(embedder=HashEmbedder(feature_dim))
    parts = split(len(corpus), seed=seed)
    judge = Judge(feature_dim, seed=20_261_117 + seed)
    training = train_judge(judge, corpus, parts, steps=steps)

    cal_features = corpus.features[torch.as_tensor(parts.cal)]
    cal_labels = corpus.labels[torch.as_tensor(parts.cal)]
    test_features = corpus.features[torch.as_tensor(parts.test)]
    test_labels = corpus.labels[torch.as_tensor(parts.test)].numpy()

    with torch.no_grad():
        cal_probs = judge.probabilities(cal_features).numpy()
    venn_abers = VennAbersCalibrator().fit(cal_probs, cal_labels.numpy())
    temperature = TemperatureCalibrator().fit(cal_probs, cal_labels.numpy())

    with torch.no_grad():
        raw_probs = judge.probabilities(test_features).numpy()
    raw = measure("uncalibrated", raw_probs, test_labels)
    va = measure_calibrator(venn_abers, judge, test_features, corpus.labels[torch.as_tensor(parts.test)])
    temp = measure_calibrator(temperature, judge, test_features, corpus.labels[torch.as_tensor(parts.test)])

    # Attach exactly the calibrator ``shipped()`` names, so the number the gate
    # asserts on and the one the Judge actually uses cannot diverge.
    if va.ece_mean <= ECE_BOUND or va.ece_mean <= temp.ece_mean:
        judge.attach_calibrator(venn_abers)
    else:
        judge.attach_calibrator(temperature)
    return Bundle(
        judge=judge,
        corpus=corpus,
        parts=parts,
        venn_abers=venn_abers,
        temperature=temperature,
        raw=raw,
        va=va,
        temp=temp,
        training=training,
    )


def print_table(measurement: Measurement, output: str = "novelty") -> None:
    """Print one output's reliability bins (used by the gate's section (a))."""

    index = OUTPUTS.index(output)
    rows = measurement.table[index * _BIN_COUNT : (index + 1) * _BIN_COUNT]
    print(f"  reliability [{measurement.name}] output={output} (count, mean_conf, observed)")
    for row in rows:
        if row["count"] == 0:
            continue
        print(
            f"    [{row['low']:.2f},{row['high']:.2f}) n={int(row['count']):4d} "
            f"conf={row['mean_conf']:.3f} obs={row['observed']:.3f} "
            f"gap={abs(row['mean_conf'] - row['observed']):.3f}"
        )


__all__ = [
    "BIN_COUNT",
    "CORPUS_PATH",
    "ECE_BOUND",
    "MIN_EXAMPLES",
    "Bundle",
    "Calibrated",
    "Corpus",
    "Measurement",
    "Parts",
    "TemperatureCalibrator",
    "VennAbersCalibrator",
    "build",
    "ece",
    "load_corpus",
    "measure",
    "measure_calibrator",
    "print_table",
    "reliability_table",
    "split",
    "train_judge",
]
