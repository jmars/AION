"""The free-energy scalar: one number per tick, with its parts named.

``F`` is the plan's D4 objective, made observable per tick:

    accuracy terms   -- the ODE's next-tick load-prediction error,
                        the proof-failure rate,
                        the calibration error of the Judge's read;
    complexity terms -- the channel load (envelopes per tick against the
                        topology's maximum) and the emission-length prior.

Nothing here trains. This module MEASURES, and the measurement is what the
training loops consume: ``reward = -F`` for the discrete choices
(:mod:`aion.training.train_loop`) and the trend the gate asserts on.

Two honest notes about the accuracy terms, because a metric that overstates
itself is worse than none:

* the ODE's accuracy term is a prediction of the NEXT tick's load, so it is only
  computable one tick after the fact; the meter carries the previous prediction
  and scores it against the load it now sees;
* the calibration term needs a LABEL, and at run time the only label the system
  observes is whether the reduction succeeded. The term is therefore
  ``|mean(confidence) - mean(proof success)|`` over the rolling window: a real
  confidence/outcome gap, measured against a PROXY label, not against the
  corpus's hand labels. Labelled INTERPRETATION wherever it is printed.
"""

from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

__all__ = [
    "COMPONENTS",
    "FreeEnergy",
    "FreeEnergyLog",
    "FreeEnergyMeter",
    "Terms",
    "spearman",
    "window_means",
]

#: The five components, in the order they are printed everywhere.
COMPONENTS: tuple[str, ...] = (
    "acc_load_pred",
    "acc_proof_fail",
    "acc_calib",
    "cost_channel",
    "cost_emission",
)

#: The weights. Hand-set priors (the CPU tier's only free parameters), chosen so
#: the accuracy terms dominate and the complexity terms price the two resources
#: the plan names (channel load, emission length) without swamping them.
WEIGHTS: dict[str, float] = {
    "acc_load_pred": 1.0,
    "acc_proof_fail": 1.0,
    "acc_calib": 1.0,
    "cost_channel": 0.5,
    "cost_emission": 0.5,
}

#: The topology's maximum envelopes per tick (every edge once) and the emission
#: length the prior normalises against -- both are scale constants, not thresholds.
MAX_ENVELOPES_PER_TICK = 8
EMISSION_PRIOR_CHARS = 160

#: How much of the new sample an exponential average takes. 0.1 = a 10-tick memory:
#: long enough that one template's mix does not dominate F, short enough that the
#: trend over a 100-tick window is a property of the session, not of its start.
EMA_ALPHA = 0.1


def clip01(value: float) -> float:
    if not math.isfinite(value):
        return 1.0  # corruption is pessimism: an unreadable cost is a bad cost
    return min(1.0, max(0.0, float(value)))


@dataclass(frozen=True)
class Terms:
    """The five components of one tick's F, each already in [0, 1]."""

    acc_load_pred: float
    acc_proof_fail: float
    acc_calib: float
    cost_channel: float
    cost_emission: float

    def as_dict(self) -> dict[str, float]:
        return {name: float(getattr(self, name)) for name in COMPONENTS}

    def total(self, weights: dict[str, float] | None = None) -> float:
        w = weights or WEIGHTS
        return float(sum(w[name] * float(getattr(self, name)) for name in COMPONENTS))


@dataclass(frozen=True)
class FreeEnergy:
    """One tick's measurement.

    ``terms`` is the tick's own estimate (an exponential average of the five
    components, which is what "logged per tick" means) and ``cumulative`` is the
    session-to-date mean of the same five. Both are recorded and both are
    printable: the trend the gate asserts is the per-tick one, and the cumulative
    series is printed beside it because on a stationary workload it is dominated by
    the first few ticks and would flatter the system.
    """

    tick: int
    terms: Terms
    total: float
    cumulative: Terms | None = None
    total_cumulative: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        row: dict[str, Any] = {
            "tick": self.tick,
            "total": self.total,
            **self.terms.as_dict(),
            "total_cumulative": self.total_cumulative,
        }
        if self.cumulative is not None:
            for name in COMPONENTS:
                row[f"cum_{name}"] = getattr(self.cumulative, name)
        return row

    def as_line(self) -> str:
        parts = " ".join(f"{name}={getattr(self.terms, name):.4f}" for name in COMPONENTS)
        return f"tick={self.tick:4d} F={self.total:.4f} [{parts}]"


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    """Spearman's rho with average ranks, no scipy.  ``rho <= 0`` is "not rising"."""

    n = len(x)
    if n != len(y):
        raise ValueError(f"spearman needs equal lengths, got {n} and {len(y)}")
    if n < 2:
        return 0.0

    def ranks(values: Sequence[float]) -> list[float]:
        order = sorted(range(n), key=lambda i: values[i])
        out = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and values[order[j + 1]] == values[order[i]]:
                j += 1
            average = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                out[order[k]] = average
            i = j + 1
        return out

    rx, ry = ranks(x), ranks(y)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx == 0.0 or dy == 0.0:
        return 0.0  # a constant series has no rank correlation; flat is not rising
    return num / (dx * dy)


def window_means(values: Sequence[float], size: int) -> list[float]:
    """Non-overlapping window means (a short tail window is dropped)."""

    if size <= 0:
        raise ValueError("window size must be positive")
    out = [
        sum(values[start : start + size]) / size
        for start in range(0, len(values) - size + 1, size)
    ]
    return out


@dataclass
class FreeEnergyMeter:
    """Per-tick F, with the one-tick-late ODE term and the rolling calibration gap."""

    weights: dict[str, float] = field(default_factory=lambda: dict(WEIGHTS))
    ema: dict[str, float] = field(default_factory=dict)
    history: list[FreeEnergy] = field(default_factory=list)
    _confs: list[float] = field(default_factory=list)
    _outcomes: list[float] = field(default_factory=list)
    _calib_window: int = 32
    _sums: dict[str, float] = field(default_factory=dict)
    _counts: dict[str, int] = field(default_factory=dict)

    # -- the tick --------------------------------------------------------- #
    def observe(
        self,
        tick: int,
        *,
        load: Sequence[float],
        load_pred: Sequence[float] | None = None,
        proof_ok: bool | None = None,
        conf: float | None = None,
        envelopes: int = 0,
        emission_chars: int = 0,
    ) -> FreeEnergy:
        """Measure one tick.  ``load_pred`` is the prediction made LAST tick."""

        # 1. the ODE's accuracy term: the prediction made at the PREVIOUS tick
        # boundary, scored against the load this tick actually saw.
        if load_pred is not None:
            error = sum(
                (float(p) - float(a)) ** 2 for p, a in zip(load_pred, load)
            ) / max(1, len(load))
            raw_load = clip01(error)
        else:
            raw_load = self.ema.get("acc_load_pred", 1.0)

        # 2. the proof-failure rate
        raw_proof = (
            self.ema.get("acc_proof_fail", 1.0) if proof_ok is None
            else (0.0 if proof_ok else 1.0)
        )

        # 3. the confidence/outcome gap over the rolling window (proxy label)
        if conf is not None:
            self._confs.append(float(conf))
        if proof_ok is not None:
            self._outcomes.append(1.0 if proof_ok else 0.0)
        del self._confs[: -self._calib_window]
        del self._outcomes[: -self._calib_window]
        if self._confs and self._outcomes:
            n = min(len(self._confs), len(self._outcomes))
            mean_conf = sum(self._confs[-n:]) / n
            mean_out = sum(self._outcomes[-n:]) / n
            raw_calib = abs(mean_conf - mean_out)
        else:
            raw_calib = self.ema.get("acc_calib", 0.0)

        # 4/5. complexity terms
        raw_channel = clip01(envelopes / MAX_ENVELOPES_PER_TICK)
        raw_emission = clip01(emission_chars / EMISSION_PRIOR_CHARS)

        sampled = {
            "acc_load_pred": clip01(raw_load),
            "acc_proof_fail": clip01(raw_proof),
            "acc_calib": clip01(raw_calib),
            "cost_channel": raw_channel,
            "cost_emission": raw_emission,
        }
        for name, value in sampled.items():
            previous = self.ema.get(name)
            self.ema[name] = value if previous is None else (
                (1.0 - EMA_ALPHA) * previous + EMA_ALPHA * value
            )

        for name, value in sampled.items():
            self._sums[name] = self._sums.get(name, 0.0) + value
            self._counts[name] = self._counts.get(name, 0) + 1
        cumulative = {
            name: self._sums[name] / max(1, self._counts[name]) for name in COMPONENTS
        }
        terms = Terms(**{name: round(self.ema[name], 9) for name in COMPONENTS})
        session = Terms(**{name: round(cumulative[name], 9) for name in COMPONENTS})
        measurement = FreeEnergy(
            tick=tick,
            terms=terms,
            total=round(terms.total(self.weights), 9),
            cumulative=session,
            total_cumulative=round(session.total(self.weights), 9),
        )
        self.history.append(measurement)
        return measurement

    # -- reads ------------------------------------------------------------ #
    def values(self, last: int | None = None, *, cumulative: bool = False) -> list[float]:
        rows = self.history if last is None else self.history[-last:]
        return [row.total_cumulative if cumulative else row.total for row in rows]

    def trend(self, window: int = 10, last: int | None = None, *,
              cumulative: bool = False) -> dict[str, Any]:
        """The gate's trend claim: windowed means, and Spearman's rho over them."""

        values = self.values(last, cumulative=cumulative)
        means = window_means(values, window)
        rho = spearman(list(range(len(means))), means)
        return {
            "n_ticks": len(values),
            "window": window,
            "window_means": [round(m, 9) for m in means],
            "rho": round(rho, 9),
            "first": round(means[0], 9) if means else None,
            "last": round(means[-1], 9) if means else None,
        }


class FreeEnergyLog:
    """A per-tick F table in the project's telemetry database.

    The telemetry module owns the *tick* schema; F has its own table so the two
    can evolve separately, and it lives in the same connection because a run's
    numbers belong together.
    """

    SCHEMA = """
    CREATE TABLE IF NOT EXISTS free_energy (
        tick           INTEGER PRIMARY KEY,
        total          REAL NOT NULL,
        acc_load_pred  REAL NOT NULL,
        acc_proof_fail REAL NOT NULL,
        acc_calib      REAL NOT NULL,
        cost_channel   REAL NOT NULL,
        cost_emission  REAL NOT NULL
    );
    """

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        self._conn.executescript(self.SCHEMA)
        self._conn.commit()
        self.written = 0

    def record(self, measurement: FreeEnergy) -> None:
        row = measurement.as_dict()
        self._conn.execute(
            "INSERT OR REPLACE INTO free_energy (tick, total, acc_load_pred, "
            "acc_proof_fail, acc_calib, cost_channel, cost_emission) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                measurement.tick,
                row["total"],
                row["acc_load_pred"],
                row["acc_proof_fail"],
                row["acc_calib"],
                row["cost_channel"],
                row["cost_emission"],
            ),
        )
        self.written += 1

    def flush(self) -> None:
        self._conn.commit()

    def totals(self) -> list[tuple[int, float]]:
        return [
            (int(tick), float(total))
            for tick, total in self._conn.execute(
                "SELECT tick, total FROM free_energy ORDER BY tick"
            )
        ]
