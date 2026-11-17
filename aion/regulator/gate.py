"""The gate decision, and the lexicographic veto that keeps it from oscillating.

The plan (§4 Phase 3, §8 R3) names the failure this file exists to prevent: two
controllers actuating one variable.  If the Judge could move the cadence and the
ODE could move the route, they would fight and the gate signal would show a
dominant low-frequency limit cycle -- a throttle sawing at its own throughput.

The split this file enforces is *lexicographic* and it is deliberately boring:

===============  ==================================  =====================
variable         owner                               reads
===============  ==================================  =====================
``g``, ``tau_ms``  ODE (admission + cadence)          load(4), safety
``route``          Judge (semantic routing)           novelty, relevance
``flush``          caller's stale epochs, gated       g
``sensory_mask``   ODE (derived from g)               g, fail-safe
===============  ==================================  =====================

Neither owner may read the other's *variable*: ``g``/``tau`` never see novelty or
relevance, and ``route`` never sees load or safety.  The one override is the
fail-safe: a non-finite ODE state forces ``g=0, tau=TAU_MAX, route=DMN,
sensory_mask=True`` because a regulator that cannot trust its own state must not
admit work.  That is the panic path, and it is why ``route`` may be forced to DMN
by a component that does not own it.

Every map below is monotone by construction and documented with its sign, because
the phase-plane test asserts exactly those signs on a grid -- a learned monotone
map is not a map anyone can assert on.

Monotonicity, stated once:

* ``pressure`` is non-decreasing in the load mean and non-increasing in safety;
* ``tau_ms``  is non-decreasing in ``pressure``  => non-decreasing in load,
  non-increasing in safety;
* ``g``       is non-increasing in ``pressure``  => non-increasing in load,
  non-increasing in pressure's safety term (i.e. non-decreasing in safety);
* ``route``   is a threshold on ``value``        => non-decreasing in value;
* ``admission_score`` = ``g`` when the route is CEN else 0, so it is
  non-decreasing in value and non-increasing in load.

No input is a deadlock: ``g``, ``tau_ms`` and ``route`` are total functions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol, Sequence

from ..bus.envelope import (
    Envelope,
    GateDecisionPayload,
    GuardTag,
    Kind,
    Node,
    Route,
)
from ..guard.tags import build_envelope
from ..judge.head import SemVec, semvec_from_scores

#: The plan's cadence bounds, in milliseconds.
TAU_MIN_MS = 10.0
TAU_MAX_MS = 5000.0

#: ``pressure = clip01(PRESSURE_LOAD * mean(load) + PRESSURE_UNSAFE * (1 - safety))``
PRESSURE_LOAD = 0.62
PRESSURE_UNSAFE = 0.55

#: ``tau_ms = TAU_MIN + (TAU_MAX - TAU_MIN) * pressure**TAU_EXPONENT``.
#: Quadratic on purpose: pressure below ~0.3 must stay cheap (a busy-looking but
#: healthy tick still gets a fast cadence) while the top of the range throttles
#: hard.
TAU_EXPONENT = 2.0

#: ``route`` is CEN when ``value = (novelty + relevance) / 2`` reaches this.
ROUTE_THRESHOLD = 0.40

#: Below this admission, the ODE masks sensory input (it drains instead of
#: absorbing) and asks for a cadence reset.
G_MASK = 0.20
G_FLUSH = 0.15

EPS = 1e-9


class OdeState(Protocol):
    """The part of a regulator readout the gate is allowed to read.

    Note what is NOT here: no planned cadence, no host gate value.  The gate reads
    ``finite`` and nothing else from the ODE's state, so there is exactly one
    place where the fail-safe can enter.
    """

    finite: bool


def clip01(value: float) -> float:
    return 0.0 if value <= 0.0 else 1.0 if value >= 1.0 else float(value)


# --------------------------------------------------------------------------- #
# The documented maps
# --------------------------------------------------------------------------- #


def finite_load(load: Sequence[float]) -> float:
    """The mean load, with non-finite channels read PESSIMISTICALLY as 1.0.

    The ODE's clamp treats corrupted telemetry as neutral (0.5) because its problem
    is a poisoned solver.  The gate's problem is whether to admit work, so the same
    corruption reads as fully loaded here -- and as maximally unsafe for ``safety``.
    An unknown input must never buy a faster cadence.  (This is a policy choice and
    it is the reason a NaN telemetry tick cannot produce a NaN decision.)
    """

    values = [float(value) for value in load]
    if not values:
        raise ValueError("load must have at least one channel")
    cleaned = [value if math.isfinite(value) else 1.0 for value in values]
    return clip01(sum(cleaned) / len(cleaned))


def finite_safety(safety: float) -> float:
    """``safety`` with a non-finite value read pessimistically as 0.0."""

    value = float(safety)
    return 0.0 if not math.isfinite(value) else clip01(value)


def load_mean(load: Sequence[float]) -> float:
    """Kept as the name the tests and the plan use; see :func:`finite_load`."""

    return finite_load(load)


def pressure(load: Sequence[float], safety: float) -> float:
    """Non-decreasing in load, non-increasing in safety."""

    return clip01(PRESSURE_LOAD * finite_load(load) + PRESSURE_UNSAFE * (1.0 - finite_safety(safety)))


def cadence_ms(load: Sequence[float], safety: float) -> float:
    """Milliseconds until the next tick; bounded in [TAU_MIN_MS, TAU_MAX_MS]."""

    scaled = TAU_MIN_MS + (TAU_MAX_MS - TAU_MIN_MS) * pressure(load, safety) ** TAU_EXPONENT
    return float(min(max(scaled, TAU_MIN_MS), TAU_MAX_MS))


def admission(load: Sequence[float], safety: float) -> float:
    """How much work the gate admits this tick; non-increasing in load."""

    return clip01(1.0 - pressure(load, safety))


def semantic_value(semvec: SemVec) -> float:
    """The Judge's scalar: novelty and relevance, and nothing else."""

    return clip01(0.5 * (semvec.novelty + semvec.relevance))


def route_for(semvec: SemVec) -> Route:
    """The Judge's variable: a threshold on semantic value, monotone by shape."""

    return Route.CEN if semantic_value(semvec) >= ROUTE_THRESHOLD else Route.DMN


# --------------------------------------------------------------------------- #
# The decision
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class GateDecision:
    g: float
    tau_ms: float
    route: Route
    flush: tuple[int, ...] = ()
    sensory_mask: bool = False

    def __post_init__(self) -> None:
        if not 0.0 <= self.g <= 1.0:
            raise ValueError(f"g must be in [0, 1], got {self.g!r}")
        if not TAU_MIN_MS - EPS <= self.tau_ms <= TAU_MAX_MS + EPS:
            raise ValueError(
                f"tau_ms must be in [{TAU_MIN_MS}, {TAU_MAX_MS}], got {self.tau_ms!r}"
            )
        if self.route not in (Route.DMN, Route.CEN):
            raise ValueError(f"route must be a Route, got {self.route!r}")

    @property
    def admission_score(self) -> float:
        """``g`` when the Judge routes to CEN, else 0.

        This is what "admission monotone in value" means once the veto split is
        respected: the ODE's ``g`` may not move with value, so the composition is
        the only place the two variables meet, and it meets them without either
        one actuating the other.
        """

        return self.g if self.route is Route.CEN else 0.0

    @property
    def admits(self) -> bool:
        return self.route is Route.CEN and self.g >= 0.5 and not self.sensory_mask

    def to_payload(self) -> GateDecisionPayload:
        """The EXISTING bus payload model (``GATE_DECISION``), not a copy of it."""

        return GateDecisionPayload(
            g=float(self.g),
            tau_ms=float(self.tau_ms),
            route=self.route,
            flush=sorted(int(epoch) for epoch in self.flush),
            sensory_mask=bool(self.sensory_mask),
        )

    def to_envelope(
        self,
        *,
        id: str,
        ts: float,
        epoch: int,
        producer: str = "regulator",
        dst: Node = Node.CEN,
        parents: tuple[str, ...] = (),
    ) -> Envelope:
        """A GATE_DECISION envelope on the ``ode_state`` edge (ODE -> CEN)."""

        return build_envelope(
            kind=Kind.GATE_DECISION,
            payload=self.to_payload(),
            src=Node.ODE,
            dst=dst,
            id=id,
            ts=ts,
            epoch=epoch,
            producer=producer,
            declared=GuardTag.DERIVED,
            parents=parents,
        )


def compose(
    semvec: SemVec,
    load: Sequence[float],
    *,
    ode: OdeState | None = None,
    stale_epochs: Sequence[int] = (),
) -> GateDecision:
    """The tick-boundary decision: ODE's admission/cadence, Judge's route.

    ``ode`` is optional so a pure decision can be composed without a regulator (the
    phase-plane grid does that for most cells); when it is given, a non-finite
    state wins over everything -- see the module docstring.
    """

    stale = tuple(sorted({int(epoch) for epoch in stale_epochs}))

    if ode is not None and not bool(ode.finite):
        return GateDecision(
            g=0.0,
            tau_ms=TAU_MAX_MS,
            route=Route.DMN,
            flush=stale,
            sensory_mask=True,
        )

    g = admission(load, semvec.safety)
    tau = cadence_ms(load, semvec.safety)
    return GateDecision(
        g=g,
        tau_ms=tau,
        route=route_for(semvec),
        flush=stale if g < G_FLUSH else (),
        sensory_mask=g < G_MASK,
    )


@dataclass(frozen=True)
class PhaseCell:
    """One cell of the phase plane, as the gate prints it."""

    value: float
    load: float
    safety: float
    g: float
    tau_ms: float
    route: Route
    sensory_mask: bool

    @property
    def admission_score(self) -> float:
        """``g`` when routed to CEN, else 0 -- the same composition as the decision."""

        return self.g if self.route is Route.CEN else 0.0

    def as_line(self) -> str:
        return (
            f"value={self.value:.2f} load={self.load:.2f} safety={self.safety:.2f} "
            f"g={self.g:.3f} tau={self.tau_ms:7.2f}ms route={self.route.value:3s} "
            f"mask={int(self.sensory_mask)}"
        )


def phase_plane(
    *,
    values: Sequence[float] = (0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95),
    loads: Sequence[float] = (0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95),
    safety: float = 0.9,
) -> list[PhaseCell]:
    """The synthetic ``(semvec, load)`` grid the gate asserts monotonicity on.

    ``value`` is spread across novelty and relevance symmetrically, so the cell's
    semantic value is exactly ``value`` whatever the route threshold is set to.
    """

    cells: list[PhaseCell] = []
    for value in values:
        for load in loads:
            semvec = semvec_from_scores(value, value, safety, 0.9)
            decision = compose(semvec, (load, load, load, load))
            cells.append(
                PhaseCell(
                    value=float(value),
                    load=float(load),
                    safety=float(safety),
                    g=decision.g,
                    tau_ms=decision.tau_ms,
                    route=decision.route,
                    sensory_mask=decision.sensory_mask,
                )
            )
    return cells


def inverted_cells(cells: Sequence[PhaseCell], *, tolerance: float = 1e-12) -> list[str]:
    """Every monotonicity violation in a phase-plane grid, as a human sentence.

    Two axes, two directions, both asserted:

    * more load must never raise admission or lower the cadence;
    * more value must never lower the admission score.
    """

    index = {(round(cell.value, 6), round(cell.load, 6)): cell for cell in cells}
    values = sorted({round(cell.value, 6) for cell in cells})
    loads = sorted({round(cell.load, 6) for cell in cells})
    violations: list[str] = []
    for load in loads:
        for low, high in zip(values, values[1:]):
            left, right = index[(low, load)], index[(high, load)]
            if right.admission_score + tolerance < left.admission_score:
                violations.append(
                    f"admission fell with value: value {low}->{high} at load {load} "
                    f"({left.admission_score:.4f} -> {right.admission_score:.4f})"
                )
    for value in values:
        for low, high in zip(loads, loads[1:]):
            left, right = index[(value, low)], index[(value, high)]
            if right.tau_ms + tolerance < left.tau_ms:
                violations.append(
                    f"cadence fell with load: load {low}->{high} at value {value} "
                    f"({left.tau_ms:.2f}ms -> {right.tau_ms:.2f}ms)"
                )
            if right.g > left.g + tolerance:
                violations.append(
                    f"admission rose with load: load {low}->{high} at value {value} "
                    f"({left.g:.4f} -> {right.g:.4f})"
                )
    return violations


__all__ = [
    "EPS",
    "G_FLUSH",
    "G_MASK",
    "GateDecision",
    "OdeState",
    "PRESSURE_LOAD",
    "PRESSURE_UNSAFE",
    "PhaseCell",
    "ROUTE_THRESHOLD",
    "TAU_EXPONENT",
    "TAU_MAX_MS",
    "TAU_MIN_MS",
    "admission",
    "cadence_ms",
    "clip01",
    "compose",
    "finite_load",
    "finite_safety",
    "inverted_cells",
    "load_mean",
    "phase_plane",
    "pressure",
    "route_for",
    "semantic_value",
]
