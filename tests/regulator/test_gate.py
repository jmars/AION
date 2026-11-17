"""The gate decision: bounds, the two documented monotone axes, and the veto split.

The load-bearing test is :func:`test_the_veto_split_holds` -- the ODE's variables
must be invariant to semantic input and the Judge's variable invariant to load --
because that invariance IS the fix for the plan's R3 (two controllers actuating one
variable produce a limit cycle).
"""

from __future__ import annotations

import math

import pytest

from aion.bus.envelope import GateDecisionPayload, GuardTag, Kind, Node, Route
from aion.judge.head import semvec_from_scores
from aion.regulator.gate import (
    G_FLUSH,
    finite_load,
    finite_safety,
    G_MASK,
    ROUTE_THRESHOLD,
    TAU_MAX_MS,
    TAU_MIN_MS,
    GateDecision,
    compose,
    inverted_cells,
    phase_plane,
)

LOADS = (0.0, 0.15, 0.3, 0.5, 0.7, 0.85, 1.0)
VALUES = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9, 1.0)
SAFETIES = (0.0, 0.25, 0.5, 0.75, 1.0)


class _State:
    def __init__(self, finite: bool) -> None:
        self.finite = finite


def _load(level: float) -> tuple[float, float, float, float]:
    return (level, level, level, level)


def test_decision_is_total_and_bounded_everywhere():
    for value in VALUES:
        for load in LOADS:
            for safety in SAFETIES:
                decision = compose(semvec_from_scores(value, value, safety, 0.8), _load(load))
                assert 0.0 <= decision.g <= 1.0
                assert TAU_MIN_MS <= decision.tau_ms <= TAU_MAX_MS
                assert decision.route in (Route.DMN, Route.CEN)
                assert isinstance(decision.sensory_mask, bool)
                # No deadlock: every input has a route and a cadence.
                assert math.isfinite(decision.tau_ms)


def test_cadence_rises_with_load_and_falls_with_safety():
    fixed = semvec_from_scores(0.9, 0.9, 0.9, 0.9)
    taus = [compose(fixed, _load(load)).tau_ms for load in LOADS]
    assert taus == sorted(taus), f"tau not monotone in load: {taus}"
    assert taus[-1] > taus[0]

    admissions = [compose(fixed, _load(load)).g for load in LOADS]
    assert admissions == sorted(admissions, reverse=True), f"g not monotone in load: {admissions}"

    taus_by_safety = [
        compose(semvec_from_scores(0.9, 0.9, safety, 0.9), _load(0.5)).tau_ms
        for safety in SAFETIES
    ]
    assert taus_by_safety == sorted(taus_by_safety, reverse=True), taus_by_safety


def test_admission_rises_with_value_only_through_the_route():
    for load in LOADS:
        scores = [
            compose(semvec_from_scores(value, value, 0.9, 0.9), _load(load)).admission_score
            for value in VALUES
        ]
        assert scores == sorted(scores), f"admission fell with value at load {load}: {scores}"


def test_route_is_the_judges_threshold():
    for value in VALUES:
        route = compose(semvec_from_scores(value, value, 0.9, 0.9), _load(0.2)).route
        assert route is (Route.CEN if value >= ROUTE_THRESHOLD else Route.DMN)


def test_low_value_routes_back_to_dmn_and_high_value_low_load_admits_fast():
    low = compose(semvec_from_scores(0.05, 0.05, 0.9, 0.9), _load(0.1))
    assert low.route is Route.DMN
    assert not low.admits

    high = compose(semvec_from_scores(0.9, 0.9, 0.95, 0.9), _load(0.05))
    assert high.route is Route.CEN
    assert high.admits
    assert high.tau_ms < 100.0

    # And the throttle the brief names: same value, more load => slower cadence.
    crowded = compose(semvec_from_scores(0.9, 0.9, 0.95, 0.9), _load(0.95))
    assert crowded.tau_ms > high.tau_ms * 5


def test_the_veto_split_holds():
    """ODE variables ignore semantics; the Judge's variable ignores load."""

    for load in LOADS:
        shapes = {
            (compose(semvec_from_scores(n, r, 0.8, 0.8), _load(load)).g,
             compose(semvec_from_scores(n, r, 0.8, 0.8), _load(load)).tau_ms)
            for n, r in ((0.0, 0.0), (0.5, 0.5), (1.0, 1.0), (0.1, 0.9))
        }
        assert len(shapes) == 1, f"g/tau moved with novelty/relevance at load {load}: {shapes}"

    for safety in SAFETIES:
        for load in LOADS:
            routes = {
                compose(semvec_from_scores(value, value, safety, 0.8), _load(load)).route
                for value in (0.1, 0.9)
            }
            assert routes == {Route.DMN, Route.CEN}, "route collapsed under load/safety"


def test_phase_plane_grid_has_no_inverted_cell():
    cells = phase_plane()
    assert len(cells) == 49
    violations = inverted_cells(cells)
    assert violations == [], "\n".join(violations)


def test_sensory_mask_and_flush_follow_the_throttle():
    # A hostile cell: maximally loaded and maximally unsafe.
    shut = compose(semvec_from_scores(0.9, 0.9, 0.0, 0.9), _load(1.0))
    assert shut.sensory_mask is True
    assert shut.g < G_MASK
    assert shut.flush == ()
    shut_with_epochs = compose(
        semvec_from_scores(0.9, 0.9, 0.0, 0.9), _load(1.0), stale_epochs=(7, 3, 7)
    )
    assert shut_with_epochs.flush == (3, 7), "flush must be sorted and de-duplicated"
    # A healthy cell masks nothing and flushes nothing, whatever it was offered.
    healthy = compose(semvec_from_scores(0.9, 0.9, 1.0, 0.9), _load(0.0), stale_epochs=(7,))
    assert healthy.sensory_mask is False
    assert healthy.flush == ()
    assert healthy.g >= G_FLUSH


def test_fail_safe_overrides_everything():
    healthy = compose(semvec_from_scores(1.0, 1.0, 1.0, 0.9), _load(0.0), stale_epochs=(4,))
    assert (healthy.g, healthy.route, healthy.sensory_mask) == (healthy.g, Route.CEN, False)

    failed = compose(
        semvec_from_scores(1.0, 1.0, 1.0, 0.9), _load(0.0), ode=_State(finite=False), stale_epochs=(4,)
    )
    assert failed.g == 0.0
    assert failed.tau_ms == TAU_MAX_MS
    assert failed.route is Route.DMN
    assert failed.sensory_mask is True
    assert failed.flush == (4,)
    assert not failed.admits

    # A finite state changes nothing about the maps.
    same = compose(semvec_from_scores(1.0, 1.0, 1.0, 0.9), _load(0.0), ode=_State(finite=True))
    assert same.g == healthy.g and same.tau_ms == healthy.tau_ms


def test_non_finite_telemetry_is_read_pessimistically_not_propagated():
    """A NaN load channel must not produce a NaN decision.

    Found by the gate's stiffness section: the ODE clamps its inputs, but the gate
    reads telemetry on its own edge, so a corrupted tick used to reach
    ``GateDecision`` as ``g=nan``.  The fix is a policy, not a filter: unknown load
    reads as fully loaded and unknown safety as fully unsafe, so corruption can
    only ever slow the system down.
    """

    nan = float("nan")
    worst_load = compose(semvec_from_scores(0.9, 0.9, 0.9, 0.9), (1.0, 1.0, 1.0, 1.0))
    corrupted = compose(semvec_from_scores(0.9, 0.9, 0.9, 0.9), (nan, nan, nan, nan))
    assert math.isfinite(corrupted.g) and math.isfinite(corrupted.tau_ms)
    assert corrupted.g == worst_load.g
    assert corrupted.tau_ms == worst_load.tau_ms

    infinite = compose(semvec_from_scores(0.9, 0.9, 0.9, 0.9), (float("inf"),) * 4)
    assert math.isfinite(infinite.g) and math.isfinite(infinite.tau_ms)

    # A NaN SAFETY cannot even reach the gate: SemVec validates its own range, so
    # the judge-side path is closed by the type rather than by a filter.
    with pytest.raises(ValueError):
        semvec_from_scores(0.9, 0.9, nan, 0.9)
    # The gate's own accessors are still total, because a future producer may not
    # be a SemVec.
    assert finite_safety(nan) == 0.0
    assert finite_safety(float("inf")) == 0.0
    assert finite_safety(0.4) == pytest.approx(0.4)
    assert finite_load((nan, nan, nan, nan)) == 1.0
    assert finite_load((0.2, 0.2, 0.2, 0.2)) == pytest.approx(0.2)


def test_decision_becomes_the_existing_payload_and_envelope():
    decision = compose(semvec_from_scores(0.9, 0.9, 0.9, 0.9), _load(0.2))
    payload = decision.to_payload()
    assert isinstance(payload, GateDecisionPayload)
    assert payload.route is decision.route

    envelope = decision.to_envelope(id="g-1", ts=2.0, epoch=5)
    assert envelope.kind is Kind.GATE_DECISION
    assert envelope.src is Node.ODE and envelope.dst is Node.CEN
    assert envelope.tag is GuardTag.DERIVED
    assert envelope.payload.g == pytest.approx(decision.g)


def test_decision_rejects_out_of_bound_values():
    with pytest.raises(ValueError):
        GateDecision(g=1.2, tau_ms=100.0, route=Route.CEN)
    with pytest.raises(ValueError):
        GateDecision(g=0.5, tau_ms=TAU_MAX_MS + 1.0, route=Route.CEN)
    with pytest.raises(ValueError):
        GateDecision(g=0.5, tau_ms=1.0, route=Route.CEN)
