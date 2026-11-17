"""The ODE regulator: ZOH semantics, clamps, the fail-safe, and the accuracy term."""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from aion.regulator import ode
from aion.regulator.gate import compose, inverted_cells
from aion.judge.head import semvec_from_scores


def test_trace_shapes_and_finiteness(short_inputs, trained_regulator):
    trace = trained_regulator.run(short_inputs)
    assert len(trace) == len(short_inputs)
    assert trace.h.shape == (len(short_inputs), ode.HIDDEN_DIM)
    assert trace.load_pred.shape == (len(short_inputs), ode.LOAD_DIM)
    assert trace.nan_free
    assert trace.evals_per_tick and all(count > 0 for count in trace.evals_per_tick)
    effort = trace.effort()
    assert effort["mean_evals_per_tick"] >= ode.EVALS_PER_FIRST_STEP - 1
    assert effort["max_evals_per_tick"] >= effort["min_evals_per_tick"] > 0


def test_run_is_deterministic(short_inputs, trained_regulator):
    first = trained_regulator.run(short_inputs)
    second = trained_regulator.run(short_inputs)
    assert torch.equal(first.h, second.h)
    assert first.evals_per_tick == second.evals_per_tick


def test_chunking_is_a_documented_trade_not_a_model(short_inputs, trained_regulator):
    """One interval per solve is exact; a bigger chunk is fast and approximate.

    They are not bit-identical: with a bigger chunk the adaptive step can straddle
    a tick boundary and sample the next interval's input mid-step.  The default is
    the exact one; this test pins the size of the approximation a caller opts into.
    """

    exact = trained_regulator.run(short_inputs, chunk=ode.CHUNK)
    coarse = trained_regulator.run(short_inputs, chunk=1000)
    assert ode.CHUNK == 1
    assert float((coarse.h - exact.h).abs().max()) < 1e-2


def test_zoh_is_resolved_at_tick_boundaries(short_inputs, trained_regulator):
    """A spike must show up on the tick it arrives, not leak backwards.

    With ``max_step`` clamped to the tick period the solver lands on every
    boundary; without it dopri5 steps over a discontinuity and the trajectory at
    the boundary is an interpolation of the wrong interval.
    """

    left = ode.synthetic_ticks(ticks=40, seed=5)
    right_inputs = ode.TickInputs(
        semvec=left.semvec.clone(),
        conf=left.conf.clone(),
        load=left.load.clone(),
        stimulus=left.stimulus.clone(),
    )
    right_inputs.load[20] = 1.0  # a single-tick jump at tick 20
    a = trained_regulator.run(left)
    b = trained_regulator.run(right_inputs)
    assert torch.equal(a.h[:20], b.h[:20]), "the spike leaked backwards in time"
    assert not torch.equal(a.h[21:], b.h[21:])


def test_adversarial_spikes_are_clamped_not_propagated(trained_regulator):
    inputs = ode.adversarial_ticks(ticks=300, seed=3)
    trace = trained_regulator.run(inputs)
    assert trace.nan_free
    assert trace.clamp_events > 0, "the adversarial corpus never exercised a clamp"
    # Clamped means bounded: a 1e9 semvec must not become a 1e9 state.
    assert float(trace.h_norm.max()) < 100.0


def test_slew_limit_bounds_a_load_jump(trained_regulator):
    inputs = ode.synthetic_ticks(ticks=10, seed=9)
    inputs.load[5] = 1.0
    inputs.load[4] = 0.0
    clamped, events = trained_regulator.clamp_inputs(inputs)
    load = clamped[:, ode.SEM_DIM + 1 : ode.SEM_DIM + 1 + ode.LOAD_DIM]
    assert events > 0
    deltas = (load[1:] - load[:-1]).abs()
    assert float(deltas.max()) <= ode.LOAD_SLEW + 1e-9


def test_non_finite_state_enters_the_fail_safe(short_inputs):
    regulator = ode.NeuralODERegulator()
    poisoned = torch.full((1, ode.HIDDEN_DIM), float("nan"), dtype=torch.float64)
    trace = regulator.run(short_inputs, h0=poisoned)
    assert trace.clamp_events >= 1
    assert trace.nan_free, "the regulator recovered from a NaN state"

    # A field that produces NaN is the other half: the trace must record the tick
    # as non-finite and the gate must then close.
    class NanField(nn.Module):
        def forward(self, x):
            return torch.full((x.shape[0], ode.HIDDEN_DIM), float("nan"), dtype=torch.float64)

    broken = ode.NeuralODERegulator()
    broken.field = NanField()
    trace = broken.run(ode.synthetic_ticks(ticks=4, seed=2))
    assert trace.nan_events > 0
    assert not trace.nan_free
    decision = compose(
        semvec_from_scores(1.0, 1.0, 1.0, 0.9), (0.0, 0.0, 0.0, 0.0), ode=trace.readout(0)
    )
    assert decision.g == 0.0 and decision.sensory_mask is True
    assert decision.route.value == "DMN"


def test_rejection_proxy_reads_extra_step_attempts():
    """One accepted step costs 7 evals (first) then 6; the proxy counts the rest."""

    def trace(evals):
        ticks = len(evals)
        return ode.Trace(
            h=torch.zeros(ticks, ode.HIDDEN_DIM, dtype=torch.float64),
            h_norm=torch.zeros(ticks, dtype=torch.float64),
            load_pred=torch.zeros(ticks, ode.LOAD_DIM, dtype=torch.float64),
            finite=torch.ones(ticks, dtype=torch.bool),
            failed=torch.zeros(ticks, dtype=torch.bool),
            evals_per_tick=tuple(evals),
            clamp_events=0,
            nan_events=0,
        )

    assert ode.rejection_proxy_rate(trace([7, 7, 7])) == 0.0
    assert ode.rejection_proxy_rate(trace([13, 13])) == pytest.approx(1.0)
    assert ode.rejection_proxy_rate(trace([19])) == pytest.approx(2.0)
    assert ode.rejection_proxy_rate(trace([])) == 0.0


def test_load_head_predicts_and_the_accuracy_term_trains(trained_regulator):
    corpus = ode.training_corpus(sequences=2, ticks=40, seed=11)
    first = trained_regulator.run(corpus[0])
    before = trained_regulator.free_energy(first, corpus[0].load)
    assert math.isfinite(before) and before >= 0.0

    history = trained_regulator.fit(corpus, steps=6, lr=0.01)
    after = trained_regulator.free_energy(trained_regulator.run(corpus[0]), corpus[0].load)
    assert math.isfinite(after)
    assert after <= before, f"training did not reduce the accuracy term ({before} -> {after})"
    assert history["steps"] == 6


def test_weights_round_trip_through_the_state_dict(short_inputs):
    """A trained regulator must be persistable: the training unit saves what this
    unit trains, so the round trip is part of the interface rather than a nicety."""

    first = ode.NeuralODERegulator()
    first.fit(ode.training_corpus(sequences=1, ticks=20, seed=3), steps=2, lr=0.01)
    second = ode.NeuralODERegulator()
    assert not torch.equal(first.field[0].weight, second.field[0].weight)
    second.load_state_dict(first.state_dict())
    assert torch.equal(first.field[0].weight, second.field[0].weight)
    assert torch.equal(first.load_head.bias, second.load_head.bias)
    a, b = first.run(short_inputs), second.run(short_inputs)
    assert torch.equal(a.h, b.h)
    assert torch.equal(first.predict_load(a.h[:5]), second.predict_load(b.h[:5]))


def test_single_tick_path_returns_a_readout():
    regulator = ode.NeuralODERegulator()
    inputs = ode.synthetic_ticks(ticks=1, seed=4)
    readout, state = regulator.tick(inputs)
    assert readout.finite
    assert readout.h.shape == (ode.HIDDEN_DIM,)
    assert readout.load_pred.shape == (ode.LOAD_DIM,)
    assert state.shape == (ode.HIDDEN_DIM,)
    # Feeding the state back is what the orchestrator does between ticks.
    readout2, _ = regulator.tick(ode.synthetic_ticks(ticks=1, seed=5), h=state)
    assert readout2.finite


def test_single_tick_rejects_a_long_batch():
    regulator = ode.NeuralODERegulator()
    with pytest.raises(ValueError):
        regulator.tick(ode.synthetic_ticks(ticks=3, seed=1))


def test_constructing_the_regulator_does_not_move_the_global_rng():
    before = torch.get_rng_state().clone()
    ode.NeuralODERegulator()
    assert torch.equal(before, torch.get_rng_state())


def test_batched_trajectories_are_independent_of_the_batch(short_inputs):
    regulator = ode.NeuralODERegulator()
    single = regulator.run(short_inputs)
    stacked = torch.cat(
        [torch.zeros(1, ode.HIDDEN_DIM, dtype=torch.float64)] * 3, dim=0
    )
    batched = regulator.run(short_inputs, h0=stacked)
    assert batched.h.shape[1] == 3
    for index in range(3):
        assert torch.allclose(batched.h[:, index], single.h, atol=1e-9)
