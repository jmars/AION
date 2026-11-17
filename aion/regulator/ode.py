"""The Neural ODE regulator: continuous state, discrete telemetry, tick readouts.

The architecture the plan fixes (§3, §4 Phase 3) and this file implements:

* a small learnable vector field ``f_theta`` over ``h in R^64``;
* the input ``u = [semvec(3), conf(1), load(4), stimulus(d)]`` held CONSTANT
  between orchestrator ticks -- a zero-order hold, exactly as the plan says;
* ``odeint_adjoint(..., method="dopri5")``, with the step clamped to the tick
  period (``options={"max_step": tick_seconds}``) so the solver RESOLVES each
  ZOH discontinuity instead of stepping over it.  Without that clamp dopri5
  cheerfully integrates through a load spike using the pre-spike value, which is
  not the system the plan describes;
* readouts computed AT tick boundaries from ``h(t)`` -- there are no event
  functions in torchdiffeq, so the boundary grid IS the event mechanism;
* a load-prediction head over ``h``: it predicts the NEXT tick's load, which is
  the free-energy accuracy term, and it is what makes the phase plane mean
  something (a head that predicts the future has to have learned the dynamics);
* input clamps and a load slew limit, because discrete telemetry produces
  stiffness (plan R2);
* a fail-safe: any NaN in ``h`` or in a readout zeroes the state, marks the tick
  failed, and the gate then decides ``g=0, sensory_mask=True, route=DMN``.

What this file does NOT do: it does not decide the route or the cadence.  Those
are the gate's (`aion.regulator.gate`), and the split is the point -- see
:mod:`aion.regulator.gate` for the lexicographic veto.  This file reports the
state the decision is composed from (including whether the state is finite).

Honest note about the effort metric.  torchdiffeq exposes no rejected-step
counter, so the stiffness stress reports a measurable proxy instead:
``evals_per_tick``.  A fresh solve's first accepted step costs seven evaluations
and every accepted step after it costs six, and a REJECTED attempt costs the same
as an accepted one -- so "evaluations beyond the seven a single accepted step
needs, divided by six" is the number of extra attempts the solver spent on that
tick.  :func:`rejection_proxy_rate` computes exactly that, the gate prints it
against the same number for a smooth run through the same code path, and the
alarm is set on the absolute rate (0.5 extra attempts per tick), not on a ratio
that a noisy baseline could flatter.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np
import torch
from torch import nn
from torchdiffeq import odeint, odeint_adjoint

#: Continuous state width (the plan's ``h in R^64``).
HIDDEN_DIM = 64

#: ``u``'s fixed part: novelty, relevance, safety, conf, four load channels.
SEM_DIM = 3
LOAD_DIM = 4
DEFAULT_STIMULUS_DIM = 8

#: ODE time per tick.  Semantic, not wall clock: the solver's horizon is the
#: tick, so a tick that arrives late does not silently change the dynamics.
TICK_SECONDS = 0.05

#: Ticks per ``odeint`` call.  ONE interval per solve is the default because it is
#: the only chunking that resolves every ZOH discontinuity exactly: dopri5 takes
#: adaptive steps of at most one tick, so with a bigger chunk a step can straddle a
#: boundary and sample the NEXT interval's input while integrating the current one.
#: Measured on a one-tick load spike (tests/regulator/test_ode.py): chunk=1 is
#: bit-identical with and without the spike at every earlier tick; chunk>=8 leaks
#: ~2e-4 of the spike backwards.  A larger chunk is ~1.5x faster and is a documented
#: perf trade, available to callers that are not proving ZOH semantics.
CHUNK = 1

#: Solver tolerances.
RTOL = 1e-4
ATOL = 1e-6

#: Bounds that make the adversarial-spike test a test of the clamps.
UNIT_CLAMP = 1.0
STIM_CLAMP = 4.0
#: Maximum change of any load channel between adjacent ticks (plan R2: smoothing
#: the ZOH spike is what keeps dopri5 out of a rejection storm).
LOAD_SLEW = 0.35

#: A fresh solve's first accepted step costs seven f-evaluations (six RK stages
#: plus the FSAL bootstrap); each accepted step after it costs six.
EVALS_PER_FIRST_STEP = 7
EVALS_PER_ACCEPTED_STEP = 6


def u_dim(stimulus_dim: int = DEFAULT_STIMULUS_DIM) -> int:
    return SEM_DIM + 1 + LOAD_DIM + int(stimulus_dim)


# --------------------------------------------------------------------------- #
# Inputs and outputs
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class TickInputs:
    """``T`` ticks of ZOH input, before clamping."""

    semvec: torch.Tensor      # (T, 3)
    conf: torch.Tensor        # (T,)
    load: torch.Tensor        # (T, 4)
    stimulus: torch.Tensor    # (T, d)

    @staticmethod
    def from_values(
        semvec: Sequence[Sequence[float]],
        conf: Sequence[float],
        load: Sequence[Sequence[float]],
        stimulus: Sequence[Sequence[float]],
    ) -> "TickInputs":
        return TickInputs(
            semvec=torch.as_tensor(semvec, dtype=torch.float64),
            conf=torch.as_tensor(conf, dtype=torch.float64),
            load=torch.as_tensor(load, dtype=torch.float64),
            stimulus=torch.as_tensor(stimulus, dtype=torch.float64),
        )

    def __len__(self) -> int:
        return int(self.load.shape[0])

    def matrix(self) -> torch.Tensor:
        """``(T, u_dim)`` laid out exactly as the plan's ``u`` vector."""

        return torch.cat([self.semvec, self.conf.unsqueeze(-1), self.load, self.stimulus], dim=-1)


@dataclass(frozen=True)
class TickReadout:
    """Everything the regulator knows at ONE tick boundary."""

    tick: int
    h: torch.Tensor           # (HIDDEN_DIM,)
    h_norm: float
    load_pred: torch.Tensor   # (LOAD_DIM,) prediction for the NEXT tick
    finite: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "tick": self.tick,
            "h_norm": self.h_norm,
            "load_pred": [float(v) for v in self.load_pred],
            "finite": self.finite,
        }


@dataclass(frozen=True)
class Trace:
    """A whole run's tick-boundary readouts plus what the stress test measures."""

    h: torch.Tensor                 # (T, HIDDEN_DIM) or (T, batch, HIDDEN_DIM)
    h_norm: torch.Tensor            # (T,) or (T, batch)
    load_pred: torch.Tensor         # (T, LOAD_DIM) or (T, batch, LOAD_DIM)
    finite: torch.Tensor            # (T,) bool: the STATE at that boundary is finite
    failed: torch.Tensor            # (T,) bool: the regulator does not believe this tick
    evals_per_tick: tuple[int, ...]
    clamp_events: int
    nan_events: int

    def __len__(self) -> int:
        return int(self.h.shape[0])

    def readout(self, tick: int) -> TickReadout:
        """One tick's readout.  Single-trajectory traces only (batch 1)."""

        h = self.h[tick]
        if h.dim() > 1:
            if h.shape[0] != 1:
                raise ValueError(f"readout() needs batch 1, got {tuple(h.shape)}")
            h = h[0]
        load_pred = self.load_pred[tick]
        if load_pred.dim() > 1:
            if load_pred.shape[0] != 1:
                raise ValueError(f"readout() needs batch 1, got {tuple(load_pred.shape)}")
            load_pred = load_pred[0]
        return TickReadout(
            tick=tick,
            h=h,
            h_norm=float(self.h_norm[tick].reshape(-1)[0]),
            load_pred=load_pred,
            finite=bool(self.finite[tick].reshape(-1)[0]) and not bool(self.failed[tick]),
        )

    @property
    def nan_free(self) -> bool:
        """No tick was rejected by the solver and no readout was poisoned."""

        return not bool(self.failed.any()) and self.nan_events == 0

    def effort(self) -> dict[str, float]:
        """The solver-effort numbers the stiffness gate asserts on."""

        counts = np.asarray(self.evals_per_tick, dtype=float)
        if counts.size == 0:
            return {"mean_evals_per_tick": 0.0, "max_evals_per_tick": 0.0, "min_evals_per_tick": 0.0}
        return {
            "mean_evals_per_tick": float(counts.mean()),
            "max_evals_per_tick": float(counts.max()),
            "min_evals_per_tick": float(counts.min()),
        }


# --------------------------------------------------------------------------- #
# The learnable pieces
# --------------------------------------------------------------------------- #


class _ChunkField(nn.Module):
    """One ZOH chunk: the learnable field plus that chunk's fixed input steps.

    It is an ``nn.Module`` because ``odeint_adjoint`` finds the parameters it must
    differentiate through by walking the module it is given -- a plain closure is
    refused with "func must be an instance of nn.Module".  It also counts its own
    evaluations, which is where the effort metric comes from.
    """

    def __init__(self, field: nn.Module, u: torch.Tensor, grid: torch.Tensor, damping: float) -> None:
        super().__init__()
        self.field = field
        self.u = u                     # (K, u_dim) constant per interval
        self.grid = grid               # (K+1,) tick boundaries
        self.damping = float(damping)
        self.seen: list[int] = []

    def forward(self, t: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        index = int(torch.searchsorted(self.grid, t, right=True).item()) - 1
        index = min(max(index, 0), int(self.u.shape[0]) - 1)
        self.seen.append(index)
        step = self.u[index].unsqueeze(0).expand(h.shape[0], -1)
        return self.field(torch.cat([h, step], dim=-1)) - self.damping * h


class NeuralODERegulator:
    """The ODE regulator: state, solver, load head, clamps and fail-safe."""

    def __init__(
        self,
        *,
        stimulus_dim: int = DEFAULT_STIMULUS_DIM,
        hidden_dim: int = HIDDEN_DIM,
        field_hidden: int = 32,
        seed: int = 20_261_117,
    ) -> None:
        self.stimulus_dim = int(stimulus_dim)
        self.hidden_dim = int(hidden_dim)
        self.input_dim = u_dim(self.stimulus_dim)
        self.seed = int(seed)

        generator = torch.Generator().manual_seed(self.seed)
        # nn.Linear draws from the GLOBAL generator, so the construction runs inside
        # fork_rng: constructing a regulator must not perturb another component's
        # seeded stream.
        with torch.random.fork_rng(devices=[]):
            self.field = nn.Sequential(
                nn.Linear(self.hidden_dim + self.input_dim, field_hidden),
                nn.Tanh(),
                nn.Linear(field_hidden, self.hidden_dim),
            ).to(torch.float64)
            self.load_head = nn.Linear(self.hidden_dim, LOAD_DIM).to(torch.float64)
        for module in (self.field[0], self.field[2], self.load_head):
            bound = 1.0 / (module.in_features ** 0.5)
            with torch.no_grad():
                module.weight.copy_(
                    torch.empty_like(module.weight).uniform_(-bound, bound, generator=generator)
                )
                module.bias.copy_(
                    torch.empty_like(module.bias).uniform_(-bound, bound, generator=generator)
                )
        # A small damping term keeps h from drifting without bound in a run with no
        # training at all: the field is a residual on -h.
        self.damping = 0.5

    def parameters(self) -> Iterable[nn.Parameter]:
        yield from self.field.parameters()
        yield from self.load_head.parameters()

    def state_dict(self) -> dict[str, torch.Tensor]:
        state = {f"field.{key}": value for key, value in self.field.state_dict().items()}
        state.update({f"load_head.{key}": value for key, value in self.load_head.state_dict().items()})
        return state

    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        self.field.load_state_dict(
            {key[len("field."):]: value for key, value in state.items() if key.startswith("field.")}
        )
        self.load_head.load_state_dict(
            {key[len("load_head."):]: value for key, value in state.items() if key.startswith("load_head.")}
        )

    # -- clamps ------------------------------------------------------------ #

    def clamp_inputs(self, inputs: TickInputs) -> tuple[torch.Tensor, int]:
        """Range-clamp and slew-limit ``u``; report how many inputs needed it.

        Non-finite input is telemetry corruption, not a reason to poison the
        solver: it is replaced by the neutral value (0.5 for the unit-bounded
        channels, 0 for the stimulus) and counted.  A NaN ``h`` is a different
        thing entirely -- that is the fail-safe's business, below.

        Gradients do not flow through the clamps (the matrix goes through numpy).
        Inputs are telemetry, not learnable, so that is the honest place for the
        boundary to be.
        """

        raw = inputs.matrix().detach().numpy().astype(np.float64, copy=True)
        events = int(np.count_nonzero(~np.isfinite(raw)))

        unit_end = SEM_DIM + 1 + LOAD_DIM
        load_start = SEM_DIM + 1
        # Corrupted telemetry is replaced by the NEUTRAL value of its band (0.5),
        # never by the optimistic one: "I do not know the load" must not read as
        # "load is zero" and admit work.
        unit = np.nan_to_num(raw[:, :unit_end], nan=0.5, posinf=UNIT_CLAMP, neginf=0.0)
        clipped = np.clip(unit, 0.0, UNIT_CLAMP)
        events += int(np.count_nonzero(clipped != unit))
        matrix = raw
        matrix[:, :unit_end] = clipped

        stim = np.nan_to_num(raw[:, unit_end:], nan=0.0, posinf=UNIT_CLAMP * STIM_CLAMP, neginf=-UNIT_CLAMP * STIM_CLAMP)
        clipped_stim = np.clip(stim, -STIM_CLAMP, STIM_CLAMP)
        events += int(np.count_nonzero(clipped_stim != stim))
        matrix[:, unit_end:] = clipped_stim
        previous = matrix[:, load_start:unit_end]
        for tick in range(1, matrix.shape[0]):
            low = previous[tick - 1] - LOAD_SLEW
            high = previous[tick - 1] + LOAD_SLEW
            value = np.clip(previous[tick], low, high)
            events += int(np.count_nonzero(value != previous[tick]))
            previous[tick] = value

        return torch.as_tensor(matrix, dtype=torch.float64), events

    # -- the run ----------------------------------------------------------- #

    def initial_state(self, batch: int = 1) -> torch.Tensor:
        return torch.zeros(int(batch), self.hidden_dim, dtype=torch.float64)

    def predict_load(self, h: torch.Tensor) -> torch.Tensor:
        return self.load_head(h)

    def run(
        self,
        inputs: TickInputs,
        *,
        h0: torch.Tensor | None = None,
        chunk: int = CHUNK,
        collect_effort: bool = True,
        adjoint: bool = False,
    ) -> Trace:
        """Integrate the ZOH input tick by tick; read out at every boundary.

        ``h0`` is ``(HIDDEN_DIM,)`` or ``(batch, HIDDEN_DIM)``.  With a batch, the
        same ZOH inputs drive every trajectory in parallel (the phase-plane grid
        uses this).
        """

        ticks = len(inputs)
        if ticks == 0:
            raise ValueError("run() needs at least one tick")
        u, clamp_events = self.clamp_inputs(inputs)
        if h0 is None:
            h = self.initial_state(1)
        else:
            h = h0.to(torch.float64)
            if h.dim() == 1:
                h = h.unsqueeze(0)
        batch = int(h.shape[0])
        if not torch.isfinite(h).all():
            clamp_events += 1
            h = self.initial_state(batch)

        grid = torch.arange(ticks + 1, dtype=torch.float64) * TICK_SECONDS
        states: list[torch.Tensor] = []
        failed = torch.zeros(ticks, dtype=torch.bool)
        evals: list[int] = [0] * ticks
        nan_events = 0

        integrator = odeint_adjoint if adjoint else odeint
        step = max(1, int(chunk))
        grad_context = torch.enable_grad() if adjoint else torch.no_grad()
        with grad_context:
            for start in range(0, ticks, step):
                stop = min(start + step, ticks)
                field = _ChunkField(
                    self.field, u[start:stop], grid[start : stop + 1], self.damping
                )
                try:
                    solution = integrator(
                        field,
                        h,
                        grid[start : stop + 1],
                        method="dopri5",
                        rtol=RTOL,
                        atol=ATOL,
                        options={"max_step": TICK_SECONDS},
                    )
                except Exception:
                    # The SOLVER gave up (torchdiffeq raises "underflow in dt" when a
                    # NaN field collapses its step to zero).  This is the fail-safe's
                    # other half: a tick the integrator could not take is a tick the
                    # regulator does not believe, so the state is zeroed and the
                    # ticks are recorded as failed.  Narrowing the except here would
                    # mean an unrecoverable run and a gate that never reaches its
                    # 100k-tick assertion.
                    nan_events += stop - start
                    failed[start:stop] = True
                    block = torch.zeros(stop - start, batch, self.hidden_dim, dtype=torch.float64)
                    states.append(block)
                    h = block[-1]
                    continue
                if collect_effort:
                    for index in field.seen:
                        evals[start + index] += 1

                block = solution[1:]                      # (K, batch, H)
                finite = torch.isfinite(block).all(dim=-1)   # (K, batch)
                bad = ~finite.all(dim=-1)                    # (K,)
                if bool(bad.any()):
                    first = int(torch.nonzero(bad, as_tuple=False)[0, 0])
                    nan_events += int((~finite).sum())
                    failed[start + first : stop] = True
                    block = block.clone()
                    block[first:] = 0.0
                    h = block[-1]
                else:
                    h = solution[-1]
                states.append(block)

        stacked = torch.cat(states, dim=0)                # (T, batch, H)
        if batch == 1:
            # The common case is one trajectory; (T, H) reads better than (T, 1, H)
            # and every caller that batches knows it asked for a batch.
            stacked = stacked[:, 0]
            h_norm = torch.linalg.vector_norm(stacked, dim=-1)
            load_pred = self.load_head(stacked)
        else:
            h_norm = torch.linalg.vector_norm(stacked, dim=-1)  # (T, batch)
            load_pred = self.load_head(stacked)                 # (T, batch, D)
        # NOTE: deliberately not detached.  ``run`` is also the forward pass of the
        # accuracy term, so the graph has to survive; callers that want numbers
        # without a graph (the gate's stress and latency paths) run under
        # ``torch.no_grad()``.
        return Trace(
            h=stacked,
            h_norm=h_norm,
            load_pred=load_pred,
            finite=torch.isfinite(stacked).all(dim=-1),
            failed=failed,
            evals_per_tick=tuple(evals),
            clamp_events=clamp_events,
            nan_events=nan_events,
        )

    def tick(
        self,
        inputs: TickInputs,
        *,
        h: torch.Tensor | None = None,
    ) -> tuple[TickReadout, torch.Tensor]:
        """One tick, one readout -- the latency-critical path.

        ``inputs`` may carry exactly one tick (what the orchestrator does) and the
        returned state is what it passes back next tick, so no history is kept.
        """

        if len(inputs) != 1:
            raise ValueError(f"tick() takes exactly one tick, got {len(inputs)}")
        trace = self.run(inputs, h0=h)
        return trace.readout(0), trace.h[0]

    # -- the accuracy term ------------------------------------------------- #

    def load_error(self, trace: Trace, load: torch.Tensor) -> torch.Tensor:
        """``||load_pred(t) - load(t+1)||^2`` averaged: the free-energy accuracy term.

        Predicting the NEXT tick is what makes this a term about the dynamics
        rather than a copy of the input.
        """

        if trace.load_pred.shape[0] < 2:
            raise ValueError("load_error needs at least two ticks")
        target = load[1:].to(torch.float64)
        prediction = trace.load_pred[:-1]
        return ((prediction - target) ** 2).mean()

    def free_energy(self, trace: Trace, load: torch.Tensor) -> float:
        return float(self.load_error(trace, load).detach())

    def fit(
        self,
        sequences: Sequence[TickInputs],
        *,
        steps: int = 12,
        lr: float = 0.01,
    ) -> dict[str, Any]:
        """Train field + load head end to end through the adjoint.

        The objective is the accuracy term only (next-tick load prediction); the
        free-energy *complexity* terms belong to the training unit, not here.  This
        is what gives the phase plane something to be: a head that predicts the
        future has to have learned the load dynamics.
        """

        if not sequences:
            raise ValueError("fit() needs at least one sequence")
        parameters = list(self.parameters())
        optimiser = torch.optim.Adam(parameters, lr=lr)
        losses: list[float] = []
        for step in range(steps):
            inputs = sequences[step % len(sequences)]
            optimiser.zero_grad()
            trace = self.run(inputs, adjoint=True, collect_effort=False)
            loss = self.load_error(trace, inputs.load)
            loss.backward()
            optimiser.step()
            losses.append(float(loss.detach()))
        return {
            "steps": steps,
            "initial_loss": losses[0] if losses else float("nan"),
            "final_loss": losses[-1] if losses else float("nan"),
            "losses": losses,
        }


# --------------------------------------------------------------------------- #
# Synthetic tick sequences (the accuracy term's training set + the stress corpus)
# --------------------------------------------------------------------------- #


def synthetic_ticks(
    *,
    ticks: int,
    seed: int,
    stimulus_dim: int = DEFAULT_STIMULUS_DIM,
    spike_rate: float = 0.0,
    spike_scale: float = 0.0,
    drift: float = 0.02,
) -> TickInputs:
    """A load trajectory with an AR(1) body and optional telemetry spikes.

    ``spike_rate`` is the per-tick probability of a jump and ``spike_scale`` its
    size -- the adversarial-spike corpus is this function with both turned up, so
    the stress test is not a different code path from the training corpus.
    """

    rng = np.random.default_rng(seed)
    load = np.empty((ticks, LOAD_DIM), dtype=np.float64)
    level = rng.uniform(0.35, 0.65, size=LOAD_DIM)
    for tick in range(ticks):
        noise = rng.normal(0.0, drift, size=LOAD_DIM)
        level = np.clip(0.92 * level + 0.08 * rng.uniform(0.2, 0.8, size=LOAD_DIM) + noise, 0.0, 1.0)
        load[tick] = level
        if spike_rate > 0.0 and rng.random() < spike_rate:
            channel = int(rng.integers(0, LOAD_DIM))
            load[tick, channel] = np.clip(
                load[tick, channel] + rng.choice([-1.0, 1.0]) * spike_scale, 0.0, 1.0
            )
    semvec = np.clip(rng.normal(0.55, 0.2, size=(ticks, SEM_DIM)), 0.0, 1.0)
    conf = np.clip(rng.normal(0.7, 0.12, size=ticks), 0.02, 0.98)
    stimulus = np.clip(rng.normal(0.0, 0.5, size=(ticks, stimulus_dim)), -STIM_CLAMP, STIM_CLAMP)
    return TickInputs.from_values(semvec, conf, load, stimulus)


def rejection_proxy_rate(trace: Trace, *, evals_per_step: int = EVALS_PER_ACCEPTED_STEP) -> float:
    """Extra solver step attempts per tick, beyond the one accepted step a tick needs.

    torchdiffeq exposes no rejected-step counter, so this is the measurable proxy
    and it is labelled as one: one accepted dopri5 step costs ``evals_per_step``
    vector-field evaluations, so ``evals_per_tick`` of ``EVALS_PER_FIRST_STEP + k *
    evals_per_step`` means the tick needed ``1 + k`` accepted steps; a rejected
    attempt shows up as the same cost as an accepted one.  The number is therefore
    "how many extra attempts the solver spent per tick", and a smooth run through
    the same code path reports it too (compare the two rather than trusting a
    hard-coded constant).
    """

    counts = np.asarray(trace.evals_per_tick, dtype=float)
    if counts.size == 0:
        return 0.0
    extra = np.maximum(0.0, (counts - EVALS_PER_FIRST_STEP) / float(evals_per_step))
    return float(extra.mean())


def training_corpus(
    *, sequences: int = 3, ticks: int = 100, seed: int = 0, stimulus_dim: int = DEFAULT_STIMULUS_DIM
) -> list[TickInputs]:
    return [
        synthetic_ticks(ticks=ticks, seed=seed + index, stimulus_dim=stimulus_dim)
        for index in range(sequences)
    ]


def adversarial_ticks(
    *, ticks: int = 100_000, seed: int = 7, stimulus_dim: int = DEFAULT_STIMULUS_DIM
) -> TickInputs:
    """The stiffness corpus: dense, large, one-off spikes on every channel."""

    inputs = synthetic_ticks(
        ticks=ticks,
        seed=seed,
        stimulus_dim=stimulus_dim,
        spike_rate=0.02,
        spike_scale=1.0,
        drift=0.05,
    )
    # Raw (pre-clamp) adversarial magnitudes: the clamps are supposed to absorb
    # these, so they must be IN the corpus rather than assumed absent.
    load = inputs.load.clone()
    semvec = inputs.semvec.clone()
    conf = inputs.conf.clone()
    stimulus = inputs.stimulus.clone()
    spikes = torch.zeros(ticks, dtype=torch.bool)
    spikes[torch.arange(0, ticks, 997)] = True
    load[spikes] = torch.tensor([1e6, -1e6, float("nan"), 0.5], dtype=torch.float64)
    semvec[torch.arange(0, ticks, 1501)] = 1e9
    conf[torch.arange(0, ticks, 2003)] = -1e9
    stimulus[torch.arange(0, ticks, 1019)] = 1e7
    return TickInputs(semvec=semvec, conf=conf, load=load, stimulus=stimulus)


__all__ = [
    "ATOL",
    "CHUNK",
    "EVALS_PER_FIRST_STEP",
    "DEFAULT_STIMULUS_DIM",
    "EVALS_PER_ACCEPTED_STEP",
    "HIDDEN_DIM",
    "LOAD_DIM",
    "LOAD_SLEW",
    "NeuralODERegulator",
    "RTOL",
    "SEM_DIM",
    "STIM_CLAMP",
    "TICK_SECONDS",
    "TickInputs",
    "TickReadout",
    "Trace",
    "adversarial_ticks",
    "rejection_proxy_rate",
    "synthetic_ticks",
    "training_corpus",
    "u_dim",
]
