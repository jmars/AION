"""Training the ODE: the accuracy term through the adjoint, on the day's ticks.

The regulator's objective is the plan's accuracy term and nothing else --
``||load_pred(t) - load(t+1)||^2`` -- which is what makes ``fit`` a real training
loop rather than a regulariser with a learning rate. The gate trains on the
SESSION'S OWN telemetry (the ticks the loop produced) and measures the term
before and after; a session that trains on the ticks it then reports on would
prove nothing, so the "before" number is always taken on the untouched weights.

Cost is the constraint, and it is honest to say so: ``odeint_adjoint`` costs
about 0.7 s per step on this box, so the sleep pass runs a handful of steps. The
number that matters is the RATIO (accuracy term after / before), not the tensor
count.
"""

from __future__ import annotations

import time
from typing import Any, Sequence

import torch

from ..regulator.ode import NeuralODERegulator, TickInputs, Trace

__all__ = ["accuracy_term", "fit", "refit_head", "sequences_from_ticks"]


def sequences_from_ticks(
    semvec: Sequence[Sequence[float]],
    conf: Sequence[float],
    load: Sequence[Sequence[float]],
    stimulus: Sequence[Sequence[float]],
    *,
    chunk: int = 32,
) -> list[TickInputs]:
    """Split a session's per-tick inputs into training blocks.

    ``chunk`` is a SEQUENCE length, not the solver's chunk: a trajectory is worth
    training on when the adjoint can see a few ticks of dependence, and the
    regulator's own ``chunk`` (its ZOH boundary resolution) stays at its default
    of 1 so the trace remains the exact one the gate pins.
    """

    ticks = len(load)
    if not (len(semvec) == len(conf) == ticks == len(stimulus)):
        raise ValueError(
            f"sequence lengths differ: semvec={len(semvec)} conf={len(conf)} "
            f"load={ticks} stimulus={len(stimulus)}"
        )
    blocks: list[TickInputs] = []
    for start in range(0, ticks, int(chunk)):
        stop = min(start + int(chunk), ticks)
        if stop - start < 2:
            continue  # load_error needs two ticks to predict the next one
        blocks.append(
            TickInputs.from_values(
                semvec[start:stop], conf[start:stop], load[start:stop], stimulus[start:stop]
            )
        )
    return blocks


def accuracy_term(regulator: NeuralODERegulator, sequence: TickInputs, *,
                  h0: torch.Tensor | None = None) -> float:
    """The free-energy accuracy term on one sequence (no gradients kept)."""

    with torch.no_grad():
        trace: Trace = regulator.run(sequence, h0=h0)
        return regulator.free_energy(trace, sequence.load)


def refit_head(
    regulator: NeuralODERegulator,
    sequences: Sequence[TickInputs],
    *,
    h0: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Ridge least squares for the load head on the field's CURRENT trajectories.

    The head is a linear map from ``h`` to the next tick's load, so the adjoint is
    the wrong tool for it: training a linear readout through a stiff ODE moves the
    FIELD to compensate and makes the readout worse (measured: the accuracy term
    rose by 14x when the head was in the adjoint's parameter list). Field through
    the adjoint, head through least squares -- that is what this pair of functions
    is for.
    """

    xs: list[torch.Tensor] = []
    ys: list[torch.Tensor] = []
    with torch.no_grad():
        for sequence in sequences:
            trace = regulator.run(sequence, h0=h0, collect_effort=False)
            states = trace.h
            if states.dim() > 2:  # pragma: no cover - single trajectory here
                states = states[:, 0]
            xs.append(states[:-1])
            ys.append(sequence.load[1:])
        if not xs:
            return {"samples": 0}
        x = torch.cat(xs, dim=0)
        y = torch.cat(ys, dim=0)
        design = torch.cat([x, torch.ones(x.shape[0], 1, dtype=torch.float64)], dim=1)
        ridge = 1e-6 * torch.eye(design.shape[1], dtype=torch.float64)
        solution = torch.linalg.solve(design.T @ design + ridge, design.T @ y)
        regulator.load_head.weight.copy_(solution[:-1].T)
        regulator.load_head.bias.copy_(solution[-1])
        mse = float(((design @ solution - y) ** 2).mean())
    return {"samples": int(x.shape[0]), "mse": round(mse, 9)}


def fit(
    regulator: NeuralODERegulator,
    sequences: Sequence[TickInputs],
    *,
    steps: int = 6,
    lr: float = 0.01,
    h0: torch.Tensor | None = None,
    train_head: bool = False,
    refit: bool = True,
) -> dict[str, Any]:
    """Train the FIELD through the adjoint, then refit the head by least squares.

    ``train_head=True`` is available and is what NOT to do by default: see
    :func:`refit_head` for the measurement that made it the default.
    """

    if not sequences:
        return {"steps": 0, "sequences": 0}
    before = sum(accuracy_term(regulator, sequence, h0=h0) for sequence in sequences) / len(sequences)
    head_parameters = list(regulator.load_head.parameters())
    if not train_head:
        for parameter in head_parameters:
            parameter.requires_grad_(False)
    started = time.perf_counter()
    try:
        report = regulator.fit(list(sequences), steps=steps, lr=lr)
    finally:
        for parameter in head_parameters:
            parameter.requires_grad_(True)
    head = refit_head(regulator, sequences, h0=h0) if refit else {}
    elapsed = time.perf_counter() - started
    after = sum(accuracy_term(regulator, sequence, h0=h0) for sequence in sequences) / len(sequences)
    return {
        "sequences": len(sequences),
        "steps": int(steps),
        "accuracy_before": round(float(before), 9),
        "accuracy_after": round(float(after), 9),
        "ratio": round(float(after) / float(before), 6) if before else None,
        "initial_loss": report.get("initial_loss"),
        "final_loss": report.get("final_loss"),
        "head": head,
        "elapsed_s": round(elapsed, 3),
    }
