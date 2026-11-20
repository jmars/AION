"""The ODE regulator: continuous state, ZOH telemetry, and the gate decision.

``ode`` owns the dynamics and the accuracy term; ``gate`` owns the decision and
the lexicographic veto split.  The split is the reason these are two files: the
gate must be provable by monotonicity, and a learned vector field is not.
"""

from .gate import (
    G_FLUSH,
    G_MASK,
    ROUTE_THRESHOLD,
    TAU_MAX_MS,
    TAU_MIN_MS,
    GateDecision,
    PhaseCell,
    admission,
    cadence_ms,
    compose,
    inverted_cells,
    load_mean,
    phase_plane,
    pressure,
    route_for,
    semantic_value,
)
from .sn import (
    MODE_EXTERNAL,
    MODE_INTERNAL,
    SnParams,
    SnReading,
    SnSwitch,
)
from .ode import (
    DEFAULT_STIMULUS_DIM,
    HIDDEN_DIM,
    LOAD_DIM,
    LOAD_SLEW,
    NeuralODERegulator,
    TickInputs,
    TickReadout,
    Trace,
    adversarial_ticks,
    synthetic_ticks,
    training_corpus,
)

__all__ = [
    "DEFAULT_STIMULUS_DIM", "G_FLUSH", "G_MASK", "HIDDEN_DIM", "LOAD_DIM",
    "LOAD_SLEW", "GateDecision", "NeuralODERegulator", "PhaseCell",
    "ROUTE_THRESHOLD", "TAU_MAX_MS", "TAU_MIN_MS", "TickInputs", "TickReadout",
    "Trace", "admission", "adversarial_ticks", "cadence_ms", "compose",
    "inverted_cells", "load_mean", "phase_plane", "pressure", "route_for",
    "MODE_EXTERNAL", "MODE_INTERNAL", "SnParams", "SnReading", "SnSwitch",
    "semantic_value", "synthetic_ticks", "training_corpus",
]
