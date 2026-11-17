"""Fixtures for the Judge + ODE regulator gate.

Everything here is CPU-only and seeded.  The calibration bundle is built ONCE per
session (~3s) because it trains the head and fits both calibrators; the regulator
fixture is trained briefly, so a unit test never pays the gate's full training
cost.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]      # aion/
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aion.judge import calibration                    # noqa: E402
from aion.regulator import ode                        # noqa: E402


@pytest.fixture(scope="session")
def bundle():
    """Train once, measure both calibrators once, share the numbers."""

    return calibration.build(seed=0)


@pytest.fixture(scope="session")
def trained_regulator() -> ode.NeuralODERegulator:
    regulator = ode.NeuralODERegulator()
    regulator.fit(ode.training_corpus(sequences=2, ticks=40, seed=11), steps=6, lr=0.01)
    return regulator


@pytest.fixture(scope="session")
def short_inputs() -> ode.TickInputs:
    return ode.synthetic_ticks(ticks=60, seed=1)
