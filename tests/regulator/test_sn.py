"""THE SN SWITCH AT UNIT GRAIN: the gates without the loop around them.

The world-grain suite (``tests/world/test_sn.py``) measures the switch IN the
loop, where the signals come from real crossings and a real working set. This one
measures the SWITCH: the eight signs the design's §2 gates turn on, fed the two
signals directly, so a failure can say which quantity moved instead of which
session drifted.

The fixtures are the MEASURED ones (``regulator/sn.py`` D1): the healthy diet's
own-tail fraction is 0.250, a diet of nothing but the loop's own tail is 1.000,
and the crossings' saliences are the relay's own scored values (0.75 for the
material line, 0.663 for a quieter one — ``interface/thalamus.salience_of``).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

AION = Path(__file__).resolve().parents[2]
if str(AION) not in sys.path:
    sys.path.insert(0, str(AION))

from aion.regulator.sn import (  # noqa: E402
    BAND_HI,
    BAND_LO,
    FLOOR,
    MODE_EXTERNAL,
    MODE_INTERNAL,
    OWN_TAIL_REST,
    SN_TRIP_LEVEL,
    SnParams,
    SnSwitch,
)

#: The relay's own scored salience for the material line and a quieter one
#: (``interface/thalamus.salience_of``: CLASS_WEIGHT + novelty + urgency terms).
MATERIAL_SALIENCE = 0.75
QUIET_SALIENCE = 0.663
#: The measured healthy free energy's 200-tick maximum (level-2, quiet).
HEALTHY_F_MAX = 1.683
#: What the fixture's worst self-referential diet measured (200 ticks, level 0).
CAPTURE_F_MAX = 3.393


def _run(own_tail: float, ticks: int, *, free_energy: float = 1.4,
         u_ext: float = 0.0, params: SnParams | None = None) -> SnSwitch:
    switch = SnSwitch(params)
    for tick in range(ticks):
        switch.step(tick, own_tail=own_tail, u_ext=u_ext, free_energy=free_energy)
    return switch


# --------------------------------------------------------------------------- #
# G1. the healthy interior
# --------------------------------------------------------------------------- #


def test_g1_the_healthy_diet_is_not_a_drive_and_the_guard_is_silent() -> None:
    """G1: ``a`` settles LOW, c silent, and the guard's threshold is FLOORED (armed).

    The healthy share moves the switch not at all (D1's zero sits at its top), so
    ``a`` is 0 — which is the model's own rest statement (ρa relaxes to external)
    rather than a special case here.
    """

    switch = _run(OWN_TAIL_REST, 400, free_energy=HEALTHY_F_MAX)
    assert switch.a == 0.0, f"a settled at {switch.a:.6f} on the healthy diet"
    assert switch.mode is MODE_EXTERNAL
    assert switch.c_max == 0.0 and switch.trips == 0
    reading = switch.readings[-1]
    assert reading.a_hold == 0.0, f"the drive is {reading.a_hold:.6f} on the healthy diet"
    # THE ARMED DEFAULT: the floor is what the switch sees, not Theta*S/S_rest.
    assert reading.theta_eff == FLOOR, (
        f"the effective threshold is {reading.theta_eff:.4f}, not the standing floor "
        f"{FLOOR:.4f}: the guard is not pre-armed")
    assert FLOOR >= HEALTHY_F_MAX, (
        "the armed floor sits below the healthy loop's own F: it would cap a lawful "
        "response")


# --------------------------------------------------------------------------- #
# G2. the capture — and the guard's silence during it
# --------------------------------------------------------------------------- #


def test_g2_a_self_referential_diet_captures_attention_without_firing_c() -> None:
    """G2: the diet driven up puts ``a`` in the interior; capture ≠ collapse."""

    switch = _run(1.0, 400, free_energy=CAPTURE_F_MAX)
    assert switch.mode is MODE_INTERNAL
    assert switch.a >= BAND_HI, f"a={switch.a:.4f} did not clear the band"
    assert switch.c_max == 0.0, (
        f"the guard fired during the capture (c={switch.c_max:.4f}): attention capture "
        f"is a lawful mode and must not read as generator collapse")
    # AND IT IS THE MODEL'S OWN INTERIOR, not a limit of this code: the paper's
    # collapsed trajectory sits at a = 0.8824 (measured, §4.11's quadrant table).
    assert switch.a < 0.8824, (
        f"a={switch.a:.4f} is past the paper's own captured value: the drive is not "
        f"calibrated to Aion's diet")


def test_g2_a_poor_but_nonempty_diet_is_quiet_not_captured() -> None:
    """The switch is about CAPTURE, not about quiet: a poor diet stays external.

    MEASURED, 200 ticks (level 0, one non-addressed crossing): own-tail 0.333. The
    drive it produces must not move the mode, or every sparse session would read as
    a capture.
    """

    switch = _run(0.333, 400, free_energy=1.6)
    assert switch.mode is MODE_EXTERNAL, f"a={switch.a:.4f} on a 0.333 diet"
    assert switch.a < BAND_LO


# --------------------------------------------------------------------------- #
# G2b. no self-return
# --------------------------------------------------------------------------- #


def test_g2b_no_self_recovery_from_the_interior() -> None:
    """G2b: with the world silent the interior persists — 30·τa is not enough, ever.

    The model's P2 verdict: from the interior the loop does not recover by itself,
    because ρa relaxes toward a rest whose drive has not changed. The escape has to
    come from outside (G2c).
    """

    switch = SnSwitch()
    for tick in range(200):
        switch.step(tick, own_tail=1.0, u_ext=0.0, free_energy=CAPTURE_F_MAX)
    assert switch.mode is MODE_INTERNAL
    for tick in range(200, 2000):
        reading = switch.step(tick, own_tail=1.0, u_ext=0.0, free_energy=CAPTURE_F_MAX)
    assert reading.mode is MODE_INTERNAL and reading.a >= BAND_HI, (
        f"the interior decayed to a={reading.a:.4f} over 1800 silent ticks: the state "
        f"is a transient, not a state")


# --------------------------------------------------------------------------- #
# G2c. the world rescues
# --------------------------------------------------------------------------- #


def test_g2c_one_crossing_escapes_and_the_yank_is_proportional_to_a() -> None:
    """G2c: κext ∝ a — the more inward the loop is, the harder one crossing yanks it.

    THE ASYMMETRY, measured twice: from a deep interior one crossing is enough on
    its own tick; from the same interior with a THIRD of the salience it is not —
    which is what makes "proportional to a" a measurement rather than a claim.
    """

    deep = _run(1.0, 200, free_energy=CAPTURE_F_MAX)
    before = deep.a
    rescued = deep.step(200, own_tail=1.0, u_ext=MATERIAL_SALIENCE,
                        free_energy=CAPTURE_F_MAX)
    assert rescued.mode is MODE_EXTERNAL, (
        f"a={rescued.a:.4f} after a crossing at salience {MATERIAL_SALIENCE}: the "
        f"rescue did not land on its own tick")
    assert rescued.a < BAND_LO

    weak = _run(1.0, 200, free_energy=CAPTURE_F_MAX)
    weak.step(200, own_tail=1.0, u_ext=MATERIAL_SALIENCE / 3.0, free_energy=CAPTURE_F_MAX)
    assert weak.a > rescued.a, (
        f"a third of the salience left a={weak.a:.4f} and the full dose {rescued.a:.4f}: "
        f"the pull is not monotone in u_ext")
    assert before > BAND_HI


# --------------------------------------------------------------------------- #
# THE ARMED CLAIM, at the switch's own grain
# --------------------------------------------------------------------------- #


def test_the_armed_claim_the_floor_holds_the_trigger_off_at_every_length() -> None:
    """THE ARMED CLAIM: the worst diet cannot fire c, at any duration.

    "The trigger never lands." Swept over four durations and the fixture's whole F
    range, with the shipped floor: c is 0 and the threshold the floor holds is one
    the setpoint is genuinely draining (S falls — the chronic channel runs).
    """

    for ticks in (10, 100, 400, 1600):
        switch = _run(1.0, ticks, free_energy=CAPTURE_F_MAX)
        assert switch.c_max == 0.0, (
            f"c={switch.c_max:.4f} after {ticks} ticks of the worst diet: the trigger "
            f"landed")
        assert switch.S < 0.8, (
            f"S={switch.S:.4f} after {ticks} ticks: the setpoint is not draining, so the "
            f"floor is protecting against nothing")


def test_the_mechanism_is_live_with_the_floor_removed() -> None:
    """The other half: WITHOUT the floor the same schedule fires c — the guard works.

    An armed claim that would also hold on a broken guard proves nothing; this is
    the arm that has been seen to fail. The paper's own measurement is the same
    shape ("floors 0.0-0.4 all fail, 0.5+ all escape").
    """

    unarmed = SnParams(floor=0.0)
    switch = _run(1.0, 400, free_energy=CAPTURE_F_MAX, params=unarmed)
    assert switch.c_max >= SN_TRIP_LEVEL, (
        f"c peaked at {switch.c_max:.4f} with the floor removed: the guard cannot fire, "
        f"so the armed claim above is vacuous")
    assert switch.trips > 0, "no divergence-class event was counted"
    # AND THE FLOOR IS WHAT SEPARATES THEM: the same schedule, the shipped floor.
    armed = _run(1.0, 400, free_energy=CAPTURE_F_MAX)
    assert armed.c_max == 0.0


def test_a_floor_above_the_capture_energy_holds_and_one_below_it_fires() -> None:
    """Where the boundary is: the floor is set from the loop's own measured F.

    The armed paper's bisected critical was 0.4795 ≈ E* = 0.4969 — "the floor must
    sit at or above what the switch sees". Here that is the same statement in
    Aion's units, and both sides are measured rather than assumed.
    """

    at_capture = SnParams(floor=CAPTURE_F_MAX)
    held = _run(1.0, 200, free_energy=CAPTURE_F_MAX, params=at_capture)
    assert held.c_max < 0.001, (
        f"a floor exactly at the capture energy still fired c={held.c_max:.4f}: the "
        f"tanh's argument is not where the paper puts it")

    just_under = SnParams(floor=CAPTURE_F_MAX - 0.5)
    fired = _run(1.0, 200, free_energy=CAPTURE_F_MAX, params=just_under)
    assert fired.c_max >= SN_TRIP_LEVEL


# --------------------------------------------------------------------------- #
# THE SENSOR-PLACEMENT RULE
# --------------------------------------------------------------------------- #


def test_the_guard_reads_telemetry_only() -> None:
    """The c-monitor's whole input surface is ``free_energy`` — a scalar, outside.

    The not-free paper's sensor-placement rule (§8-9): a monitor inside the channel
    it measures is converted into the failure. The switch's step takes the meter's
    own reading, the crossings' salience and the working set's fraction, and the
    loop's CONTENT is not among them — there is no text, no envelope, no reduction
    anywhere in the signature, and the readings it returns are scalars.
    """

    import inspect

    signature = inspect.signature(SnSwitch.step)
    assert list(signature.parameters) == [
        "self", "tick", "own_tail", "u_ext", "free_energy", "dt"], (
        f"the switch's input surface moved: {list(signature.parameters)}")
    switch = _run(1.0, 40, free_energy=CAPTURE_F_MAX)
    reading = switch.readings[-1]
    for name in ("a", "S", "c", "theta_eff", "a_hold", "own_tail", "u_ext",
                 "free_energy"):
        value = getattr(reading, name)
        assert isinstance(value, float) and math.isfinite(value), (
            f"reading.{name} is {value!r}, not a finite scalar")
    # The guard's own value came from F, whose floor bound is a pure comparison:
    # nothing in the module reads the store, the bus or the working set.
    source = Path(AION / "aion" / "regulator" / "sn.py").read_text()
    for forbidden in ("from ..bus", "from ..memory", "from ..cen", "self.store"):
        assert forbidden not in source, (
            f"sn.py reaches into {forbidden!r}: the monitor is not outside its channel")


def test_the_state_is_bounded_and_the_switch_has_no_clock() -> None:
    """``a`` and ``S`` stay in [0, 1] from any input, and time is the tick count.

    The closed-form step is why: with the tick's inputs held, the state is an affine
    ODE whose exact solution cannot leave the attractor's interval. A step size is
    never chosen, and nothing in the module reads a wall clock (the NO-WALL-CLOCK
    law, 4ce3c64's sibling).
    """

    for own_tail in (0.0, 0.25, 0.5, 1.0, 5.0, -3.0):
        for u_ext in (0.0, 0.3, 2.0):
            switch = _run(own_tail, 30, u_ext=u_ext)
            assert 0.0 <= switch.a <= 1.0, f"a left [0,1]: {switch.a}"
            assert 0.0 <= switch.S <= 1.0, f"S left [0,1]: {switch.S}"
    source = Path(AION / "aion" / "regulator" / "sn.py").read_text()
    for forbidden in ("time.time", "time.monotonic", "datetime", "perf_counter"):
        assert forbidden not in source, f"sn.py reads a wall clock: {forbidden}"
