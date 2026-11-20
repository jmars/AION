"""The SN switch: attention ``a``, the allostatic setpoint ``S``, the collapse guard ``c``.

THE MODEL, BOUND.  The human's published dynamical model — ``archive/self-
application-common-source/paper.md`` §2 equations, ``source/jmars-dpdr-public-
f271f60/dpdr/dpdr/model.py:105-123`` — is a five-state account of self-
regulation whose failure mode is a self-referential attention collapse
(``dpdr/README.md``).  Three of its five states are BOUND here to real signals
of this loop; the other two (the generator ``G``, the reducer demand ``D``, the
adaptive gain ``g``) are NOT duplicated, because Aion already has its own
generator health, load and head fit, and the switch reads the loop as it is
(the design's §0 table, ``real/dpdr-sn-DESIGN.md``):

======  =====================  =================================================
model   meaning                Aion signal (measured, see the notes below)
======  =====================  =================================================
a(t)    attentional focus      THIS STATE. 0 = fully external, 1 = fully inward.
        (0 ext, 1 int)         The MODE is ``a`` plus hysteresis — not a flag.
S(t)    allostatic setpoint    THIS STATE. Tracks externality (1−a) at τS = 100
                               ticks (a session); chronic inward life drains it.
c       cannibalization guard  THIS STATE, from the loop's OWN free energy F
                               (``training/free_energy.py``), behind a standing
                               floor: the armed configuration.
u_ext   external demand        the crossings' salience sum this tick
                               (``interface.thalamus`` — what the relay drained).
a_hold  the inward drive       the working set's own-tail fraction: how much of
                               the loop's DIET is its own emissions
                               (``dmn/generator.SubjectWorkingSet``).
E       error D−G              the free-energy meter's own per-tick reading.
======  =====================  =================================================

AROUSAL IS NOT THIS.  ``a`` is the DIRECTION of attention; arousal
(``interface.thalamus.arousal_of`` / ``ease_arousal``, ledger's 4ce3c64) is its
DEPTH.  They are distinct quantities with distinct timescales, and this module
neither reads nor writes arousal: nothing here touches ``World.arousal``.  A
quiet run and a captured run both hold arousal at 0.000 (measured: no crossings,
so the ease decays) while ``a`` goes 0.000 → 0.723 — that is the separation, and
``tests/regulator/test_sn.py`` asserts it.

THE EQUATIONS, with the paper's functional forms.  The tick is a zero-order hold
(the same discipline ``regulator/ode.py`` uses for its ZOH input), and both
integrated rows are AFFINE in their own state when the tick's inputs are held —
so each tick is integrated in CLOSED FORM, exactly, with no step size, no
stiffness and no overshoot::

    c   = σc · max(0, tanh((F − Θeff_reg)/w)),  Θeff_reg = max(Θ·S/S_rest, FLOOR)
    A   = κin·(h + χ·c),   B = κext·u_ext + ρa
    da/dt = A·(1−a) − B·a          ⇒  a' = a_eq + (a − a_eq)·exp(−(A+B))
                                      a_eq = A/(A+B)
    dS/dt = (1/τS)[k_s·((1−a) − S) − λS·(S − S_rest)]   ⇒ the same closed form.

The paper integrates continuous time with RK45; this integrates one tick with the
input held, which is the only honest thing a tick-counted loop can do (the
NO-WALL-CLOCK law: a tick is the unit, nothing here reads a clock).

THE DEVIATIONS (D-style, the paper's own discipline: it documented five of its
own, ``dpdr/README.md:46-70``).  Each is recorded with the measurement that
forced it; none is silent.

D1. ``a_hold`` IS MEASURED, NOT SCRIPTED, AND ITS UNITS ARE AION'S.  The
    model's ``a_hold`` is an exogenous schedule: a magnitude in [0, 1] whose
    baseline is 0 (rest is outward-biased — ρa relaxes ``a`` to 0) and whose
    canonical inward episode is 0.9 (``dpdr/events.py``; gates G2/G2b).  Aion's
    own-tail fraction is a SHARE of the working set, never 0 at rest (the loop's
    tail is always in there) and never near 1 at rest either.  MEASURED (200
    ticks, CPU tier): a rich diet (the level-2 store feeding the set) reads
    0.250 while the set fills and 0.143 once it is full — the fill artifact,
    since the tail is ONE entry and k grows to capacity — a diet of nothing but
    the loop and the person it met reads 0.333–0.500, and a diet with nothing
    but the loop's own tail reads 1.000.  So the model's magnitude is recovered
    by a RANGE normalisation with its own anchor, exactly the discipline the
    paper applies to S (``Θeff = Θ·S/S_rest``)::

        h = A_HOLD_CANONICAL · clip01((own_tail − OWN_TAIL_REST) / (1 − OWN_TAIL_REST))

    The zero sits at the TOP of the healthy range (0.250), because a share the
    healthy loop already reaches must move the switch not at all; the span is
    the rest of the range; and the anchor is the paper's OWN canonical episode,
    0.9.  So the mapping says: Aion's healthy diet is the model's baseline, and
    a diet that is nothing but the loop's own tail IS the model's canonical
    sustained inward hold — which is the honest identification, since both are
    "the loop with nothing external to think about".

D2. κin, κext, ρa, χ, k_s, λS, σc, Θ's width: THE PAPER'S VALUES, UNCHANGED.
    D1 does the unit conversion (the paper's own technique for S), so no
    coupling needed retuning: at the paper's κin = 1.5 the reachable equilibria
    are a* = 0.000 (the healthy diet), 0.272 and 0.529 (a poor but non-empty
    diet: lawful, and NOT the interior — the switch is about capture, not about
    quiet) and 0.771 (nothing but the loop's own tail: the interior, 0.12 above
    the band).

D3. THE STANDING EXTERNAL DEMAND IS SMALL (0.05), AND THAT IS A FINDING.  The
    design keeps the armed paper's standing intake — the thalamus edge runs
    every tick, so the loop is never a closed system.  But the deep paper
    measured that a standing demand of u_ext = 0.3 ALONE prevents collapse
    (§4.10's "two independent protections, either sufficient"), and Aion's
    design REQUIRES the internal mode to be reachable (G2).  A 0.3 standing
    demand would therefore delete G2 by construction.  Aion's standing demand is
    the world's own sensory edge, which carries no novelty and no urgency — it
    is presence, not demand — and 0.05 is the value at which the crossing-free
    capture still reaches the band (a* = 0.771) while the rest state is
    untouched (h = 0 there, so the standing term cannot lift ``a`` at all).

D4. THE GUARD READS ``F`` ONE TICK LATE, AND THE FLOOR IS SET FROM AION'S OWN
    F.  F is the meter's reading of a tick's OWN envelopes, so it does not exist
    until the tick is over, while the routing decision happens inside the tick.
    ``c`` therefore reads the PREVIOUS tick's F — a one-tick lag on a term whose
    own time constants are τS = 100 (a session) and an EMA of α = 0.1.  The
    threshold is in AION'S units: MEASURED (200 ticks) healthy F settles 1.37
    with a 200-tick maximum of 1.683, so Θ = 1.8 sits above the healthy band;
    the pre-armed FLOOR is 2·Θ = 3.6, which is Θeff at rest (S → 1 there), i.e.
    the healthy threshold HELD — and the worst self-referential diet Aion has
    measured peaks at F = 3.393, below it.  "The trigger never lands" is
    therefore a measured margin (0.207), not a promise.

D5. THE PAPER'S THIRD COUPLING (``χ·c``) IS RETAINED, so the model's positive
    feedback still exists structurally: with the floor held, ``c`` never leaves
    0 and the term is inert (the armed configuration); with the floor removed it
    fires and the capture deepens.  ``tests/regulator/test_sn.py`` measures BOTH
    halves, so a guard that could never fire is not mistaken for one that does.

WHAT THIS MODULE IS NOT.  It is not a gate and it does not gate anything: the
mode is ROUTING (which stream the loop's own words go to).  A ``c`` crossing the
trip level is a DIVERGENCE-CLASS event — named, counted, dumped by the world's
own divergence monitor — never a refusal.  And it is not a self-model: ``a``,
``S`` and ``c`` are loop-internal state of THIS session (a physiological
variable), never persisted, never re-derived from a prompt (the restore-never-
reconstruct law, nothing here writes the store).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "BAND_HI",
    "BAND_LO",
    "FLOOR",
    "MODE_EXTERNAL",
    "MODE_INTERNAL",
    "A_HOLD_CANONICAL",
    "OWN_TAIL_REST",
    "SN_TRIP_LEVEL",
    "SnParams",
    "SnReading",
    "SnSwitch",
    "THETA",
]

#: The two modes. They are ROUTING, not a boolean about the agent: ``internal``
#: means the loop's own words are inner speech (telemetry) and the reply route is
#: closed; ``external`` means an addressed composition may be spoken aloud.
MODE_EXTERNAL = "external"
MODE_INTERNAL = "internal"

#: MEASURED, 200 ticks, CPU tier: the healthy working set's own-tail fraction
#: (level-2 store feeding the set) reads 0.250 while the set fills and 0.143 once
#: full; a diet of nothing but the loop's own tail reads 1.000. D1's normalisation
#: puts the model's zero at the TOP of the healthy range -- a share the healthy
#: loop already reaches moves nothing.
OWN_TAIL_REST = 0.25

#: The paper's canonical sustained inward hold (``dpdr/events.py``: a_hold 0.9 for
#: the G2 episode). D1 maps Aion's reachable diet range onto it.
A_HOLD_CANONICAL = 0.9

#: Aion's F units (D4). Θ sits above the measured healthy band; the FLOOR is the
#: rest threshold held (2·Θ, because Θeff = Θ·S/S_rest and S → 1 at rest).
THETA = 1.8
FLOOR = 2.0 * THETA

#: The hysteresis band on ``a``: enter INTERNAL at BAND_HI, leave at BAND_LO. The
#: measured equilibria are 0.000 (rest) and 0.723 (capture), so the band is a
#: property of the two states rather than a tuning knob about either.
BAND_HI = 0.65
BAND_LO = 0.55

#: A ``c`` at or above this is a divergence-class event (the world's monitor
#: names, counts and dumps it). It is NOT a refusal and NOT a gate.
SN_TRIP_LEVEL = 0.5


def _clip01(value: float) -> float:
    if not math.isfinite(value):
        return 0.0
    return 0.0 if value < 0.0 else 1.0 if value > 1.0 else value


def _affine_step(state: float, drive: float, decay: float, dt: float) -> float:
    """One exact step of ``dx/dt = drive − decay·x``.

    Both rows of this module are affine in their own state once the tick's inputs
    are held: the attention equation is ``da/dt = A − (A + B)·a`` and the setpoint
    is ``dS/dt = (c0 − (k_s + λS)·S)/τS``. With the coefficients held over the tick
    this is the closed-form solution, which is why ``a`` and ``S`` are bounded by
    construction and no step size is ever chosen (the ZOH discipline of
    ``regulator/ode.py``, applied to a two-state system instead of a field).
    """

    rate = decay * dt
    if decay <= 0.0 or rate <= 0.0:
        return _clip01(state + drive * dt)
    equilibrium = drive / decay
    return equilibrium + (state - equilibrium) * math.exp(-rate)


@dataclass(frozen=True)
class SnParams:
    """Every constant, with the units it is in and where it came from.

    The paper's own tuned values are kept unless a deviation says otherwise
    (module docstring D1-D5); each kept value cites the file it is frozen in.
    """

    # -- the paper's time constants (dpdr/model.py:24-28) ------------------- #
    tau_a: float = 1.0          # attention: fastest
    tau_S: float = 100.0        # allostatic setpoint: a session of ticks
    # -- the attention equation (dpdr/model.py:105-123) --------------------- #
    k_in: float = 1.5           # the paper's own coupling (D2: unchanged)
    chi: float = 1.0            # the capture feedback on a, kept (D5)
    k_ext: float = 4.0          # the paper's TUNED external pull
    rho_a: float = 0.2          # the paper's TUNED decay: rest is outward-biased
    standing_u_ext: float = 0.05   # D3: presence, not demand
    # -- the setpoint (D3 of the paper: tracks externality, not inwardness) - #
    k_s: float = 0.5            # the paper's TUNED context tracking
    lam_S: float = 0.05
    S_rest: float = 0.5
    S_init: float = 0.8         # the paper's S0
    # -- the collapse guard -------------------------------------------------- #
    theta: float = THETA        # D4: Aion's F units
    w: float = 0.05             # the paper's switch width
    sigma_c: float = 3.0        # the paper's max rate (c clips at 1)
    floor: float = FLOOR        # THE PRE-ARMED STANDING FLOOR (the armed default)
    trip_level: float = SN_TRIP_LEVEL
    # -- the binding (D1) ---------------------------------------------------- #
    own_tail_rest: float = OWN_TAIL_REST
    a_hold_canonical: float = A_HOLD_CANONICAL
    band_hi: float = BAND_HI
    band_lo: float = BAND_LO
    # -- the state's initial condition --------------------------------------- #
    a_init: float = 0.0         # rest IS outward-biased: the mode starts external

    def hold(self, own_tail: float) -> float:
        """The model's ``a_hold`` from Aion's own-tail fraction (deviation D1).

        Zero at the healthy diet's measured ceiling, the paper's canonical 0.9 at a
        diet that is nothing but the loop's own tail. Both numbers are quoted in
        the module docstring's D1.
        """

        span = _clip01((own_tail - self.own_tail_rest) / (1.0 - self.own_tail_rest))
        return self.a_hold_canonical * span


@dataclass(frozen=True)
class SnReading:
    """One tick of the switch, as the world records and prints it."""

    tick: int
    a: float
    S: float
    c: float
    theta_eff: float
    mode: str
    a_hold: float
    own_tail: float
    u_ext: float
    free_energy: float
    tripped: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "a": round(self.a, 9),
            "S": round(self.S, 9),
            "c": round(self.c, 9),
            "theta_eff": round(self.theta_eff, 9),
            "mode": self.mode,
            "a_hold": round(self.a_hold, 9),
            "own_tail": round(self.own_tail, 9),
            "u_ext": round(self.u_ext, 9),
            "F": round(self.free_energy, 9),
            "tripped": self.tripped,
        }

    def as_line(self) -> str:
        return (
            f"tick={self.tick:4d} mode={self.mode:8s} a={self.a:.4f} S={self.S:.4f} "
            f"c={self.c:.4f} Θeff={self.theta_eff:.3f} (own-tail {self.own_tail:.3f}, "
            f"h={self.a_hold:.3f}, u_ext={self.u_ext:.3f}, F={self.free_energy:.3f})"
        )


class SnSwitch:
    """The a/S/c subsystem: one stateful object, one step per tick, no clock.

    ``step`` is the whole interface. Everything else is a read: the world hands it
    this tick's two signals (the crossings' salience sum and the working set's
    own-tail fraction) plus the meter's last free-energy reading, and gets back
    the tick's reading — including the MODE the renderer routes by.
    """

    def __init__(self, params: SnParams | None = None, *, tick: int = 0) -> None:
        self.params = params or SnParams()
        self.a = float(self.params.a_init)
        self.S = float(self.params.S_init)
        self.c = 0.0
        self.mode = MODE_EXTERNAL
        self.tick = int(tick)
        #: The whole trace, bounded (the state is 3 numbers; the record cannot grow).
        self.readings: list[SnReading] = []
        #: Counters the world's monitor and the gates read.
        self.steps = 0
        self.c_max = 0.0
        self.trips = 0
        self.internal_ticks = 0
        self.external_ticks = 0
        self.escapes = 0

    # -- one tick --------------------------------------------------------- #
    def step(self, tick: int, *, own_tail: float, u_ext: float,
             free_energy: float, dt: float = 1.0) -> SnReading:
        """Integrate one tick and return its reading.

        ``u_ext`` is the CROSSINGS' salience sum for this tick; the standing
        demand (D3) is added here because it belongs to the model's u_ext and not
        to the relay's queue. ``free_energy`` is the meter's last reading (D4: one
        tick late, structurally). ``own_tail`` is the working-set getter's
        fraction, in [0, 1].
        """

        p = self.params
        own_tail = _clip01(own_tail)
        u_ext = max(0.0, p.standing_u_ext) + max(0.0, float(u_ext))
        f = float(free_energy)
        hold = p.hold(own_tail)

        # 1. THE GUARD, on F, against the FLOORED threshold. c reads the threshold
        #    from the PREVIOUS S: S is what the context tracker has accumulated, and
        #    the switch's belief about it cannot be newer than the state it is.
        theta_eff = max(p.theta * self.S / p.S_rest, p.floor)
        c = p.sigma_c * max(0.0, math.tanh((f - theta_eff) / p.w))
        c = min(1.0, c)

        # 2. ATTENTION. Inward: the self-referential diet plus the capture feedback.
        #    Outward: the crossings, proportional to ``a`` — the more inward the loop
        #    is, the harder the world yanks it out (the model's own asymmetry).
        inflow = p.k_in * (hold + p.chi * c)
        outflow = p.k_ext * u_ext + p.rho_a
        # da/dt = inflow·(1 − a) − outflow·a  =  inflow − (inflow + outflow)·a
        self.a = _affine_step(self.a, inflow, inflow + outflow, dt / p.tau_a)

        # 3. THE SETPOINT. Tracks EXTERNALITY (the paper's D3): chronic inward life
        #    drags it down, which is what makes a drained context lower the guard's
        #    threshold in the unfloored model.
        # dS/dt = (1/τS)[k_s·((1−a) − S) − λS·(S − S_rest)], i.e. a constant drive
        # (k_s·(1−a) + λS·S_rest) against a decay of (k_s + λS) — the same shape,
        # different coefficients, which is why the helper takes them separately.
        set_drive = p.k_s * (1.0 - self.a) + p.lam_S * p.S_rest
        set_decay = p.k_s + p.lam_S
        self.S = _affine_step(self.S, set_drive, set_decay, dt / p.tau_S)

        # 4. THE MODE, with HYSTERESIS: a state, not a comparison (a threshold with no
        #    band would chatter at the equilibrium the capture settles on).
        if self.mode is MODE_EXTERNAL and self.a >= p.band_hi:
            self.mode = MODE_INTERNAL
        elif self.mode is MODE_INTERNAL and self.a <= p.band_lo:
            self.mode = MODE_EXTERNAL
            self.escapes += 1

        self.c = c
        self.tick = int(tick)
        self.steps += 1
        self.c_max = max(self.c_max, c)
        tripped = bool(c >= p.trip_level)
        if tripped:
            self.trips += 1
        if self.mode is MODE_INTERNAL:
            self.internal_ticks += 1
        else:
            self.external_ticks += 1

        reading = SnReading(
            tick=int(tick), a=self.a, S=self.S, c=c, theta_eff=theta_eff,
            mode=self.mode, a_hold=hold, own_tail=own_tail, u_ext=u_ext,
            free_energy=f, tripped=tripped,
        )
        self.readings.append(reading)
        del self.readings[:-4 * 128]        # bounded: the record cannot grow (P33/P34)
        return reading

    # -- reads ------------------------------------------------------------ #
    @property
    def internal(self) -> bool:
        """Whether the loop's own words are inner speech (routing reads THIS)."""

        return self.mode is MODE_INTERNAL

    def summary(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "a": round(self.a, 9),
            "S": round(self.S, 9),
            "c": round(self.c, 9),
            "c_max": round(self.c_max, 9),
            "steps": self.steps,
            "trips": self.trips,
            "internal_ticks": self.internal_ticks,
            "external_ticks": self.external_ticks,
            "escapes": self.escapes,
            "floor": self.params.floor,
            "theta": self.params.theta,
        }

    def as_lines(self) -> list[str]:
        s = self.summary()
        return [
            f"  the SN switch: mode {s['mode']}, a {s['a']:.4f}, S {s['S']:.4f}, "
            f"c {s['c']:.4f} (max {s['c_max']:.4f}, {s['trips']} trip(s) at "
            f"{self.params.trip_level:.2f}); internal {s['internal_ticks']} tick(s), "
            f"external {s['external_ticks']}, {s['escapes']} escape(s) — the floor "
            f"{s['floor']:.2f} vs Θ {s['theta']:.2f} (the armed default: the trigger "
            f"is held at or above what the switch sees)"
        ]
