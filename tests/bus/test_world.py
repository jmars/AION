"""The stub world: topology, component determinism, and the 10k-tick golden hash.

The golden hash is the unit's strongest single claim: 10,000 ticks of
DMN->JEV->ODE->CEN->PROLOG->DMN through the real bus produce a trace whose SHA-256
is a committed constant.  It moves if the topology, a channel's admitted set, a
payload shape, a tag, or a component's arithmetic moves -- and it does not move
when nothing moved (no wall clock, no ``uuid4``, no shared RNG stream).
"""

from __future__ import annotations

import asyncio

import pytest

from aion.bus.bus import Bus
from aion.bus.envelope import (
    CandidatePayload,
    Kind,
    Route,
    SemVecPayload,
    is_ground,
    parse_sexpr,
)
from aion.sim.world import (
    StubWorld,
    WorldConfig,
    cen_invariant,
    cen_query,
    dmn_candidate,
    jev_semvec,
    ode_decision,
    run_world,
    stimulus,
)

#: SHA-256 of the canonical envelope trace of 10,000 ticks (seed 20261117).
#:
#: RE-DERIVED, not loosened: the loop's fake Cmd is GONE (the stub published a
#: `(emit slot-N)` CMD on its `effector` edge every tick, which the executor then
#: refused by design -- one refusal per tick and no action underneath it). The
#: channel and its routing rule stay; nothing publishes to it from the stub now, so
#: the trace is exactly one envelope per tick shorter. MEASURED, old -> new: hash
#: 4e8e1aec...b7a6bde2 -> d6392532...aa67dcf8, envelopes GOLDEN_ENVELOPES 58,835 ->
#: 48,835 (delta -10,000 = 1 per tick), the `effector` channel's count 10,000 -> no
#: entries at all, and EVERY other channel's count UNCHANGED (`cen_out` 3,534,
#: `dmn_out` 10,000, `jev_out` 10,000, `ode_state` 11,767, `prolog_out` 1,767,
#: `render` 1,767, `sensory` 10,000) with refusals 0 -- which is what says the move
#: is the removed publish and not the topology, a channel's admitted set or a tag.
#: An earlier re-derivation (the terms channel's removal) is quoted in the history
#: above: 40e5fd8f...26efaa -> 4e8e1aec...b7a6bde2 at 58,835 envelopes unchanged.
GOLDEN_TICKS = 10_000
GOLDEN_HASH = "d6392532764319871bd1220ad60b7b756f2a42a649ff2e4fcae67524aa67dcf8"
GOLDEN_ENVELOPES = 48_835
GOLDEN_COUNTS = {
    "cen_out": 3_534,
    "dmn_out": 10_000,
    "jev_out": 10_000,
    "ode_state": 11_767,
    "prolog_out": 1_767,
    "render": 1_767,
    "sensory": 10_000,
}


# --------------------------------------------------------------------------- #
# components are pure
# --------------------------------------------------------------------------- #


def test_stimulus_is_a_function_of_seed_and_tick():
    assert stimulus(7, 3) == stimulus(7, 3)
    assert stimulus(7, 3) != stimulus(7, 4)
    assert stimulus(7, 3) != stimulus(8, 3)
    assert len(stimulus(7, 3)) == 8
    assert all(0.0 <= value <= 1.0 for value in stimulus(7, 3))


def test_semvec_is_deterministic_and_in_range():
    candidate = CandidatePayload.model_validate(
        dmn_candidate(7, 3, "(invariant genesis)", [1, 2])
    )
    first = jev_semvec(candidate)
    assert first == jev_semvec(candidate)
    assert 0.0 < first["conf"] < 1.0
    for key in ("novelty", "relevance", "safety"):
        assert 0.0 <= first[key] <= 1.0


def test_gate_throttles_with_low_value():
    low = SemVecPayload(novelty=0.1, relevance=0.05, safety=0.05, conf=0.5)
    high = SemVecPayload(novelty=0.1, relevance=1.0, safety=1.0, conf=0.5)
    low_gate = ode_decision(low, epoch=10)
    high_gate = ode_decision(high, epoch=10)
    assert high_gate["g"] > low_gate["g"]
    assert high_gate["tau_ms"] < low_gate["tau_ms"]  # high value is admitted faster
    assert low_gate["route"] is Route.DMN
    assert high_gate["route"] is Route.CEN
    assert low_gate["sensory_mask"] is True
    assert high_gate["sensory_mask"] is False
    assert low_gate["flush"] == [9]
    assert high_gate["flush"] == []


def test_invariant_stays_ground():
    query = cen_query(
        CandidatePayload.model_validate(dmn_candidate(7, 3, "(invariant genesis)", [])), 3
    )
    invariant = cen_invariant({"?what": "held-3"}, 3)
    assert invariant == "(invariant held-3)"
    assert is_ground(parse_sexpr(invariant))
    assert query["goal"] == "(holds tick-3 ?what)"


# --------------------------------------------------------------------------- #
# the topology, observed on the wire
# --------------------------------------------------------------------------- #


def _observe(ticks: int) -> tuple[set[tuple[str, str, str, str]], list]:
    bus = Bus()
    edges: set[tuple[str, str, str, str]] = set()
    seen = []

    def record(channel):
        def callback(envelope):
            edges.add(
                (
                    channel,
                    envelope.src.value,
                    envelope.dst.value,
                    envelope.kind.value,
                )
            )
            seen.append(envelope)

        return callback

    for name in bus.channel_names:
        bus.subscribe(name, record(name))

    world = StubWorld(WorldConfig(ticks=ticks), bus=bus)
    result = asyncio.run(world.run())
    assert result.refusals == 0
    return edges, seen


def test_loop_topology_is_what_the_brief_names():
    edges, _ = _observe(120)
    assert edges == {
        ("sensory", "SENSORY", "ODE", "SENSORY"),
        ("dmn_out", "DMN", "JEV", "CANDIDATE"),
        ("jev_out", "JEV", "ODE", "SEMVEC"),
        ("ode_state", "ODE", "CEN", "GATE_DECISION"),
        ("ode_state", "ODE", "CEN", "CANDIDATE"),
        ("cen_out", "CEN", "PROLOG", "PROLOG_QUERY"),
        ("prolog_out", "PROLOG", "CEN", "PROLOG_RESULT"),
        ("cen_out", "CEN", "DMN", "INVARIANT"),
        ("render", "CEN", "RENDER", "RENDER_TEXT"),
    }


def test_no_restricted_tag_crosses_the_wire_in_the_stub_loop():
    _, seen = _observe(120)
    restricted = {"SELF_WEIGHTS", "ODE_PARAMS", "GUARD_SPEC"}
    denied_dsts = {"EFFECTOR", "PROLOG", "KLAMBDA_INSERT"}
    offenders = [
        envelope
        for envelope in seen
        if envelope.tag.value in restricted and envelope.dst.value in denied_dsts
    ]
    assert offenders == []


def test_every_emitted_invariant_is_ground():
    _, seen = _observe(120)
    invariants = [env for env in seen if env.kind is Kind.INVARIANT]
    assert invariants
    for envelope in invariants:
        assert is_ground(parse_sexpr(envelope.payload.sexpr))


def test_a_closed_gate_shortens_the_tick():
    _, seen = _observe(120)
    by_tick: dict[int, int] = {}
    for envelope in seen:
        by_tick[envelope.epoch] = by_tick.get(envelope.epoch, 0) + 1
    counts = sorted(by_tick.values())
    assert counts[0] < counts[-1]
    # closed: sensory, dmn, jev, gate decision; open adds candidate, query,
    # prolog answer, invariant, render. (The Cmd the loop used to publish on
    # `effector` -- one envelope on EVERY tick, open or closed -- is gone: 5/10
    # -> 4/9, measured.)
    assert set(counts) == {4, 9}


# --------------------------------------------------------------------------- #
# the golden hash
# --------------------------------------------------------------------------- #


def test_10k_tick_trace_matches_the_golden_hash():
    result = run_world(WorldConfig(ticks=GOLDEN_TICKS))
    assert result.envelopes == GOLDEN_ENVELOPES
    assert result.counts == GOLDEN_COUNTS
    assert result.refusals == 0
    assert result.trace_hex == GOLDEN_HASH


def test_10k_tick_trace_reproduces_on_a_second_run():
    first = run_world(WorldConfig(ticks=GOLDEN_TICKS))
    second = run_world(WorldConfig(ticks=GOLDEN_TICKS))
    assert first == second
    assert second.trace_hex == GOLDEN_HASH


@pytest.mark.parametrize("ticks", [0, 1, 2])
def test_short_runs_are_well_defined(ticks):
    result = run_world(WorldConfig(ticks=ticks))
    assert result.ticks == ticks
    assert result.refusals == 0


def test_the_hash_is_content_sensitive():
    base = run_world(WorldConfig(ticks=300))
    other = run_world(WorldConfig(ticks=300, seed=20_261_118))
    assert base.trace_hex != other.trace_hex
