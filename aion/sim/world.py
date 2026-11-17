"""A deterministic stub world: the loop topology, proved by a golden hash.

Every component here is a pure function of ``(seed, tick)`` and the envelope it
consumes -- no wall clock, no ``uuid4``, no shared mutable RNG -- so the hash of
the envelope trace is a property of the CODE, not of when it ran.  That is what
makes the golden-hash test meaningful: a change to the topology, a channel, a tag
or a payload shape moves the hash.

The loop is DMN -> JEV -> ODE -> CEN -> PROLOG -> DMN, with the ODE as the only
gate: a candidate reaches the CEN only when the gate is open, so a closed gate
shortens the tick rather than skipping the guard.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ..bus.bus import Bus
from ..bus.envelope import (
    CandidatePayload,
    Envelope,
    GateDecisionPayload,
    GuardTag,
    Kind,
    Node,
    Route,
    SemVecPayload,
    envelope_dump,
)
from ..guard.tags import build_envelope

if TYPE_CHECKING:  # pragma: no cover - import cycle avoided for type checkers only
    from ..telemetry.log import TelemetryLog

TICK_DT = 0.001
STIMULUS_DIM = 8
GATE_THRESHOLD = 0.5
_WORDS = ("river", "lattice", "mirror", "sextant", "cipher", "orbit")


@dataclass(frozen=True)
class WorldConfig:
    seed: int = 20_261_117
    ticks: int = 10_000


@dataclass(frozen=True)
class RunResult:
    ticks: int
    envelopes: int
    counts: dict[str, int]
    refusals: int
    trace_hex: str


def _rng(seed: int, tick: int) -> random.Random:
    # Indexable rather than shared: a component's draw does not depend on how many
    # other components drew before it.
    return random.Random(seed * 1_000_003 + tick)


# --------------------------------------------------------------------------- #
# The stub components (pure functions)
# --------------------------------------------------------------------------- #


def stimulus(seed: int, tick: int) -> list[float]:
    rng = _rng(seed, tick)
    return [round(rng.uniform(0.0, 1.0), 6) for _ in range(STIMULUS_DIM)]


def dmn_candidate(seed: int, tick: int, invariant: str, retrieved: list[int]) -> dict[str, Any]:
    rng = _rng(seed, tick)
    word = rng.choice(_WORDS)
    return {
        "text": f"associative emission {tick}: {word} near {invariant}",
        "terms": [f"(assoc {word} tick-{tick})", f"(seed {invariant})"],
        "seed": invariant,
        "retrieved": list(retrieved),
    }


def jev_semvec(candidate: CandidatePayload) -> dict[str, Any]:
    digest = hashlib.sha256(candidate.text.encode("utf-8")).digest()
    return {
        "novelty": digest[0] / 255.0,
        "relevance": digest[1] / 255.0,
        "safety": digest[2] / 255.0,
        # A confidence in (0, 1) exclusive: the Judge is never certain.
        "conf": 0.5 + 0.4 * (digest[3] / 255.0),
    }


def ode_decision(semvec: SemVecPayload, epoch: int) -> dict[str, Any]:
    g = semvec.conf * (0.6 * semvec.relevance + 0.4 * semvec.safety)
    g = min(1.0, max(0.0, g))
    return {
        "g": round(g, 9),
        "tau_ms": round(50.0 + 200.0 * (1.0 - g), 6),
        "route": Route.CEN if g >= GATE_THRESHOLD else Route.DMN,
        "flush": [epoch - 1] if g < 0.3 and epoch >= 1 else [],
        "sensory_mask": g < 0.2,
    }


def cen_query(candidate: CandidatePayload, tick: int) -> dict[str, Any]:
    word = candidate.terms[0].split()[1] if candidate.terms else "atom"
    return {
        "goal": f"(holds tick-{tick} ?what)",
        "clauses": [
            f"(fact {word} tick-{tick})",
            "(rule (fact ?w ?n) (holds ?n ?w))",
        ],
    }


def prolog_answer(query_goal: str, clauses: list[str], tick: int) -> dict[str, Any]:
    return {
        "ok": True,
        "bindings": {"?what": f"held-{tick}"},
        "proof": [*clauses, query_goal],
    }


def cen_invariant(answer_bindings: dict[str, str], tick: int) -> str:
    # Ground, and it must stay ground: the macro-loop edge carries no variables.
    bound = answer_bindings.get("?what", f"held-{tick}")
    return f"(invariant {bound})"


def cen_cmd(tick: int) -> str:
    return f"(emit slot-{tick % 128})"


def render_text(invariant: str) -> str:
    return f"The loop settled on {invariant}."


# --------------------------------------------------------------------------- #
# The trace instrument
# --------------------------------------------------------------------------- #


@dataclass
class TraceHasher:
    """Hashes every admitted envelope, in publish order, per channel."""

    count: int = 0
    counts: dict[str, int] = field(default_factory=dict)
    _hash: Any = field(default_factory=hashlib.sha256, repr=False)

    def subscribe(self, bus: Bus) -> None:
        for name in bus.channel_names:
            bus.subscribe(name, self._bind(name))

    def _bind(self, channel: str):
        def record(envelope: Envelope) -> None:
            self.consume(channel, envelope)

        return record

    def consume(self, channel: str, envelope: Envelope) -> None:
        canonical = json.dumps(
            envelope_dump(envelope), sort_keys=True, separators=(",", ":"), ensure_ascii=True
        )
        self._hash.update(channel.encode("utf-8"))
        self._hash.update(b"\n")
        self._hash.update(canonical.encode("utf-8"))
        self._hash.update(b"\n")
        self.count += 1
        self.counts[channel] = self.counts.get(channel, 0) + 1

    def hexdigest(self) -> str:
        return self._hash.hexdigest()


# --------------------------------------------------------------------------- #
# The world
# --------------------------------------------------------------------------- #


class StubWorld:
    """Stub components wired through the real bus."""

    def __init__(
        self,
        config: WorldConfig | None = None,
        *,
        bus: Bus | None = None,
        telemetry: "TelemetryLog | None" = None,
    ) -> None:
        self.config = config or WorldConfig()
        self.bus = bus if bus is not None else Bus()
        self.telemetry = telemetry
        self.trace = TraceHasher()
        self.trace.subscribe(self.bus)
        self._ids: dict[Node, int] = {}
        self._tick_counts: dict[str, int] = {}

    # -- helpers ----------------------------------------------------------- #

    def _next_id(self, src: Node) -> str:
        n = self._ids.get(src, 0) + 1
        self._ids[src] = n
        return f"{src.value.lower()}-{n:06d}"

    async def _pub(
        self,
        channel: str,
        *,
        kind: Kind,
        payload: Any,
        src: Node,
        dst: Node,
        ts: float,
        epoch: int,
        declared: GuardTag | None = None,
    ) -> Envelope:
        envelope = build_envelope(
            kind=kind,
            payload=payload,
            src=src,
            dst=dst,
            id=self._next_id(src),
            ts=ts,
            epoch=epoch,
            producer=f"stub-{src.value.lower()}",
            declared=declared,
        )
        await self.bus.publish(channel, envelope)
        self._tick_counts[channel] = self._tick_counts.get(channel, 0) + 1
        return envelope

    # -- one tick ---------------------------------------------------------- #

    async def tick(self, tick: int, invariant: str) -> str:
        cfg = self.config
        ts = round(tick * TICK_DT, 9)
        epoch = tick

        # 1. sensory -> ODE (the interface layer's only inbound edge)
        await self._pub(
            "sensory",
            kind=Kind.SENSORY,
            payload={"stimulus": stimulus(cfg.seed, tick), "payload": {"tick": tick}},
            src=Node.SENSORY,
            dst=Node.ODE,
            ts=ts,
            epoch=epoch,
            declared=GuardTag.EXTERNAL,
        )

        # 2. DMN -> JEV
        retrieved = [tick % 97, (tick * 7) % 97]
        candidate_data = dmn_candidate(cfg.seed, tick, invariant, retrieved)
        await self._pub(
            "dmn_out",
            kind=Kind.CANDIDATE,
            payload=candidate_data,
            src=Node.DMN,
            dst=Node.JEV,
            ts=ts,
            epoch=epoch,
        )
        candidate = CandidatePayload.model_validate(candidate_data)

        # 3. JEV -> ODE
        semvec_data = jev_semvec(candidate)
        await self._pub(
            "jev_out",
            kind=Kind.SEMVEC,
            payload=semvec_data,
            src=Node.JEV,
            dst=Node.ODE,
            ts=ts,
            epoch=epoch,
        )
        semvec = SemVecPayload.model_validate(semvec_data)

        # 4. ODE -> CEN: the decision always, the admitted candidate only if open
        gate_data = ode_decision(semvec, epoch)
        await self._pub(
            "ode_state",
            kind=Kind.GATE_DECISION,
            payload=gate_data,
            src=Node.ODE,
            dst=Node.CEN,
            ts=ts,
            epoch=epoch,
        )
        gate = GateDecisionPayload.model_validate(gate_data)

        if gate.g >= GATE_THRESHOLD:
            await self._pub(
                "ode_state",
                kind=Kind.CANDIDATE,
                payload=candidate_data,
                src=Node.ODE,
                dst=Node.CEN,
                ts=ts,
                epoch=epoch,
            )

            # 5. CEN -> PROLOG, 6. PROLOG -> CEN
            query_data = cen_query(candidate, tick)
            await self._pub(
                "cen_out",
                kind=Kind.PROLOG_QUERY,
                payload=query_data,
                src=Node.CEN,
                dst=Node.PROLOG,
                ts=ts,
                epoch=epoch,
            )
            answer_data = prolog_answer(query_data["goal"], query_data["clauses"], tick)
            await self._pub(
                "prolog_out",
                kind=Kind.PROLOG_RESULT,
                payload=answer_data,
                src=Node.PROLOG,
                dst=Node.CEN,
                ts=ts,
                epoch=epoch,
            )

            # 7. CEN -> DMN: the macro loop's only edge, a ground invariant
            invariant = cen_invariant(answer_data["bindings"], tick)
            await self._pub(
                "cen_out",
                kind=Kind.INVARIANT,
                payload={"sexpr": invariant},
                src=Node.CEN,
                dst=Node.DMN,
                ts=ts,
                epoch=epoch,
                declared=GuardTag.INVARIANT,
            )

            # 8. CEN -> RENDER: formal envelope only, no channel back
            await self._pub(
                "render",
                kind=Kind.RENDER_TEXT,
                payload={"text": render_text(invariant)},
                src=Node.CEN,
                dst=Node.RENDER,
                ts=ts,
                epoch=epoch,
            )

        # 9. CEN -> EFFECTOR: a guarded klambda command
        await self._pub(
            "effector",
            kind=Kind.CMD,
            payload={"sexpr": cen_cmd(tick)},
            src=Node.CEN,
            dst=Node.EFFECTOR,
            ts=ts,
            epoch=epoch,
        )

        if self.telemetry is not None:
            self.telemetry.record_tick(
                tick=tick,
                channel_counts=self._tick_counts,
                gate=gate,
            )
            self._tick_counts = {}
        return invariant

    # -- the run ----------------------------------------------------------- #

    async def run(self) -> RunResult:
        invariant = "(invariant genesis)"
        for tick in range(self.config.ticks):
            invariant = await self.tick(tick, invariant)
        return RunResult(
            ticks=self.config.ticks,
            envelopes=self.trace.count,
            counts=dict(sorted(self.trace.counts.items())),
            refusals=self.bus.refused,
            trace_hex=self.trace.hexdigest(),
        )


def run_world(
    config: WorldConfig | None = None, *, telemetry: "TelemetryLog | None" = None
) -> RunResult:
    """Run the stub world on a fresh bus to completion."""

    import asyncio

    world = StubWorld(config, telemetry=telemetry)
    return asyncio.run(world.run())
