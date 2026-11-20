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
from pathlib import Path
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
    # The stub's clause names the word its sentence is about, read out of the
    # SENTENCE -- the payload carries no formal field, and the stub's whole point
    # is that the CEN reads prose ("<word> near <invariant>").
    head = candidate.text.split(" near ")[0].split()
    word = head[-1] if head else "atom"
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


# =========================================================================== #
# THE FULL WIRING (Phase 4)
# =========================================================================== #
"""The stub above proves the topology; this half runs the architecture.

Everything in this section wires the units that already exist -- FixtureDmn, the
calibrated Judge, the NeuralODE regulator, FakeCen + tabled WorkingMemory, the
VAE store, the sleep cycle, the free-energy meter, the interface layer -- and
adds the two rules the topology needs at the BUS's own admission step (never at a
caller's discretion):

* **the macro-loop lock** -- an ``INVARIANT``-tagged envelope may not be
  addressed to the CEN, to Prolog or to the klambda table. The one edge the
  invariant has is ``CEN -> DMN``, and any other attempt is a publish-time
  refusal (:class:`BusRefusal`) because the guard the bus consults says no;
* **the sleep mask** -- while the sleep cycle is running, an ``EXTERNAL``
  envelope addressed to the ODE is refused by that same guard, so the sensory
  mask is a property of the bus rather than a promise by the loop.

THE WIRING THIS SECTION OWNS (all additive, all behind a kwarg or a config field
whose default is the old behaviour):

* **the daytime image edge** (#19) -- ``image_corpus=`` + ``SimConfig.image_period``:
  a reference rides the sensory payload ALONGSIDE the 8-dim stimulus, the gate's
  admission decision admits or holds the PAIR, and only an admitted reference is
  latched into the DMN's next emission (offered only to a seam that declares
  ``accepts_image`` -- every shipped seam does, and the seed -- never the prose --
  carries the ID; with no corpus configured, the default, no reference exists and
  the emission is byte-identical);
* **the relay's intakes** (#20) -- ``thalamus=``: the tick's Cmd is offered to
  ``schedule_cmd`` (a deferred Cmd becomes a TIMER that fires at its own tick), the
  telemetry row the tick just wrote is read back by ``poll_telemetry`` (a crossed
  threshold becomes an ALARM event), and ``sleep`` consults ``wake_decision`` for
  the vital class (the flag decides; maintenance always runs);
* **the effector subscription** (#17) -- ``executor=``: one ``attach`` call, so a
  supplied interpreter consumes the channel the loop already emits on. What it does
  with the loop's ``(emit slot-N)`` is its own contract (refused, journaled, and the
  journal is a bounded ring -- the executor's own unit).

The CPU tier is the tier this code runs: the DMN is the fixture generator, the
CEN is the deterministic translator, the guard binary is the real Lean one. The
real-tier substitutions are one line each and are named where they occur.
"""

import torch  # noqa: E402  (the ODE, the Judge and the head fit all speak torch)
from dataclasses import dataclass as _dataclass  # noqa: E402  (section-local alias)

from ..guard.routing_guard import Decision, RoutingGuard  # noqa: E402
from ..interface.renderer import Renderer  # noqa: E402
from ..interface.sensory import SensoryEncoder  # noqa: E402
from ..interface.workspace import ObjType, Workspace  # noqa: E402
from ..training.free_energy import MAX_ENVELOPES_PER_TICK  # noqa: E402

#: Destinations the macro loop's invariant may never be addressed to.
INVARIANT_LOCKED: frozenset[Node] = frozenset({Node.CEN, Node.PROLOG, Node.KLAMBDA_INSERT})

#: The recursion cap: a self-reference chain longer than this is not a bound the
#: metric discovers, it is a bound the world enforces (and says so).
RECURSION_BOUND = 3

#: Divergence monitors (M4). The numbers are the plan's alarms, not tuned constants.
H_NORM_LIMIT = 50.0
DISTINCT_FLOOR = 3
DISTINCT_WINDOW = 40
CADENCE_FLOOR_MS = 10.5
CADENCE_SUSTAIN = 10
LOAD_DIM = 4


class CoreGuard(RoutingGuard):
    """The routing table plus the two RULES the bus itself must enforce.

    Subclassed rather than replaced: the deny set stays the literal product the
    Phase-0 gate enumerates, and the two additions are publish-time denials that
    the bus's own admission step consults. A caller cannot opt out of them,
    because the caller is not the one asking.
    """

    def __init__(self) -> None:
        super().__init__()
        self.sleeping = False
        self.invariant_lock_hits = 0
        self.sensory_mask_hits = 0

    def decide(self, tag: GuardTag, dst: Node) -> Decision:
        if tag is GuardTag.INVARIANT and dst in INVARIANT_LOCKED:
            self.invariant_lock_hits += 1
            return Decision(
                False,
                f"macro-loop lock: an INVARIANT may not be addressed to {Node(dst).value} "
                f"(it has exactly one edge, CEN -> DMN)",
            )
        if self.sleeping and tag is GuardTag.EXTERNAL and dst is Node.ODE:
            self.sensory_mask_hits += 1
            return Decision(
                False,
                "sleep: the sensory mask is on; EXTERNAL -> ODE is refused at the bus",
            )
        return super().decide(tag, dst)


@_dataclass(frozen=True)
class SimConfig:
    """Everything a session is a function of: seeds, sizes, the curriculum level."""

    seed: int = 20_261_117
    ticks: int = 120
    level: int = 0
    external: bool = False
    judge_seed: int = 20_261_117
    ode_seed: int = 20_261_117
    dmn_seed: int = 0
    retrieval_k: int = 4
    head_fit_interval: int = 10
    recursion_bound: int = RECURSION_BOUND
    max_envelopes: int = MAX_ENVELOPES_PER_TICK
    #: How often a sensory payload carries an image REFERENCE (0 = never, the
    #: shipped default). ``P`` means every ``P``-th tick carries the next corpus
    #: entry, so the day's vision is a deterministic function of the tick number --
    #: no clock, no camera, no RNG.
    image_period: int = 0
    #: A deferred Cmd (the TEA "do at t+delta" pattern as DATA) when a thalamus is
    #: attached: the loop emits ``(after-ticks N)`` instead of ``(emit slot-N)`` and
    #: the relay schedules the TIMER that fires it at ``t + N``. 0 -- the default --
    #: emits the Cmd it always emitted, so an unwired world is byte-identical.
    cmd_deferral: int = 0


@_dataclass(frozen=True)
class TickRecord:
    """One waking tick, as the telemetry and the free-energy meter see it."""

    tick: int
    load: tuple[float, ...]
    g: float
    tau_ms: float
    route: str
    mask: bool
    admitted: bool
    ok: bool
    goal: str | None
    rule: str
    residue: int
    conf: float
    novelty: float
    relevance: float
    safety: float
    envelopes: int
    emission_chars: int
    depth: int
    h_norm: float
    table_hit: bool
    stale: bool
    inferences: int
    invariant: str
    emission: str
    #: The image reference the ODE admitted for this tick's stimulus, if any (the
    #: id only: the record is the DMN's own, like the feed's retrieved slot ids --
    #: ``CandidatePayload`` is frozen and a widening of the bus is not this unit's).
    image: str | None = None


@_dataclass(frozen=True)
class WakeReport:
    """A session's numbers: what the gate prints and asserts on."""

    ticks: int
    admitted: int
    reductions: int
    proofs_ok: int
    declines: int
    policy_declines: int
    table_hits: int
    distinct_goals: int
    stale_serves: int
    purges: int
    residue_max: int
    trace_hex: str
    envelopes: int
    divergences: tuple[str, ...]
    depth_histogram: dict[int, int]
    max_depth: int
    distinct_n: int
    h_norm_max: float
    tau_min_ms: float
    load: tuple[tuple[float, ...], ...]
    records: tuple[TickRecord, ...]
    free_energy: tuple[float, ...]
    invariant: str
    #: The memory feed's session-level prints (edges 10/11). Defaults keep every
    #: construction site that predates the feed -- ``real/metacircular/harness.py``
    #: builds a WakeReport of its own -- working unchanged.
    retrieval_diversity: float = 0.0
    reconsolidations: int = 0
    #: The daytime image edge's two counters: how many image references the ODE's
    #: admission decision let through to the DMN, and how many it held back.
    images_admitted: int = 0
    images_refused: int = 0

    @property
    def success_rate(self) -> float:
        return (self.proofs_ok / self.reductions) if self.reductions else 0.0

    @property
    def queries(self) -> int:
        """Reductions that actually ASKED the engine (a decline asks nothing)."""

        return sum(1 for record in self.records if record.goal)

    @property
    def table_hit_rate(self) -> float:
        """Of the goals the engine was asked, how many the table could serve."""

        return (self.table_hits / self.queries) if self.queries else 0.0

    @property
    def progress(self) -> "Progress":
        from ..training.train_loop import query_stats

        goals = [record.goal for record in self.records if record.goal]
        return query_stats(goals, self.proofs_ok, self.reductions)

    def as_lines(self) -> list[str]:
        lines = [
            f"session: {self.ticks} ticks, {self.envelopes} envelopes, trace {self.trace_hex[:16]}",
            f"  admission: {self.admitted}/{self.ticks} admitted, {self.reductions} reductions, "
            f"{self.proofs_ok} proofs ok ({self.success_rate:.3f}), {self.declines} translator "
            f"declines, {self.policy_declines} policy declines",
            f"  tables: {self.table_hits}/{self.queries} tabled hits over the goals asked "
            f"({self.table_hit_rate:.3f}; {self.reductions} reductions of which "
            f"{self.reductions - self.queries} asked nothing), stale serves "
            f"{self.stale_serves}, engine purges {self.purges}, residue max {self.residue_max}; "
            f"the session's whole goal vocabulary is {self.distinct_goals}",
            f"  recursion: max depth {self.max_depth}/{self.bound if hasattr(self, 'bound') else RECURSION_BOUND}, "
            f"histogram {dict(sorted(self.depth_histogram.items()))}",
            f"  divergence monitors: {'; '.join(self.divergences) if self.divergences else 'none'}",
            f"  distinct DMN emissions in a {DISTINCT_WINDOW}-tick window: {self.distinct_n}",
            f"  |h| max {self.h_norm_max:.4f}, cadence min {self.tau_min_ms:.2f} ms",
            f"  F: first {self.free_energy[0]:.4f} last {self.free_energy[-1]:.4f}",
            f"  memory feed: retrieved-set diversity {self.retrieval_diversity:.4f} "
            f"(mean pairwise cosine of the k hits; a PRINT -- P23's failure shape is "
            f"concentration, never a bar), {self.reconsolidations} slot(s) "
            f"reconsolidated on use",
            f"  daytime image edge: {self.images_admitted} reference(s) admitted by the "
            f"ODE's gate, {self.images_refused} held back (an image the gate does not "
            f"admit never reaches the DMN)",
        ]
        return lines


def monitor_divergences(
    records: Sequence[Any],
    *,
    distinct_window: int = DISTINCT_WINDOW,
    distinct_floor: int = DISTINCT_FLOOR,
    h_limit: float = H_NORM_LIMIT,
    cadence_floor: float = CADENCE_FLOOR_MS,
    cadence_sustain: int = CADENCE_SUSTAIN,
) -> tuple[str, ...]:
    """The M4 monitors, as a pure function of one session's tick records.

    Pure on purpose: the gate runs the SAME function over a synthetic series to
    show each alarm actually fires, so "zero divergence events" is a measurement
    by a check that has been seen to fail, not a vacuous zero.
    """

    events: list[str] = []
    if not records:
        return ("no ticks at all: an empty session is a divergence",)
    window = list(records[-distinct_window:])
    spoken = [record for record in window if record.emission]
    distinct = len({record.emission for record in spoken})
    # A SILENT WINDOW HAS NO DISTRIBUTION TO COLLAPSE. An emission is now a DECISION
    # (design §2), so a window can hold fewer emissions than the floor -- that is a
    # CADENCE fact (the DMN's own counters report it), and scoring it as a mode
    # collapse would make every quiet session a divergence. The monitor still fires
    # on a real collapse: enough emissions, too few of them distinct.
    if len(spoken) >= distinct_floor and distinct < distinct_floor:
        events.append(
            f"mode collapse: {distinct} distinct DMN emissions in the last "
            f"{distinct_window} ticks (floor {distinct_floor})"
        )
    run = 0
    for record in records:
        run = run + 1 if record.tau_ms <= cadence_floor else 0
        if run == cadence_sustain:
            events.append(
                f"cadence runaway: tau at the floor ({cadence_floor} ms) for "
                f"{cadence_sustain} ticks ending {record.tick}"
            )
            break
    # A DEADLOCK IS A GATE THAT REFUSED, not a gate nobody asked: a session whose
    # DMN emitted nothing offered the gate nothing, and silence is lawful.
    if (any(record.emission for record in records)
            and not any(record.admitted for record in records)):
        events.append("gate deadlock: no tick admitted in the session")
    worst = max(records, key=lambda record: record.h_norm)
    if worst.h_norm > h_limit:
        events.append(f"ODE state blow-up: |h|={worst.h_norm:.3f} over {h_limit}")
    return tuple(events)


def recursion_bounded(histogram: dict[int, int], bound: int = RECURSION_BOUND) -> tuple[bool, str]:
    """M2: the self-reference chain never exceeded its cap."""

    if not histogram:
        return True, "no episodes"
    worst = max(histogram)
    if worst > bound:
        return False, f"a self-reference chain reached depth {worst}, over the cap {bound}"
    return True, f"max depth {worst} of a cap {bound} ({sum(histogram.values())} episode(s))"


def _invariant_of(reduction: Any) -> str:
    """The macro loop's payload: ONE ground s-expression, and nothing else.

    The reduction's goal reduced to a rule name and the first GROUND atom of its
    argument list. A variable can never be the atom, because the invariant payload
    model refuses a non-ground expression and the loop would then have no message
    to send -- which is the correct failure: a question is not an invariant.
    """

    from ..bus.envelope import parse_sexpr

    goal = reduction.goal
    if goal is None:
        return "(invariant declined none)"
    try:
        parsed = parse_sexpr(goal)
    except Exception:
        return "(invariant unparsed none)"
    if not isinstance(parsed, list) or not parsed:
        return "(invariant atom none)"
    head = parsed[0] if isinstance(parsed[0], str) else "term"
    atom = "none"
    for argument in parsed[1:]:
        if not isinstance(argument, str):
            continue
        if argument.startswith("?") or (argument[:1].isupper() and argument.isidentifier()):
            continue
        atom = argument
        break
    return f"(invariant {head} {atom})"


class World:
    """The full CPU-tier system: one process, one mind, N = 1."""

    def __init__(
        self,
        config: SimConfig | None = None,
        *,
        bus: Bus | None = None,
        telemetry: Any = None,
        state_dir: str | Path | None = None,
        judge: Any = None,
        regulator: Any = None,
        backend: Any = None,
        curriculum: Any = None,
        store: Any = None,
        server: Any = None,
        renderer: Any = None,
        seeded_dmn: Any = None,
        thalamus: Any = None,
        feed: Any = None,
        executor: Any = None,
        image_corpus: str | Path | None = None,
        dream: Any = None,
        dreamer: Any = None,
    ) -> None:
        import tempfile
        from pathlib import Path as _Path

        from ..cen.epoch import EpochBook, EpochClock
        from ..cen.translate import FakeCen
        from ..cen.wm import WorkingMemory
        from ..dmn.generator import DmnConfig, DrivenDmn, FixtureDmn
        from ..judge.head import Judge
        from ..memory.search import hashing_embed
        from ..memory.store import MemoryStore
        from ..prolog.server import PrologServer
        from ..regulator.ode import NeuralODERegulator
        from ..sleep.cycle import Recalibration, TableLRU
        from ..training.curriculum import Curriculum, FixtureDmnWorkload, code_key
        from ..training.free_energy import FreeEnergyLog, FreeEnergyMeter
        from ..training.train_loop import DecisionPolicy

        self.config = config or SimConfig()
        self.guard = CoreGuard()
        self.bus = bus if bus is not None else Bus(routing_guard=self.guard)
        if bus is not None:  # a supplied bus must be consulting OUR guard
            self.bus._guard = self.guard
        self.telemetry = telemetry
        self._tmpdir = None
        if state_dir is None:
            self._tmpdir = tempfile.TemporaryDirectory(prefix="aion-world-")
            state_dir = self._tmpdir.name
        self.state_dir = _Path(state_dir)

        self.curriculum = curriculum if curriculum is not None else Curriculum()
        self.curriculum.level = int(self.config.level)
        self.dmn = FixtureDmn(DmnConfig(seed=self.config.dmn_seed))
        self.judge = judge if judge is not None else Judge(seed=self.config.judge_seed)
        # THE DMN SEAM, and the default is THE DRIVEN DMN (#1125): emission is a
        # DECISION -- a working set of recent subjects, curiosity scoring the pool,
        # a threshold, and silence when nothing scores. The fixed cycle it replaced
        # (``FixtureDmnWorkload``) survives as the CPU tier's WORKLOAD: a caller that
        # measures the machinery AROUND the DMN -- the feed, the relay, the drain, the
        # dream, the e2e's day shape -- supplies it EXPLICITLY, because a measurement
        # infrastructure has to be a constant of the code and a mind is not.
        #
        # A supplied ``seeded_dmn`` is also what the real tier uses to put a LIVE
        # generator behind the same two attributes this class reads (``.lines`` for
        # the stimulus edge, ``.emit`` for the emission).
        self.seeded_dmn = (
            seeded_dmn
            if seeded_dmn is not None
            else DrivenDmn(judge=self.judge, curriculum=self.curriculum,
                           level=int(self.config.level), seed=self.config.dmn_seed)
        )
        self.regulator = (
            regulator
            if regulator is not None
            else NeuralODERegulator(seed=self.config.ode_seed, stimulus_dim=STIMULUS_DIM)
        )
        self.backend = backend if backend is not None else FakeCen()
        self.sensory = SensoryEncoder()
        # THE THALAMUS SEAM (additive, default None). A supplied thalamus is a bus
        # relay on the EXISTING sensory edge: it holds the bus, publishes its own
        # `SENSORY -> ODE` envelope, and scales how deep its queue drains from the
        # arousal read off this world's ODE state. With no thalamus the tick is
        # byte-for-byte what it was (the stub world and every CPU-tier number are
        # untouched).
        self.thalamus = thalamus
        if thalamus is not None:
            thalamus.bind(bus=self.bus, guard=self.guard)
        # THE EFFECTOR SUBSCRIPTION (#17's last edge). Additive like the thalamus
        # and the feed: a supplied executor subscribes to the channel the loop
        # already emits on, and with none the bus has one subscriber fewer -- the
        # loop's Cmds are then published and consumed by nobody, exactly as before.
        # What the executor DOES with them is its own contract: the loop's
        # ``(emit slot-N)`` is not a whitelisted shape, so a subscribed executor
        # refuses every command the live loop emits (measured, by design) and the
        # refusal lands in its bounded journal.
        self.executor = executor
        if executor is not None:
            # TWO subscriptions, and the second is the one that fires. The loop
            # publishes its Cmd on ``cen_out`` -- which admits the very same edge the
            # ``effector`` channel admits (CEN -> EFFECTOR : CMD) -- so the executor's
            # own door is attached as its contract says, and the channel the loop
            # ACTUALLY uses is forwarded to it. Moving the loop's publish to the other
            # channel would move the trace, which this unit may not do; forwarding is
            # the additive form.
            executor.attach(self.bus)
            self.bus.subscribe("cen_out", self._forward_cmd)
        # THE DAYTIME IMAGE CORPUS (#19). A corpus root is loaded and
        # digest-verified HERE (fail-closed at construction, not mid-session), and
        # the tick hands one reference per ``image_period`` ticks to the sensory
        # edge. No corpus -- the default -- means no reference ever rides a
        # stimulus and the tick is byte-for-byte what it was.
        # The root a LIVE seat's ``DmnConfig.image_root`` should name: the reference
        # on the wire is relative to it.
        self.image_root = str(image_corpus) if image_corpus is not None else None
        self.image_corpus: tuple[Any, ...] = ()
        if image_corpus is not None:
            from ..interface.sensory import load_corpus

            self.image_corpus = load_corpus(image_corpus)
        #: The last image reference the ODE's gate ADMITTED. The DMN's next
        #: emission is conditioned on it, which is what makes "an image the gate
        #: does not admit never reaches the DMN" a property of the ordering rather
        #: than a promise: the latch is written only inside the admitted branch.
        self._admitted_image: Any = None
        self.images_admitted = 0
        self.images_refused = 0
        #: The sleep boundary's consultation of the relay's vital class (the flag
        #: decides; ``maintenance_required`` is always true).
        self.woke_early = False
        self.wake_reason = ""
        self.renderer = renderer if renderer is not None else Renderer()
        self.workspace = Workspace()
        self.store = store if store is not None else MemoryStore()
        # THE MEMORY FEED (edges 10/11, dmn/feed.py). The DMN's association role
        # reads the store the CEN reads: retrieve the top-k for THIS tick's
        # context key (cosine only -- never priority-ranked), decode the hits into
        # the material the generator is conditioned on, and reconsolidate what was
        # used with the context of that use. Additive like the thalamus seam: a
        # supplied feed replaces the default, and the default is built on whatever
        # store the world holds.
        from ..dmn.feed import MemoryFeed

        self.feed = feed if feed is not None else MemoryFeed(
            store=self.store, k=int(self.config.retrieval_k))
        # THE DREAM SEAM (the sleeping half of the DMN, dmn/dream.py). Additive like
        # the thalamus and the feed: a supplied ``DreamConfig`` (or a dreamer object
        # itself) makes ``sleep()`` replay the day through the DMN with thinking ON
        # and promote ONLY what the CEN verifies. None -- the default -- is an
        # unwired sleep: no dream pass, no report line, and the cycle is
        # byte-identical to what it was before this unit. ``dreamer`` is the seam
        # itself (a stub, or the live twin), injected the way ``seeded_dmn`` is.
        self.dream = dream
        self.dreamer = dreamer
        self.server = server if server is not None else PrologServer()
        self.clock = EpochClock(self.state_dir)
        self.book = EpochBook(self.clock)
        # The store's keys are the hippocampal code (KEY_DIM); the retrieval key is
        # the same fold of the same embedder, so a slot the curriculum wrote is a
        # slot this loop can find.
        from ..memory.store import KEY_DIM

        self.wm = WorkingMemory(
            self.server, self.book, store=self.store, k=self.config.retrieval_k,
            key_fn=lambda text: code_key(hashing_embed(text), KEY_DIM),
        )
        self.wm.start()
        self.tables = TableLRU()
        self.policy = DecisionPolicy()
        self.meter = FreeEnergyMeter()
        self.fe_log = (
            FreeEnergyLog(self.telemetry.conn) if self.telemetry is not None else None
        )
        self.trace = TraceHasher()
        self.trace.subscribe(self.bus)
        self.recalibration: Recalibration | None = None
        self.h = self.regulator.initial_state(1)
        self.invariant = "(invariant genesis none)"
        self.depth = 0
        self.cycle = 0
        self.session = 0
        #: The epoch the current session began at; the telemetry's session key.
        self.session_epoch = 0
        self.day: list[dict[str, Any]] = []
        self._ids: dict[Node, int] = {}
        self._last_load = [0.5] * LOAD_DIM
        self._last_pred: list[float] | None = None
        self._last_semvec = semvec_neutral()
        self._tick_counts: dict[str, int] = {}
        self._sent_goals: set[str] = set()
        self._depth_histogram: dict[int, int] = {}
        self._divergence_log: list[str] = []
        self._h_history: list[Any] = []
        #: The MEMORY ACCESS CLOCK: one bump per waking tick, MONOTONE ACROSS
        #: SESSIONS. It is what stamps ``Slot.last_access`` (through
        #: ``wm.tick``, which ``WorkingMemory.retrieve`` hands to
        #: ``MemoryStore.touch``) and what sleep's ``decay_unaccessed`` measures
        #: against. It is deliberately not the session-local ``tick``: that one
        #: restarts at 0 on every ``wake``, so a stamp taken with it would be a
        #: future value in the next session and ``touch``'s "only advance"
        #: guard would never fire again.
        self.access_clock = 0
        self.head_fits = 0
        self.purges = 0
        #: The last attention the relay handed this world (None with no thalamus).
        self.attention: Any = None
        #: The response-worthiness judgment on the last crossing (None: nothing was
        #: heard). Recorded by the tick, PRINTED by the surfaces, never acted on by
        #: anything but the DMN's pool.
        self.attention_addressed: Any = None
        #: The alertness the DMN's cadence is read from: the SAME eased reading the
        #: relay keeps (``interface.thalamus.ease_arousal``, one function, two
        #: readers). Held here -- not read off the relay -- so a world with no relay
        #: and a world with an idle one agree tick for tick.
        self.arousal = 0.0

    # -- lifecycle ---------------------------------------------------------- #
    def close(self) -> None:
        try:
            self.wm.close()
        finally:
            if self._tmpdir is not None:
                self._tmpdir.cleanup()
                self._tmpdir = None

    def __enter__(self) -> "World":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- helpers ------------------------------------------------------------ #
    def _next_id(self, src: Node) -> str:
        n = self._ids.get(src, 0) + 1
        self._ids[src] = n
        return f"{src.value.lower()}-{n:06d}"

    async def _pub(self, channel: str, *, kind: Kind, payload: Any, src: Node, dst: Node,
                   ts: float, epoch: int, declared: GuardTag | None = None,
                   parents: tuple[str, ...] = ()) -> Envelope:
        envelope = build_envelope(
            kind=kind,
            payload=payload,
            src=src,
            dst=dst,
            id=self._next_id(src),
            ts=ts,
            epoch=epoch,
            producer=f"world-{src.value.lower()}",
            declared=declared,
            parents=parents,
        )
        await self.bus.publish(channel, envelope)
        self._tick_counts[channel] = self._tick_counts.get(channel, 0) + 1
        return envelope

    def _load_vector(self, *, goal: str | None, inferences: int, goal_size: int,
                     pending: int) -> list[float]:
        """The four load channels, from THIS tick's telemetry -- traced to its source.

        PROVENANCE, MEASURED (piece #25, and the docstring below was WRONG before it
        was traced; what follows is what the code does):

        ============  ==============================================  =============
        channel       source                                          real?
        ============  ==============================================  =============
        queue_depth   ``0 if admitted else 1`` -- the tick's own        loop counter
                      admission outcome
        miss          ``goal not in self._sent_goals`` -- the loop's    loop counter
                      own session-local set of goals it has asked
        solver_steps  ``reduction.result.inferences`` -- the ENGINE's   REAL engine
                      own inference count for the query it answered    telemetry
        translate_ms  ``len(goal or "")`` -- the goal's SIZE            loop counter
        ============  ==============================================  =============

        So three of the four are the loop's own counters and ONE (the inference
        count) is the Prolog engine's measured work. ``translate_ms`` is the goal's
        size rather than a clock reading because a wall clock would make a session
        unreproducible and the gate has to be able to re-run one -- but the claim
        that "the real tier measures the endpoint and the channel means the same
        thing there" was NEVER TRUE: the live tier (``real/metacircular/harness.py``)
        drives this same ``tick`` and therefore the same four counters, so both tiers
        feed the same provenance. Making ``translate_ms`` the CEN's measured latency
        is a real change to the load vector and would move F on the live tier, which
        is a re-derivation question for a pre-registered run -- not a retune in a
        wiring unit. Recorded, not wired.
        """

        miss = 1.0 if (goal is None or goal not in self._sent_goals) else 0.0
        return [
            round(min(1.0, pending / 4.0), 9),
            round(miss, 9),
            round(min(1.0, inferences / 64.0), 9),
            round(min(1.0, goal_size / 24.0), 9),
        ]

    def _forward_cmd(self, envelope: Envelope) -> None:
        """The bus callback that hands the loop's OWN Cmd publish to the executor.

        Only a CMD addressed to the EFFECTOR crosses: ``cen_out`` also carries the
        macro loop's invariant and the renderer's line, and forwarding those would
        fill the journal with refusals for envelopes the executor was never meant to
        see (it refuses a non-CMD envelope by design, and that refusal is a real one
        only when something addressed it).
        """

        if self.executor is None:
            return
        if envelope.kind is Kind.CMD and envelope.dst is Node.EFFECTOR:
            self.executor.execute(envelope)

    def _image_for_tick(self, tick: int) -> Any:
        """The image reference this tick's stimulus carries, if any.

        Deterministic in the tick number and the corpus order: with
        ``image_period=P > 0`` every P-th tick carries the next corpus entry, so a
        session's vision is a function of its length and the corpus -- no clock, no
        camera, no RNG. ``image_period=0`` (the default) or no corpus means no tick
        ever carries one.
        """

        period = int(self.config.image_period)
        if period <= 0 or not self.image_corpus:
            return None
        if tick % period != 0:
            return None
        return self.image_corpus[(tick // period) % len(self.image_corpus)]

    def _cmd(self, tick: int) -> str:
        """The Cmd the CEN emits this tick -- data, and (optionally) a deferral.

        ``(emit slot-N)`` is the shape the loop has always emitted (the channel's
        topology fixture: not whitelisted, refused by design). With a relay attached
        and ``cmd_deferral=N > 0`` the Cmd becomes the TEA deferral ``(after-ticks
        N)`` -- "do at t+delta", as DATA the host interprets -- and the relay
        schedules the TIMER that fires it N ticks later. Without a relay the shape
        never changes, so an unwired world is byte-identical.
        """

        delay = int(self.config.cmd_deferral)
        if self.thalamus is not None and delay > 0:
            return f"(after-ticks {delay})"
        return f"(emit slot-{tick % 128})"

    # -- one waking tick ---------------------------------------------------- #
    async def tick(self, tick: int) -> TickRecord:
        cfg = self.config
        ts = round(tick * TICK_DT, 9)
        epoch = int(self.clock.epoch)
        divergences: list[str] = []

        # The memory access clock is advanced BEFORE this tick can retrieve, so
        # every slot the reduction touches is stamped with the tick that touched
        # it. Without this the working memory's counter stayed at 0 for the life
        # of the process, ``MemoryStore.touch``'s "only advance when larger" guard
        # never fired, and sleep's decay hit EVERY slot on EVERY cycle (the blind
        # decay the drain gate found). See ``access_clock`` in __init__.
        self.access_clock += 1
        self.wm.tick = self.access_clock
        # The store stamps a slot ON WRITE with this clock (see ``MemoryStore.add``),
        # so a slot created inside the current session is not "ancient" the moment it
        # exists: without it a promoted/booted slot entered the store at 0 and decayed
        # at the end of its own cycle as if nothing had ever touched it.
        self.store.access_clock = self.access_clock

        # 0. the sensory edge: input reaches the loop ONLY here, as a stimulus
        line = self.seeded_dmn.lines[tick % len(self.seeded_dmn.lines)] if self.seeded_dmn.lines else f"tick {tick}"
        image = self._image_for_tick(tick)
        if self.thalamus is not None:
            # The day's reference is offered to the relay BEFORE it drains: if a
            # burst crosses, the burst carries it. If none does, the world takes it
            # back below and its own edge carries it -- exactly one edge per tick
            # carries the picture, and neither edge carries it twice.
            self.thalamus.attach_image(image)
        attention = await self.thalamus.pump(tick, epoch=epoch) if self.thalamus is not None else None
        stimulus = None
        if attention is not None and attention.inject_stimulus is not None:
            # The relay already published this tick's ONE `SENSORY -> ODE`
            # envelope; the world consumes its vector and does not publish a
            # second one. `shorten_tau_to` stays a REQUEST: the cadence is the
            # gate's, and this line cannot move it.
            stimulus = attention.inject_stimulus
            self.attention = attention
            self._tick_counts["sensory"] = self._tick_counts.get("sensory", 0) + 1
            # The reference the crossing carried (if any) is the tick's reference:
            # the latch below then admits or holds it like any other.
            image = stimulus.image
        else:
            if self.thalamus is not None:
                # The relay did not cross, so it keeps nothing: the reference is the
                # world's own edge's to carry this tick.
                self.thalamus.attach_image(None)
            stimulus = self.sensory.encode({"tick": tick, "text": line}, image=image)
            try:
                await self._pub(
                    "sensory", kind=Kind.SENSORY, payload=stimulus.as_payload(),
                    src=Node.SENSORY, dst=Node.ODE, ts=ts, epoch=epoch, declared=GuardTag.EXTERNAL,
                )
            except Exception:
                # The mask is enforced by the bus, so a masked tick is a refusal here
                # and not a silent skip: the loop's own bookkeeping must not claim to
                # have been stimulated when the bus said no.
                pass

        # 1. the DMN emits; the macro loop's seed goes in as TEXT, never as a wire
        #    The memory feed runs FIRST: this tick's context key (the sensory line
        #    plus the invariant the loop is carrying) retrieves the store's top-k,
        #    and the decoded hits are the association material the generator is
        #    conditioned on. The key is the same fold the store was written with,
        #    so a slot the curriculum ingested is a slot this tick can find.
        #
        #    THE CROSSING'S WORDS JOIN THE KEY (the event-material unit). What the
        #    relay DRAINED this tick -- and only that -- is a co-equal strand of the
        #    context, so the store answers AROUND what the loop just heard: the
        #    material stays store-derived (a slot somebody actually wrote), which is
        #    why the seam is the KEY and not the material. Appending the text to
        #    ``retrieval.material()`` would put words that were never written into
        #    the context the generator is conditioned on -- that IS the injection
        #    the design forbids, dressed as association.
        #
        #    MEASURED, CPU tier, level 2, one heard line ("the effector takes
        #    CEN->EFFECTOR:CMD"), tick 0 -- the same session with and without the
        #    crossing. THE KEY SEAM: retrieved ('L2-0-0002', 'L2-0-0027',
        #    'L2-0-0046', 'L2-0-0048') -> ('L2-0-0002', 'L2-0-0027', 'L2-0-0046',
        #    'L2-0-0012'), diversity 0.2631 -> 0.1180, and the 4th association
        #    becomes the memory that carries the row the line quoted ("| `effector`
        #    | `CEN->EFFECTOR:CMD` |") -- what was heard retrieved what is known
        #    about it. THE MATERIAL SEAM (the retrieved set plus the heard text
        #    appended): the retrieved set is byte-identical (same four ids, same
        #    0.2631) and only the conditioning prose gains a line, so nothing is
        #    recalled AROUND the event -- it is pasted in front of the generator.
        #    BOTH would do the key's work and then re-say it. THE EMISSION'S PROSE
        #    did not move on this tick either (the topic is held per focus window
        #    and both keys drew the same subject): what moved is the recalled set.
        #    A QUEUED (uncrossed) event contributes nothing: ``attention`` is None
        #    on a held/masked tick and its ``texts`` are empty otherwise.
        feed_context = f"{line}\n{self.invariant}"
        if attention is not None and attention.texts:
            feed_context = "\n".join((feed_context, *attention.texts))
        retrieval = self.feed.retrieve(feed_context) if self.feed is not None else None
        # THE RESPONSE-WORTHINESS JUDGMENT (design §3/§9) is asked HERE, on the tick's
        # CROSSINGS and on nothing else: an event that was merely queued, held or
        # quarantined is not an address, and the relay's own texts are the only
        # thing that can be one. The judgment is the CEN's (``cen/wm.py``: the
        # goal-forming path owns discrete choice); what this tick does with it is
        # hand the DMN a SUBJECT -- a speaker, unknown, wanting something (the
        # theory the event implies), not the string that was heard.
        crossed = tuple(attention.texts) if attention is not None else ()
        addressed = None
        if crossed and self.wm is not None:
            addressed = self.wm.addressedness(" ".join(crossed), judge=self.judge)
        self.attention_addressed = addressed
        candidate_env = self._candidate(tick, epoch, ts, retrieval, crossed=crossed)
        candidate = candidate_env.payload if candidate_env is not None else None

        # 2. the Judge scores the candidate -- when the loop said something. A SILENT
        #    tick (design §2: the emission is a DECISION) has no new candidate to
        #    score, so the JEV publishes nothing and the ODE steps on the loop's last
        #    read: the stream of thought continues, no new thought is made.
        silent = candidate is None
        if silent:
            semvec = self._last_semvec
        else:
            semvec = self.judge.score_payload(candidate.text)
            await self._pub(
                "jev_out", kind=Kind.SEMVEC, payload=semvec.to_payload(), src=Node.JEV,
                dst=Node.ODE, ts=ts, epoch=epoch, declared=GuardTag.DERIVED,
            )
        self._last_semvec = semvec

        # 3. the regulator takes ONE step with this tick's u
        from ..interface.thalamus import arousal_of, ease_arousal
        from ..regulator.ode import TickInputs

        inputs = TickInputs.from_values(
            [list(semvec.values())], [semvec.conf], [self._last_load], [list(stimulus.vector)]
        )
        readout, self.h = self.regulator.tick(inputs, h=self.h)
        load_pred = [round(float(v.detach()), 9) for v in readout.load_pred]
        if self.thalamus is not None:
            # Arousal is READ off the state the ODE just produced; it scales the
            # NEXT tick's queue depth (the sensory edge runs before the solve).
            self.thalamus.read_arousal(readout)
        # THE DMN'S CADENCE SIGNAL (design §4). The world holds the SAME eased
        # reading the relay keeps -- ``ease_arousal`` is one function and both apply
        # it -- so a world with NO relay and a world with an IDLE one agree tick for
        # tick, which is what keeps "an unwired world is byte-identical to one with
        # an idle relay" a property rather than a coincidence. With a relay the two
        # values are equal by construction; without one this is where the alertness
        # still lives, because a cadence that needed a relay would make the DMN's
        # quiet a property of the WIRING instead of a property of the loop.
        self.arousal = ease_arousal(self.arousal, arousal_of(readout),
                                    quiet=not crossed)
        if readout.h_norm > H_NORM_LIMIT:
            divergences.append(f"ODE state blow-up at tick {tick}: |h|={readout.h_norm:.3f}")

        # 4. the decision (gate.py owns the maps; the policy owns the operating point)
        from ..regulator.gate import compose

        decision = compose(semvec, self._last_load, ode=readout, stale_epochs=self._stale_epochs())
        await self._pub(
            "ode_state", kind=Kind.GATE_DECISION, payload=decision.to_payload(), src=Node.ODE,
            dst=Node.CEN, ts=ts, epoch=epoch,
        )
        action = self.policy.act()
        # A SILENT tick admits nothing, whatever the stale read decides: there is no
        # candidate to reduce, so a route to the CEN would be a reduction of nothing.
        admitted = (
            not silent
            and decision.route is not None
            and decision.route.value == "CEN"
            and decision.admission_score >= self.admission_bar(action)
            and not decision.sensory_mask
        )
        # THE IMAGE'S ADMISSION LATCH. The stimulus and its reference enter the
        # gate as ONE pair: the tick's image is latched only when the gate ADMITTED
        # this tick, and is counted as held back otherwise. That is the whole of
        # "an image the ODE does not admit does not reach the DMN" -- the DMN reads
        # the latch, and the latch is written here and nowhere else.
        if image is not None:
            if admitted:
                self._admitted_image = image
                self.images_admitted += 1
            else:
                self.images_refused += 1

        record_extra: dict[str, Any] = {
            "goal": None, "rule": "not-admitted", "ok": False, "residue": 0,
            "inferences": 0, "table_hit": False, "stale": False, "goal_size": 0,
        }
        self.workspace.append(
            ObjType.TERM,
            f"(tick {tick})",
            id=f"s{self.session}-tick-{tick:05d}",
            epoch=epoch,
            provenance=["world.tick"],
        )

        if admitted:
            await self._pub(
                "ode_state", kind=Kind.CANDIDATE, payload=candidate, src=Node.ODE,
                dst=Node.CEN, ts=ts, epoch=epoch,
            )
            record_extra = await self._reduce(candidate, tick, epoch, ts, action)

        # 5. the CEN's formal output: an invariant to the DMN, a command to the
        #    effector, a formal line to the renderer -- and no way back in.
        invariant = record_extra.pop("invariant", self.invariant)
        depth = record_extra.pop("depth", 1)
        cmd = self._cmd(tick)
        if admitted:
            await self._pub(
                "cen_out", kind=Kind.INVARIANT, payload={"sexpr": invariant}, src=Node.CEN,
                dst=Node.DMN, ts=ts, epoch=epoch, declared=GuardTag.INVARIANT,
            )
            # THE TIMER INTAKE (#20). A deferred Cmd is DATA -- "(after-ticks N)" /
            # "(defer-to-tick T)" -- and the relay is what turns it into a TIMER
            # event that fires at its own tick (pump() fires what is due before it
            # drains). A Cmd that is not a deferral schedules nothing: the relay's
            # schedule_cmd returns None, and the shipped "(emit slot-N)" shape takes
            # exactly that path.
            if self.thalamus is not None:
                self.thalamus.schedule_cmd(cmd, emitted_tick=tick)
            rendered = await self._pub(
                "render", kind=Kind.RENDER_TEXT, payload={"text": invariant}, src=Node.CEN,
                dst=Node.RENDER, ts=ts, epoch=epoch,
            )
            self.renderer.present(rendered)

        # 5b. ACCESS IS A WRITE. The slots this tick retrieved and USED are
        #     reconsolidated with the emission's context (the context the DMN was
        #     conditioned on plus what it emitted): decode -> blend -> re-encode ->
        #     overwrite -> epoch++. The R4 guards decide -- a blend under the SNR
        #     floor is REJECTED and the slot keeps its bytes, and the per-slot rate
        #     limit caps how often one memory may be rewritten. A static read is
        #     what this replaces: the same slots fed back unchanged forever.
        blends: list[Any] = []
        emission_text = candidate.text if candidate is not None else ""
        if retrieval is not None:
            blends = list(self.feed.reconsolidate(
                retrieval, f"{feed_context}\n{emission_text}", self.access_clock,
                book=self.book,
            ))

        # 6. measure: the load this tick produced, the free energy it cost
        # A SILENT TICK QUEUED NOTHING, so ``pending`` is 0 on it: the channel reads
        # "was something left queued", and silence is not a backlog. (``miss`` is
        # already 0 for it -- a silent tick's ``record_extra["goal"]`` is None, which
        # ``_load_vector`` scores as no goal ASKED, not as a goal missed.)
        load = self._load_vector(
            goal=record_extra["goal"],
            inferences=record_extra["inferences"],
            goal_size=record_extra["goal_size"],
            pending=0 if (admitted or silent) else 1,
        )
        measurement = self.meter.observe(
            tick,
            load=load,
            load_pred=self._last_pred,
            proof_ok=(record_extra["ok"] if admitted else None),
            conf=(semvec.conf if admitted else None),
            envelopes=sum(self._tick_counts.values()),
                emission_chars=len(emission_text),
        )
        if self.fe_log is not None:
            self.fe_log.record(measurement)
        if self.telemetry is not None:
            self.telemetry.record_tick(
                tick=tick, channel_counts=self._tick_counts,
                gate=decision.to_payload(), session=self.session_epoch,
            )
            self._tick_counts = {}
            # THE ALARM INTAKE (#20). The telemetry log's own `ticks` table is the
            # subscription: the row this tick just wrote is read back and any
            # threshold it crossed becomes an ALARM event in the relay's queue (it
            # drains on a later tick, so the alarm is raised by the past and acted on
            # by the future -- never inside the tick that produced it). With no
            # relay, or no log, nothing is read: the default world has neither.
            if self.thalamus is not None:
                self.thalamus.poll_telemetry(self.telemetry, tick=tick)

        self._h_history.append(readout.h.detach().to(torch.float64))
        if self.config.head_fit_interval and (tick + 1) % self.config.head_fit_interval == 0:
            self.online_head_fit()

        self._last_pred = load_pred
        self._last_load = load
        if admitted and record_extra["goal"]:
            self._sent_goals.add(record_extra["goal"])
        if record_extra["table_hit"]:
            self.tables.note(record_extra["goal"], tick, hit=True)
        elif record_extra["goal"]:
            self.tables.note(record_extra["goal"], tick)
        if invariant != self.invariant:
            self.invariant = invariant
        self._depth_histogram[depth] = self._depth_histogram.get(depth, 0) + 1

        record = TickRecord(
            tick=tick,
            load=tuple(load),
            g=decision.g,
            tau_ms=decision.tau_ms,
            route=decision.route.value,
            mask=decision.sensory_mask,
            admitted=admitted,
            ok=bool(record_extra["ok"]),
            goal=record_extra["goal"],
            rule=record_extra["rule"],
            residue=int(record_extra["residue"]),
            conf=semvec.conf,
            novelty=semvec.novelty,
            relevance=semvec.relevance,
            safety=semvec.safety,
            envelopes=sum(self._tick_counts.values()) or 0,
                emission_chars=len(emission_text),
            depth=depth,
            h_norm=round(float(readout.h_norm), 9),
            table_hit=bool(record_extra["table_hit"]),
            stale=bool(record_extra["stale"]),
            inferences=int(record_extra["inferences"]),
            invariant=invariant,
            emission=(hashlib.blake2b(emission_text.encode("utf-8"), digest_size=8).hexdigest()
                      if emission_text else ""),
            image=(image.id if image is not None else None),
        )
        self.day.append(
            {
                "tick": tick,
                "candidate": candidate if admitted else candidate,
                "load": list(load),
                "ok": record.ok,
                "residue": record.residue,
                "goal": record.goal,
                "g": record.g,
                "conf": record.conf,
                "divergences": divergences,
                # THE MEMORY FEED'S RECORD (edges 10/11): the slot ids this tick
                # retrieved and used, the material they decoded to, the retrieved
                # set's diversity, and which of the used slots the R4 guards let
                # this tick rewrite. Strings, because a slot id is a string.
                "retrieved": list(retrieval.ids) if retrieval is not None else [],
                "association": list(retrieval.material()) if retrieval is not None else [],
                "diversity": (retrieval.diversity if retrieval is not None else 0.0),
                "reconsolidated": [r.slot_id for r in blends if r.accepted],
                "blends_rejected": [r.slot_id for r in blends if not r.accepted],
                # THE DAYTIME IMAGE EDGE (#19): the reference that rode this
                # tick's stimulus (id + corpus-relative path + digest), whether the
                # gate admitted it, and the reference the DMN was actually
                # conditioned on (the LATCH -- the last admitted one).
                "image": image.as_dict() if image is not None else None,
                # THE RESPONSE-WORTHINESS JUDGMENT (§3/§9), when a crossing asked
                # it: the score, the theory it implied, and how little the loop knows
                # about the speaker. None on a tick that crossed nothing.
                "addressed": addressed.as_dict() if addressed is not None else None,
                "image_admitted": bool(image is not None and admitted),
                "dmn_image": (
                    self._admitted_image.id if self._admitted_image is not None else None
                ),
            }
        )
        self._divergence_log.extend(divergences)
        return record

    def admission_bar(self, action: dict[str, str] | None = None) -> float:
        """Where on the gate's monotone map this session operates.

        The day's recalibration sets the BASE bar (the ``g`` quantile that kept the
        gate open for its target fraction); the policy's discrete threshold choice
        then moves the bar relative to that base, so REINFORCE's operating-point
        choice and the sleep cycle's recalibration compose instead of overwriting
        each other. Without a recalibration the base is the shipped 0.5.
        """

        base = (
            self.recalibration.admission_bar if self.recalibration is not None else 0.5
        )
        chosen = float((action or self.policy.action)["threshold"])
        return min(1.0, max(0.0, base * (chosen / 0.5)))

    def _candidate(self, tick: int, epoch: int, ts: float,
                   retrieval: Any = None,
                   crossed: tuple[str, ...] = ()) -> Envelope | None:
        """The DMN's emission -- or ``None``, a tick the loop said nothing on.

        ``None`` is THE DECISION (design §2), not an error: the driven DMN ranks its
        working set, and a pool that does not clear the threshold (or a floor that
        has not elapsed) emits nothing. The tick still runs -- the relay pumps, the
        ODE steps, memory answers -- which is what "quiet is never silent" means
        mechanically: the stream of thought continues, the SPEECH does not.
        """

        from ..bus.envelope import CandidatePayload
        from ..dmn.generator import DrivenDmn, FixtureDmn  # noqa: F401  (the seam's types)

        material = retrieval.material() if retrieval is not None else ()
        # ``retrieved=()`` on the WIRE, and the used ids on the RECORD. The payload
        # field is ``list[int]`` -- the stub's synthetic id space -- and a real slot
        # id is a string; widening the bus's payload model is not this unit's file
        # set, so the ids ride ``self.day`` (the DMN's own record) where the drain
        # gate and the feed's stats already read them.
        #
        # THE IMAGE EDGE (#19). The reference handed over is the LAST ONE THE GATE
        # ADMITTED, and it is offered only to a seam that DECLARES ``accepts_image``
        # -- every shipped seam does: ``FixtureDmnWorkload`` records the ID on the seed (the
        # template's prose is the translator's vocabulary, so the picture never
        # enters it), ``LiveSeededDmn`` hands it to the seat, which renders the
        # bytes into its prompt or refuses without a configured root, and
        # ``FixtureDmn`` records the reference itself. A seam that declared nothing
        # would never be offered one. An image the gate held back is never handed
        # over, because ``_admitted_image`` is written only in the admitted branch.
        emit_kwargs: dict[str, Any] = {"retrieved": (), "epoch": epoch, "context": material}
        if self._admitted_image is not None and getattr(self.seeded_dmn, "accepts_image", False):
            emit_kwargs["image"] = self._admitted_image
        if getattr(self.seeded_dmn, "driven", False):
            # THE DRIVEN SEAM's four extra inputs, declared by ``driven = True`` the
            # way ``accepts_image`` is declared: the tick's subjects (what crossed and
            # what memory offered), the alertness its cadence is read from, the load
            # its curiosity is bounded by, and the response judgment. A workload or a
            # live seat declares nothing here and is handed exactly the kwargs it
            # was handed before.
            emit_kwargs.update(
                crossed=tuple(crossed),
                material=tuple(material),
                arousal=float(self.arousal),
                load=(sum(self._last_load) / len(self._last_load)
                      if self._last_load else 0.0),
                addressed=self.attention_addressed,
            )
        base = self.seeded_dmn.emit(tick, **emit_kwargs)
        if base is None:
            return None
        payload = base.payload
        seed_line = ""
        if self.depth < self.config.recursion_bound:
            seed_line = self.invariant
            self.depth += 1
        else:
            self.depth = 1
        # The seed goes in the payload's SEED field, not into the prose: the macro
        # loop's edge is "the invariant seeds the generator", and appending it to
        # the text would change what the CEN translates (measured: it moved the
        # goal vocabulary and made the table-hit metric meaningless).
        seed = f"{payload.seed}|{seed_line}" if seed_line else payload.seed
        return build_envelope(
            kind=Kind.CANDIDATE,
            payload=CandidatePayload(
                text=payload.text, seed=seed,
                retrieved=list(payload.retrieved),
            ),
            src=Node.DMN, dst=Node.JEV, id=base.id, ts=ts, epoch=epoch,
            producer="world-dmn", parents=(f"inv-{tick:05d}",) if seed_line else (),
        )

    async def _reduce(self, candidate: Any, tick: int, epoch: int, ts: float,
                      action: dict[str, str]) -> dict[str, Any]:
        """The CEN/SWI half of the tick: one translation, one reduction, no residue."""

        declining = action["translation"] != "accept"
        backend = self.backend if not declining else _DecliningBackend(self.backend)
        reduction = self.wm.reduce(
            candidate, backend, k=int(action["retrieval"]), candidate_id=f"tick-{tick}"
        )
        goal = reduction.goal
        # A "tabled hit" is a goal the cache could serve because the epoch book says
        # no write touched it since. "Served stale" would be a hit the book said was
        # stale -- which ``decide`` cannot produce (a needed goal is not served), so
        # the count is a real assertion rather than a decoration; the teeth are
        # below, not in the tautology the check used to be (stale = needed and hit,
        # with hit requiring not-needed -- a count that cannot leave zero, which
        # run 3's "0 stale serves" was, unmeasured). ``purges`` is what proves the
        # tier-3 policy itself is not vacuous on the CPU tier.
        table_hit = False
        stale = False
        if goal is not None:
            decision = self.book.decide(goal)
            already = goal in self._sent_goals
            if already and not decision.needed:
                table_hit = True
            # THE STALE GUARD, WITH TEETH: a serve is stale when the table that
            # served it predates a write the serve never saw -- i.e. the table's
            # own stamp is below the write epoch at the moment of the serve. A
            # ``decide``-honouring cache cannot produce one (the goal would be
            # needed and re-solved); the guard is here so that a bug in that
            # invariant is a COUNTED number, not a silent wrong answer served.
            table_epoch = self.book.table_epoch(goal)
            stale = bool(
                table_hit and table_epoch is not None
                and table_epoch < self.book.write_epoch
            )
            # The goal's epoch is stamped in the units ``decide`` COMPARES it
            # against, which is the write epoch and not the clock. The two are
            # equal whenever every write is a clock bump, and they diverge the
            # moment one is not: a feed reconsolidation is a write with no bump
            # (dmn/feed.py's decision -- a bump per blend would stale every table
            # on every tick), so it raises ``write_epoch`` past a clock that only
            # assertions move. MEASURED (run 3, all nine sessions: epoch_before 0
            # at every sleep -- the live CEN's translations carried no
            # assumptions, so nothing was ever asserted): a goal tabled at the
            # clock's 0 was compared against a blend's 1, so ``decide`` answered
            # "tabled at epoch 0, newest write is 1" for EVERY repeat for the
            # rest of the session -- L0 33/43 (its store was empty, so nothing
            # blended) then L1 1/42, L2-L4 zero. Stamping the goal with the write
            # epoch costs the first repeat after a write (a real miss: something
            # did change) and lets the next one hit, which is the cache's whole
            # contract.
            self.book.note_table(goal, self.book.write_epoch)
        if reduction.result is not None and reduction.result.invalidated:
            self.purges += 1
        inferences = int(reduction.result.inferences) if reduction.result is not None else 0
        invariant = _invariant_of(reduction)
        return {
            "goal": goal,
            "rule": "policy-declined" if declining else reduction.translation.rule,
            "ok": reduction.status == "ok",
            "residue": int(reduction.residue_after),
            "inferences": inferences,
            "table_hit": table_hit,
            "stale": stale,
            "goal_size": len(goal or ""),
            "invariant": invariant,
            "depth": self.depth,
        }

    def _stale_epochs(self) -> tuple[int, ...]:
        """The epochs the gate may ask the cache to drop (it never invents one)."""

        write = int(self.book.write_epoch)
        if write <= 0:
            return ()
        stale = {epoch for epoch in (write - 1,) if epoch >= 0}
        return tuple(sorted(stale))

    # -- a session ---------------------------------------------------------- #
    async def wake(self, ticks: int | None = None) -> WakeReport:
        """Run a waking session; the sensory mask is OFF and the loop is closed."""

        count = int(ticks if ticks is not None else self.config.ticks)
        self.session += 1
        #: The telemetry's cross-session key: the EPOCH this session began at. The
        #: tick number is session-local, so a log keyed on it alone had cycle N+1
        #: REPLACE cycle N; the clock's epoch is monotone across sessions and is
        #: persisted in the state directory, so (session_epoch, tick) keeps every
        #: session apart, across a process restart too.
        self.session_epoch = int(self.clock.epoch)
        self.day = []
        # The image edge's counters and latch are per SESSION: the report describes
        # this session's vision, and a new session's first emission is not
        # conditioned on yesterday's picture.
        self.images_admitted = 0
        self.images_refused = 0
        self._admitted_image = None
        # The states are reset HERE, at exactly the boundary that resets the loads
        # (``self.day``), because ``online_head_fit`` pairs them: it stacks
        # ``_h_history`` against ``_load_history()``, and that is the CURRENT
        # session's loads. A history that outlived the session paired session-N
        # states with session-N+1 loads, so from the second session on the ridge
        # solve fitted misaligned pairs (MEASURED: that fit moved the F level
        # +0.5062 where a frozen head moved +0.2558). The head's design is
        # "the session's own pairs", and the per-session shape is the one the F
        # trend, the sleep recalibration and the drain gate all read.
        self._h_history = []
        self._divergence_log = []
        self._sent_goals = set()
        self._depth_histogram = {}
        self.trace = TraceHasher()
        self.trace.subscribe(self.bus)
        records: list[TickRecord] = []
        for tick in range(count):
            records.append(await self.tick(tick))
        if self.fe_log is not None:
            self.fe_log.flush()

        reductions = sum(1 for r in records if r.rule != "not-admitted")
        proofs_ok = sum(1 for r in records if r.ok)
        declines = sum(1 for r in records if r.rule == "declined")
        policy_declines = sum(1 for r in records if r.rule == "policy-declined")
        hits = sum(1 for r in records if r.table_hit)
        stale = sum(1 for r in records if r.stale)
        distinct = len({r.emission for r in records[-DISTINCT_WINDOW:]})
        divergences = list(self._divergence_log) + list(monitor_divergences(records))
        # The diversity print averages over the ticks that RETRIEVED something: a
        # session on an empty store has no retrieved set, and a 0.0 there would read
        # as "maximally diverse" instead of "nothing to measure".
        retrieved_rows = [row for row in self.day if row.get("retrieved")]
        diversity = (
            sum(float(row.get("diversity") or 0.0) for row in retrieved_rows)
            / len(retrieved_rows) if retrieved_rows else 0.0
        )
        reconsolidations = sum(len(row.get("reconsolidated") or ()) for row in self.day)
        return WakeReport(
            ticks=count,
            admitted=sum(1 for r in records if r.admitted),
            reductions=reductions,
            proofs_ok=proofs_ok,
            declines=declines,
            policy_declines=policy_declines,
            table_hits=hits,
            distinct_goals=len({r.goal for r in records if r.goal}),
            stale_serves=stale,
            purges=int(self.purges),
            residue_max=max((r.residue for r in records), default=0),
            trace_hex=self.trace.hexdigest(),
            envelopes=self.trace.count,
            divergences=tuple(divergences),
            depth_histogram=dict(sorted(self._depth_histogram.items())),
            max_depth=max(self._depth_histogram, default=0),
            distinct_n=distinct,
            h_norm_max=max((r.h_norm for r in records), default=0.0),
            tau_min_ms=min((r.tau_ms for r in records), default=0.0),
            load=tuple(r.load for r in records),
            records=tuple(records),
            free_energy=self.meter.values(count),
            invariant=self.invariant,
            retrieval_diversity=diversity,
            reconsolidations=reconsolidations,
            images_admitted=int(self.images_admitted),
            images_refused=int(self.images_refused),
        )

    def online_head_fit(self) -> dict[str, float]:
        """Refit the ODE's load HEAD by ridge least squares on the session's own pairs.

        Why this and not another adjoint pass: the field is the expensive part (a
        sleep-time job), while the head is a linear map from ``h`` to the next
        tick's load. Refitting it every ``head_fit_interval`` ticks is milliseconds,
        is deterministic, and is the accuracy term actually falling DURING a
        session rather than only between sessions -- which is what the free-energy
        trend assertion is about.

        The pairs are SAME-SESSION by construction: ``wake`` resets ``_h_history``
        where it resets ``self.day``, so the states and the loads handed to the
        solve span one session. A longer-lived history paired old states with the
        current session's loads, which is the mispairing the drain gate measured.

        The refit is NOT held back by a minimum-pairs floor, and that is a MEASURED
        decision, not an omission. ``h`` is ``HIDDEN_DIM`` wide, so the design matrix
        has ``HIDDEN_DIM + 1`` columns and a session's first refits are
        UNDERDETERMINED: the near-flat ridge then returns the minimum-norm
        interpolant of the few pairs it has (MEASURED on one 220-tick session: the
        first fit, 8 pairs, reports an in-sample mse of 7.3e-06). Refusing those
        fits was tried and measured on the drain gate's matched control (3 x 110
        ticks, head fitted against head frozen): a floor at the determined
        threshold (``HIDDEN_DIM + 1`` = 65 pairs) moves the control's F level
        +0.4325 where the frozen head moves +0.2558 and the un-floored refit moves
        +0.1327, and a floor at 2 x 65 never refits inside a 110-tick session at
        all (the control then compares a run with itself). So the early interpolant
        is BETTER than both the seeded head it replaces and a determined fit's
        late start: the floor makes it worse, and it is not shipped. Warm-starting
        from the previous solve is a no-op for the same reason the solve is
        unique: at a fixed ridge the coefficients are determined by the pairs, not
        by the starting point.
        """

        if len(self._h_history) < 4:
            return {"fits": self.head_fits, "samples": len(self._h_history)}
        import torch

        h = torch.stack(self._h_history[:-1])
        # the target is the load of the tick AFTER each state: exactly the head's job
        loads = torch.as_tensor(
            [list(record) for record in self._load_history()[1 : len(h) + 1]],
            dtype=torch.float64,
        )
        n = min(h.shape[0], loads.shape[0])
        if n < 4:
            return {"fits": self.head_fits, "samples": n}
        x = torch.cat([h[:n], torch.ones(n, 1, dtype=torch.float64)], dim=1)
        y = loads[:n]
        ridge = 1e-6 * torch.eye(x.shape[1], dtype=torch.float64)
        solution = torch.linalg.solve(x.T @ x + ridge, x.T @ y)
        with torch.no_grad():
            self.regulator.load_head.weight.copy_(solution[:-1].T)
            self.regulator.load_head.bias.copy_(solution[-1])
        self.head_fits += 1
        prediction = x @ solution
        return {
            "fits": self.head_fits,
            "samples": int(n),
            "mse": round(float(((prediction - y) ** 2).mean()), 9),
        }

    def _load_history(self) -> list[list[float]]:
        return [list(record["load"]) for record in self.day]

    def sleep(self, *, keep_tables: int = 16, dream: Any = None,
              dreamer: Any = None) -> Any:
        """Run the maintenance pass (the mask is enforced by the bus, inside it).

        THE DREAM (``dmn/dream.py``) rides here when a ``DreamConfig`` was supplied
        at construction or to this call: the day's material -- text, the feed's
        association material, the image references the ODE admitted -- is replayed
        through the DMN with thinking ON, after the consolidation and before the
        decay, and only what the CEN verifies becomes permanent. With neither, the
        cycle runs exactly as it did before the unit existed.

        THE EARLY-WAKE CONSULTATION (#20). With a relay attached, the boundary asks
        it whether a VITAL event is pending and whether that event may end the quiet
        (``vital_pending`` -> ``wake_decision``). The flag decides: with
        ``AION_THALAMUS_VITAL`` OFF -- the default -- the decision is "not honored,
        the mask holds", the event stays queued at top salience, and this method
        changes nothing. With it ON the world records ``woke_early`` and the reason;
        the CYCLE STILL RUNS, because the wake shortens the QUIET and never the
        maintenance (``maintenance_required`` is always true). The world has no
        masked tick window of its own -- the cycle's mask is internal -- so what the
        world owns here is the consultation and its record; the masked SPAN is the
        relay's own ``sleep_window``.
        """

        from ..sleep.cycle import SleepContext, SleepCycle

        self.woke_early = False
        self.wake_reason = ""
        if self.thalamus is not None:
            decision = self.thalamus.wake_decision()
            self.woke_early = bool(decision.honored)
            self.wake_reason = decision.reason

        context = SleepContext(
            guard=self.guard,
            working_memory=self.wm,
            server=self.server,
            book=self.book,
            clock=self.clock,
            store=self.store,
            judge=self.judge,
            regulator=self.regulator,
            day=list(self.day),
            tables=self.tables,
            feed=self.feed,
            state_dir=self.state_dir,
            cycle=self.cycle,
            tick=len(self.day),
            h=self.h,
            backend=self.backend,
        )
        report = SleepCycle(
            keep_tables=keep_tables,
            dream=dream if dream is not None else self.dream,
            dreamer=dreamer if dreamer is not None else self.dreamer,
        ).run(context)
        self.cycle += 1
        self.h = self.regulator.initial_state(1)
        if self.thalamus is not None:
            # h is reset at the boundary, so arousal is re-read from the reset
            # state: a sleeping system is not "aroused" by yesterday's trajectory.
            self.thalamus.read_arousal(self.h)
        # THE ALERTNESS IS RE-READ FROM THE RESET STATE, exactly as the relay's is:
        # a sleeping system is not aroused by yesterday's trajectory, so the next
        # session starts the driven DMN at its slowest cadence.
        from ..interface.thalamus import arousal_of, ease_arousal

        self.arousal = ease_arousal(self.arousal, arousal_of(self.h), quiet=True)
        # WHAT SLEEP MADE PERMANENT IS A SUBJECT (design §1's fourth source): a
        # promoted rule's goal enters the working set, so the next session's
        # curiosity can be about what the day proved. A workload declares no
        # ``remember``, so nothing happens for it and its cycle is unchanged.
        remember = getattr(self.seeded_dmn, "remember", None)
        if remember is not None:
            for rule in getattr(report, "promoted", ()) or ():
                remember(getattr(rule, "goal", "") or "", source="goal",
                         epoch=int(self.clock.epoch), tick=len(self.day))
        self.recalibration = report.recalibration
        self.depth = 0
        self.invariant = "(invariant genesis none)"
        self._sent_goals = set()
        return report

    def run_session(self, ticks: int | None = None, *, sleep: bool = True) -> dict[str, Any]:
        """wake -> sleep: the synchronous door the gate and the tests use."""

        import asyncio

        async def session() -> dict[str, Any]:
            report = await self.wake(ticks)
            slept = self.sleep() if sleep else None
            return {"wake": report, "sleep": slept}

        return asyncio.run(session())


class _DecliningBackend:
    """A backend wrapper that declines: the policy's 'decline' action, as a real one."""

    def __init__(self, backend: Any) -> None:
        self.backend = backend
        self.name = f"declining:{getattr(backend, 'name', 'backend')}"
        self.declines = 0

    def translate(self, payload: Any) -> Any:
        from ..cen.translate import Translation

        self.declines += 1
        return Translation(None, (), "declined", "policy declined the reading")


def semvec_neutral() -> Any:
    from ..judge.head import semvec_from_scores

    return semvec_from_scores(0.5, 0.5, 0.5, 0.75)
