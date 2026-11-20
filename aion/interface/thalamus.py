"""The synthetic thalamus: a relay, a salience gate, and arousal — request-only.

The world is a fixed-cadence tick machine. Nothing in it interrupts, prioritises
or schedules: a stimulus arrives when the tick says so and the ODE decides what
to do with it. The thalamus adds exactly those three things — and nothing else —
as ONE bus-native component with **no new actuator and no new channel**:

* **a relay** — events are collected from the places they already come from
  (sensory payloads, deferred effector Cmds, the telemetry log's own tables, host
  events), scored, queued, and handed to the ODE as a stimulus;
* **a gate** — a salience queue: ``salience = f(class, novelty, urgency)``, drained
  in non-increasing order;
* **arousal** — a bounded scalar READ off the ODE's state at the tick boundary,
  scaling how deep the queue drains per tick. REST IS ITS ORIGIN AND ITS
  ATTRACTOR: it starts at 0, a crossing sets it to the ODE's own reading, and a
  quiet stretch (ticks the relay had nothing to drain) walks it back by half every
  ``QUIET_HALF_LIFE`` ticks — so an empty world makes an idle mind. The ODE's
  state is untouched; the relay's own tick count is what decays.

THE SCORER IS A SEAM, AND THE RIGID MAP IS ITS DEFAULT. ``scorer=None`` is the
shipped behaviour: the hand-set ``salience_of`` map and ``drain_budget``. A supplied
scorer is any object with ``salience(cls=, embed=, urgency=, arousal=, age=)``
(``aion.thalamus`` trains one) and optionally the three discrete-choice hooks,
``drain(arousal)``, ``ask_tau(salience)`` and ``hold_burst(pending, arousal)``; a
hook a scorer omits leaves that decision to the rigid map. The seam cannot reach the
safety surface: a vital event's salience is computed as 1.0 BEFORE the scorer is
consulted, the quarantine and the sleep mask are the guard's and the bus's, and the
one-channel relay rule is the channel table's.

Two decisions are binding and this file is written to keep them:

1. **REQUEST-ONLY AROUSAL.** The thalamus proposes: a salience, a
   ``shorten_tau_to`` request, and the stimulus to inject. The ODE still owns
   admission and cadence (``aion/regulator/gate.py``), the Jev still owns
   routing, and the lexicographic veto split is untouched. ``shorten_tau_to`` is
   carried, clamped to the gate's own ``TAU_MIN_MS`` .. ``TAU_MAX_MS``, and
   **never written to ``tau_ms``**: this module cannot call the gate, and the gate
   is not edited for it. What actually shortens the next tick is the ODE
   *admitting the salient stimulus* through the gate's own map. The gate asserts
   the non-actuation: the composed decision is bit-identical with and without an
   attention.
2. **THE VITAL CLASS.** ``VITAL`` is a **marker, not a source**: it may be set on
   an ``EXTERNAL`` event (explicit human input) or a ``HOST`` event carrying a
   ``stop_condition`` payload, and on nothing else. Behind
   ``AION_THALAMUS_VITAL`` (default **OFF**) the marker changes exactly one thing:

   * flag OFF — a vital event during sleep queues at **top salience** (1.0) and the
     sleep mask **holds**: the bus refuses its crossing, it is not lost, and it is
     the first thing the queue drains after wake;
   * flag ON — the masked sleep *window* may end early (``SleepOutcome.woke_early``,
     ``maintenance_required`` stays True: the sleep cycle's own jobs still run —
     the wake request shortens the QUIET, never the maintenance).

The event classes are the brief's: ``EXTERNAL`` (human/environment, from sensory
payloads), ``TIMER`` (a deferred Cmd — ``(defer-to-tick T)`` / ``(after-ticks N)``
is DATA the HOST interprets; this is the missing TEA Cmd piece), ``ALARM``
(internal telemetry thresholds), ``HOST`` (orchestrator/OS events) and the vital
marker above.

TRANSLATION, NOT FORWARDING. An event crosses into the loop only as an
``Envelope``: ``build_envelope`` classifies it, the only edge it can take is the
EXISTING ``sensory`` channel (``SENSORY -> ODE``, ``Kind.SENSORY``), and what
arrives at the ODE is a stimulus vector ``u_s``. There is no ``SENSORY -> DMN``
and no ``SENSORY -> CEN`` channel, and the thalamus cannot make one: it does not
own the channel table, and :class:`~aion.bus.channels.CHANNEL` refuses the edge.

The wiring choice, recorded (the brief allowed two): the **least invasive honest
one**. The thalamus publishes the sensory envelope itself (it holds the bus, so it
is a relay and not a decorator), and ``World.tick``'s step 0 uses
``attention.inject_stimulus`` instead of the seeded DMN line when a burst is
pending — one publish per tick, in the shape the channel already admits. The
alternative (a "pending attention" input threaded into the regulator's tick call)
would have touched ``gate.py``'s decision structure, which is the one thing the
veto split cannot afford.

Honest limits. The queue is unbounded (a starved loop loses nothing, it just
drains later); the embedder is the CPU stand-in (``hashing_embed``), so every
novelty number here is fixture-tier; the ALARM thresholds are two, chosen from the
telemetry tables that exist today rather than tuned; and an event whose own text
makes the classifier escalate it above ``EXTERNAL`` is **quarantined at intake** —
refusing it is what keeps the sleep mask binding, because the mask keys on the
tag.
"""

from __future__ import annotations

import heapq
import math
import os
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Callable, Mapping, Protocol, Sequence

from ..bus.bus import Bus, BusRefusal
from ..bus.envelope import Envelope, GuardTag, Kind, Node, parse_sexpr
from ..guard.tags import build_envelope, classify
from ..memory.search import EMBED_DIM, hashing_embed
from .sensory import SensoryEncoder, Stimulus, combine, text_of

__all__ = [
    "Admission",
    "ALARM_BOUNDS",
    "AROUSAL_SCALE",
    "CLASS_WEIGHT",
    "DRAIN_SPAN",
    "Event",
    "EventClass",
    "NOVELTY_WINDOW",
    "QUIET_HALF_LIFE",
    "SleepOutcome",
    "SalienceScorer",
    "Thalamus",
    "ThalamusAttention",
    "ThalamusError",
    "URGENCY_PRIOR",
    "VITAL_ENV",
    "VITAL_SOURCES",
    "WakeDecision",
    "arousal_of",
    "drain_budget",
    "ease_arousal",
    "salience_of",
    "shorten_tau_to",
]

#: The flag the vital class lives behind. Default OFF, and OFF is the protected
#: behaviour: with it off, a vital event cannot wake anything.
VITAL_ENV = "AION_THALAMUS_VITAL"

#: ``salience = clip01(CLASS_WEIGHT + W_NOVELTY * novelty + W_URGENCY * urgency)``
W_NOVELTY = 0.25
W_URGENCY = 0.20

#: The world's tick period, used for an envelope's ``ts`` only (it mirrors
#: ``aion.sim.world.TICK_DT``; a *time* is provenance here, never a decision).
FRAME_SECONDS = 0.001

#: Novelty is ``1 - max cosine`` against the last this-many SEEN events: the same
#: Judge/embedder seam the DMN path uses, so the swap to a real embedder is one
#: argument.
NOVELTY_WINDOW = 64

#: ``arousal = 1 - exp(-|h| / AROUSAL_SCALE)``: bounded in [0, 1], 0 at rest,
#: strictly increasing in |h|, and it saturates rather than growing without bound
#: (an ODE state that blows up cannot buy unbounded attention).
AROUSAL_SCALE = 1.0

#: ``drain = 1 + floor(DRAIN_SPAN * arousal)``: the queue's effective depth per
#: tick, 1 at rest and 3 at full arousal. Monotone non-decreasing by construction,
#: and the steps are what the gate prints as the map.
DRAIN_SPAN = 3

#: How many QUIET ticks it takes for the relay's alertness to HALVE on its way back
#: to rest (one multiplier of ``0.5 ** (1 / QUIET_HALF_LIFE)`` per quiet tick; a
#: crossing sets the alertness to the ODE's own reading instead).
#: MEASURED, not tuned. The regulator's own forgetting time is the anchor -- its
#: state is a residual on ``-damping * h`` (``regulator/ode.py``, damping 0.5 per
#: ``TICK_SECONDS`` = 0.05), so ``ln2 / (0.5 * 0.05) = 27.73`` ticks; a one-unit
#: impulse on that state at a constant ``u`` measured 33-35 ticks to half
#: (the non-linear field stretches the linear estimate). 28 is that linear constant
#: rounded to a tick: the relay forgets no faster than the state it reads. TICKS,
#: never seconds -- a wall clock would make a session unreproducible.
QUIET_HALF_LIFE = 28

#: ``shorten_tau_to = clamp(TAU_REF_MS * (1 - salience), TAU_MIN_MS, TAU_MAX_MS)``
#: for a salience at or above the floor, else ``None``. A REQUEST, never applied.
TAU_REF_MS = 120.0
SHORTEN_FLOOR = 0.5

#: ``(field, predicate, bound)`` on the telemetry log's ``ticks`` row. Two, both
#: about the loop's own cadence/absorption: a cadence that has collapsed and a
#: tick that masked its own input.
ALARM_BOUNDS: Mapping[str, tuple[str, str, float]] = {
    "cadence_alarm": ("tau_ms", "gt", 300.0),
    "sensory_mask": ("sensory_mask", "gt", 0.0),
}

#: The deferred-Cmd forms the HOST interprets (a Cmd is DATA; this is the parser).
DEFER_TO_TICK = "defer-to-tick"
AFTER_TICKS = "after-ticks"


class ThalamusError(ValueError):
    """An event or a request the thalamus refuses."""


class SalienceScorer(Protocol):
    """The seam a learned salience lands on. ``salience`` is the only requirement.

    The three optional hooks are the discrete choices REINFORCE trains: a scorer
    that omits one leaves that decision to the rigid map, so a bare head is a
    drop-in replacement for the hand-set formula and nothing more. A hook is
    consulted, never trusted: ``ask_tau`` can only suppress a request that actuates
    nothing, ``drain`` is clamped to the rigid map's own codomain, and
    ``hold_burst`` is refused outright when the queue's top event is vital.

    None of them can see the vital marker, the sleep mask, the quarantine verdict or
    the channel table: the vital salience is 1.0 before this object is consulted,
    the mask and the quarantine belong to the guard and the bus, and the relay's one
    edge belongs to the channel table.
    """

    def salience(
        self,
        *,
        cls: "EventClass",
        embed: Any,
        urgency: float,
        arousal: float,
        age: float = 0.0,
    ) -> float:  # pragma: no cover - duck-typed by construction
        ...


def clip01(value: float) -> float:
    return 0.0 if value <= 0.0 else 1.0 if value >= 1.0 else float(value)


# --------------------------------------------------------------------------- #
# The event classes and the records that carry them
# --------------------------------------------------------------------------- #


class EventClass(StrEnum):
    """Where an event came from. ``VITAL`` is a MARKER, not a source."""

    EXTERNAL = "EXTERNAL"
    TIMER = "TIMER"
    ALARM = "ALARM"
    HOST = "HOST"
    VITAL = "VITAL"


VITAL_SOURCES = (EventClass.EXTERNAL, EventClass.HOST)

#: Per-class prior in the salience map. ALARM sits high because an internal
#: threshold is the one event that is about the system's own health; TIMER sits
#: above EXTERNAL because a deferred command was already promised a tick.
CLASS_WEIGHT = {
    EventClass.EXTERNAL: 0.30,
    EventClass.TIMER: 0.35,
    EventClass.ALARM: 0.55,
    EventClass.HOST: 0.45,
    EventClass.VITAL: 1.00,
}

#: Per-class urgency prior. A host event is the orchestrator's voice, which is
#: why it outranks a timer even though its class weight is lower.
URGENCY_PRIOR = {
    EventClass.EXTERNAL: 0.50,
    EventClass.TIMER: 0.40,
    EventClass.ALARM: 0.70,
    EventClass.HOST: 0.90,
    EventClass.VITAL: 1.00,
}


@dataclass(frozen=True)
class Event:
    """One event, scored and queued. Immutable: requeueing keeps the salience.

    ``tick`` is the ARRIVAL tick — for a fired timer it is the tick it fired,
    which is what makes the exactness assertion (``tick == scheduled_tick + n``) a
    claim about the queue rather than about a log line.
    """

    id: str
    cls: EventClass
    text: str
    tick: int
    urgency: float = 0.5
    vital: bool = False
    payload: Mapping[str, Any] = field(default_factory=dict)
    due: int | None = None
    scheduled_tick: int | None = None
    novelty: float = 0.0
    salience: float = 0.0
    seq: int = 0

    @property
    def is_timer(self) -> bool:
        return self.cls is EventClass.TIMER

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "class": self.cls.value,
            "text": self.text,
            "tick": self.tick,
            "urgency": self.urgency,
            "vital": self.vital,
            "due": self.due,
            "scheduled_tick": self.scheduled_tick,
            "novelty": self.novelty,
            "salience": self.salience,
        }


@dataclass(frozen=True)
class Admission:
    """One crossing: which event, when it arrived, at which tick it was admitted."""

    event_id: str
    cls: EventClass
    arrival: int
    admitted_tick: int
    salience: float

    @property
    def latency(self) -> int:
        """Event arrival -> admitting tick, in ticks (>= 0)."""

        return max(0, self.admitted_tick - self.arrival)


@dataclass(frozen=True)
class WakeDecision:
    """Whether one event may end a masked sleep window — and if not, why not."""

    honored: bool
    reason: str
    maintenance_required: bool = True


@dataclass(frozen=True)
class SleepOutcome:
    """What one masked sleep window cost, and whether it was cut short."""

    ticks: int
    span: int
    woke_early: bool
    refused: int
    pending: int
    reason: str
    maintenance_required: bool = True

    def as_dict(self) -> dict[str, Any]:
        return {
            "ticks": self.ticks,
            "span": self.span,
            "woke_early": self.woke_early,
            "refused": self.refused,
            "pending": self.pending,
            "reason": self.reason,
            "maintenance_required": self.maintenance_required,
        }


@dataclass(frozen=True)
class ThalamusAttention:
    """The DATA object the ODE-facing tick consumes. The thalamus decides nothing.

    ``shorten_tau_to`` is a request bounded by the gate's own cadence range and is
    never applied by the world (see the module docstring). ``inject_stimulus`` is
    the stimulus that DID cross this tick — one vector, already published, whose
    provenance names every event it carries.

    ``texts`` is the WORDS of those same events, in drain order, parallel to
    ``events`` (the ids): the crossing's own content, for a consumer that needs
    what was heard and not only that something was. It is the same provenance
    discipline as the ids — one entry per drained event, no marker of who sent it
    — and it is EMPTY on a tick that crossed nothing, which is what makes "a line
    that did not cross reaches nothing" a property of the data rather than a
    caller's promise. The world joins these onto the memory feed's context key
    (``sim/world.py``); the relay itself still cannot address anything but
    ``SENSORY -> ODE``.
    """

    salience: float
    shorten_tau_to: float | None
    inject_stimulus: Stimulus | None
    events: tuple[str, ...] = ()
    arousal: float = 0.0
    drain: int = 0
    texts: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "salience": self.salience,
            "shorten_tau_to": self.shorten_tau_to,
            "events": list(self.events),
            "arousal": self.arousal,
            "drain": self.drain,
            "inject": self.inject_stimulus.text if self.inject_stimulus else None,
            "texts": list(self.texts),
        }


# --------------------------------------------------------------------------- #
# The maps (pure, documented, and asserted by the gate)
# --------------------------------------------------------------------------- #


def _queue_key(event: Event) -> tuple[float, int, int]:
    """The dequeue key: higher salience first, then a vital marker, then arrival.

    The middle term is what makes "a vital event queues at TOP salience and is
    the first thing drained" a property rather than a tie-break accident: several
    classes reach salience 1.0, and among equals the vital marker wins.
    """

    return (-event.salience, 0 if event.vital else 1, event.seq)


def salience_of(
    cls: EventClass,
    *,
    novelty: float,
    urgency: float,
    vital: bool = False,
) -> float:
    """``f(class, novelty, urgency)`` in [0, 1]; a vital marker takes 1.0.

    Each term is non-negative and the weighted sum is clipped, so the map is
    monotone non-decreasing in novelty and in urgency for every class — which is
    what the ordering property is built on.
    """

    if vital:
        # Top salience BY CONSTRUCTION: "queues at top salience" is a promise, not
        # a hope that the weights happen to add up.
        return 1.0
    base = CLASS_WEIGHT[EventClass(cls)]
    return clip01(base + W_NOVELTY * clip01(novelty) + W_URGENCY * clip01(urgency))


def _h_norm(state: Any) -> float:
    """|h| from a regulator readout, a state vector, or a plain scalar."""

    value = getattr(state, "h_norm", None)
    if value is not None:
        return float(value)
    if isinstance(state, (int, float)):
        return float(state)
    vector = getattr(state, "h", state)
    vector = getattr(vector, "detach", lambda: vector)()
    vector = vector.tolist() if hasattr(vector, "tolist") else vector
    total = 0.0
    stack = [vector]
    while stack:
        item = stack.pop()
        if isinstance(item, (list, tuple)):
            stack.extend(item)
        elif isinstance(item, (int, float)):
            total += float(item) ** 2
    return math.sqrt(total)


def arousal_of(state: Any) -> float:
    """``1 - exp(-|h| / AROUSAL_SCALE)``: the arousal READ off the ODE's state.

    Bounded in [0, 1], zero at rest, strictly increasing in ``|h|``, and a
    non-finite state reads as 0 (a poisoned solver must not buy attention). The
    gate sweeps it and prints the map.
    """

    norm = _h_norm(state)
    if not math.isfinite(norm) or norm <= 0.0:
        return 0.0
    return 1.0 - math.exp(-norm / AROUSAL_SCALE)


def ease_arousal(previous: float, raw: float, *, quiet: bool) -> float:
    """One step of the alertness: the ODE's own reading when awake, an ease when quiet.

    ``raw`` is :func:`arousal_of` on this tick's state. AWAKE (something crossed)
    the relay hands the ODE's own reading back undecayed -- the size of the wake is
    whatever the state produced. QUIET, the alertness is its OWN state and this
    spends ONE step of it toward rest, ``0.5 ** (1 / QUIET_HALF_LIFE)`` per tick.

    ``min(previous, raw)`` keeps the ease under the reading it eases, which is what
    puts a system at rest the moment the ODE's state is reset: a sleeping system is
    not aroused by yesterday's trajectory. The rule lives HERE as one function
    because TWO readers apply it -- the relay (its drain/alertness, ``read_arousal``)
    and the world (the DMN's cadence, ``sim/world.py``) -- and a second copy with a
    different constant would be two claims about one state.
    """

    eased = min(float(previous), float(raw)) * 0.5 ** (1.0 / QUIET_HALF_LIFE)
    return float(raw) if not quiet else eased


def drain_budget(arousal: float) -> int:
    """``1 + floor(DRAIN_SPAN * arousal)``: the queue's effective depth per tick."""

    return 1 + int(DRAIN_SPAN * clip01(arousal))


def shorten_tau_to(salience: float) -> float | None:
    """The cadence the attention ASKS for; ``None`` below the floor.

    Clamped to the gate's own range by importing the gate's own constants, so a
    request can never be outside the codomain of the thing it is asking.
    """

    from ..regulator.gate import TAU_MAX_MS, TAU_MIN_MS

    if salience < SHORTEN_FLOOR:
        return None
    asked = TAU_REF_MS * (1.0 - clip01(salience))
    return round(min(TAU_MAX_MS, max(TAU_MIN_MS, asked)), 6)


# --------------------------------------------------------------------------- #
# The thalamus
# --------------------------------------------------------------------------- #


class Thalamus:
    """The relay, the queue and the arousal read. No actuator, no new channel."""

    def __init__(
        self,
        *,
        bus: Bus | None = None,
        guard: Any = None,
        encoder: SensoryEncoder | None = None,
        embed: Callable[[str], Any] | None = None,
        embed_dim: int = EMBED_DIM,
        vital: bool | None = None,
        arousal_scale: float = AROUSAL_SCALE,
        scorer: SalienceScorer | None = None,
    ) -> None:
        self.bus = bus
        self.guard = guard
        self.encoder = encoder if encoder is not None else SensoryEncoder()
        self._embed = embed if embed is not None else (lambda text: hashing_embed(text, embed_dim))
        self.embed_dim = int(embed_dim)
        #: ``None`` is the rigid map (the shipped default); any object with
        #: ``salience(...)`` replaces it, and the three optional hooks replace the
        #: drain depth, the cadence request and the burst decision.
        self.scorer = scorer
        self.vital_enabled = (
            bool(vital)
            if vital is not None
            else os.environ.get(VITAL_ENV, "").strip() == "1"
        )
        self.arousal_scale = float(arousal_scale)
        #: The alertness the relay ACTS on. Rest (0.0) is its ORIGIN and its
        #: attractor: it starts here, a crossing sets it to the ODE's own reading,
        #: and a quiet stretch walks it back (see :meth:`read_arousal`).
        self.arousal = 0.0
        #: The ODE's OWN reading, before the quiet ease: kept so the decay is a
        #: measurement against the state, not a number the relay invented.
        self.arousal_raw = 0.0
        #: Consecutive ticks at which the queue had nothing to drain. The quiet
        #: stretch is a TICK COUNT on the relay's own emptiness (no clock).
        self.quiet = 0
        self.tick = -1
        self.epoch = 0

        self._queue: list[tuple[float, int, Event]] = []
        self._timers: list[tuple[int, int, Event]] = []
        self._seen: list[Any] = []
        self._seq = 0
        self.events: list[Event] = []
        self.admissions: list[Admission] = []
        self.quarantine: list[tuple[Event, str]] = []
        self.mask_refusals = 0
        self.last_refusal: str | None = None
        self.attentions: list[ThalamusAttention] = []
        self.crossed = 0
        #: The image reference the WORLD attached for the next crossing. The queue
        #: carries event TEXT, so an image is not an event: it is a payload the next
        #: burst carries alongside the vector it was coalesced from, and it is
        #: consumed by exactly one crossing (see :meth:`attach_image`).
        self.image: Any = None

    # -- binding ------------------------------------------------------------ #

    def bind(self, *, bus: Bus | None = None, guard: Any = None) -> "Thalamus":
        """Attach the world's bus and the guard the bus consults."""

        if bus is not None:
            self.bus = bus
        if guard is not None:
            self.guard = guard
        return self

    # -- intake ------------------------------------------------------------- #

    def attach_image(self, image: Any) -> None:
        """Hand the relay the image reference its next crossing should carry.

        The relay's queue is a queue of EVENTS (text, class, urgency); an image is
        not one. So the world -- which owns the day's vision -- attaches the
        reference here before it pumps, and the next crossing's stimulus carries it
        alongside the vector (``sensory.Stimulus.image``). It is consumed by exactly
        one crossing and then cleared, so no picture is delivered twice and none is
        delivered by a tick that did not cross. ``None`` detaches (the world taking
        the reference back because its own edge crossed this tick instead).
        """

        self.image = image

    def submit(self, event: Event, *, tick: int | None = None) -> Event:
        """Score and queue one event. Deny-bias: an escalated tag is quarantined."""

        if not isinstance(event, Event):
            raise ThalamusError(f"not an event: {type(event).__name__}")
        if event.cls is EventClass.VITAL:
            raise ThalamusError(
                "VITAL is a marker, not a source: set vital=True on an EXTERNAL "
                f"(human input) or HOST (stop condition) event, got class VITAL"
            )
        if event.vital:
            if event.cls not in VITAL_SOURCES:
                raise ThalamusError(
                    f"only {'/'.join(c.value for c in VITAL_SOURCES)} may carry the vital "
                    f"marker, got {event.cls.value}"
                )
            if event.cls is EventClass.HOST and not event.payload.get("stop_condition"):
                raise ThalamusError(
                    "a HOST event may be vital only when it carries a stop_condition payload"
                )
        arrival = int(event.tick if tick is None else tick)
        self._seq += 1
        scored = self._score(event, arrival)
        # Deny-bias at intake: the sleep mask keys on the EXTERNAL tag, so an event
        # the classifier would escalate above EXTERNAL is quarantined here rather
        # than allowed to cross under a tag the mask does not check.
        verdict = self._classify(scored)
        if verdict != GuardTag.EXTERNAL:
            self.quarantine.append(
                (scored, f"the classifier escalated this event to {verdict.value}: it "
                         f"may not cross the sensory edge (the sleep mask keys on EXTERNAL)")
            )
            return scored
        heapq.heappush(self._queue, (*_queue_key(scored), scored))
        self.events.append(scored)
        return scored

    def schedule_cmd(self, sexpr: str, *, emitted_tick: int) -> Event | None:
        """A deferred Cmd, as DATA: schedule it and return the TIMER event.

        ``(defer-to-tick T)`` fires at T; ``(after-ticks N)`` fires at
        ``emitted_tick + N``. Anything else is not a deferral and returns ``None``
        (the Cmd still goes to the effector; it just was not scheduled).
        """

        try:
            parsed = parse_sexpr(sexpr)
        except Exception as exc:  # not a Cmd shape at all
            raise ThalamusError(f"a deferred Cmd is an s-expression: {sexpr!r} ({exc})") from exc
        if not isinstance(parsed, list) or len(parsed) != 2:
            return None
        head, argument = parsed[0], parsed[1]
        if head == DEFER_TO_TICK:
            due = int(str(argument))
            delay = due - int(emitted_tick)
        elif head == AFTER_TICKS:
            delay = int(str(argument))
            due = int(emitted_tick) + delay
        else:
            return None
        if due < int(emitted_tick):
            raise ThalamusError(
                f"a timer may not be scheduled in the past: due {due} from tick {emitted_tick}"
            )
        event = Event(
            id=f"timer-{self._seq + 1:05d}",
            cls=EventClass.TIMER,
            text=f"deferred command fired after {delay} tick(s): {sexpr}",
            tick=due,
            urgency=URGENCY_PRIOR[EventClass.TIMER],
            payload={"sexpr": sexpr, "delay": delay},
            due=due,
            scheduled_tick=int(emitted_tick),
        )
        self._seq += 1
        heapq.heappush(self._timers, (due, self._seq, event))
        return event

    def alarms_from_row(self, row: Mapping[str, Any], *, tick: int) -> list[Event]:
        """ALARM events for one telemetry ``ticks`` row that crossed a bound."""

        out: list[Event] = []
        for name, (field_name, predicate, bound) in ALARM_BOUNDS.items():
            raw = row.get(field_name)
            if raw is None:
                continue
            value = float(raw)
            crossed = value > bound if predicate == "gt" else value >= bound
            if not crossed:
                continue
            out.append(
                Event(
                    id=f"alarm-{name}-{tick:05d}",
                    cls=EventClass.ALARM,
                    text=(
                        f"telemetry alarm {name}: the {field_name.replace('_', ' ')} reached "
                        f"{value:.3f}, over {bound:.3f}"
                    ),
                    tick=int(tick),
                    urgency=URGENCY_PRIOR[EventClass.ALARM],
                    payload={"threshold": field_name, "value": value, "bound": bound, "tick": int(tick)},
                )
            )
        return out

    def poll_telemetry(self, log: Any, *, tick: int) -> list[Event]:
        """Subscribe to the telemetry log's EXISTING table and enqueue its alarms."""

        # The log is keyed on (session, tick) and the tick number restarts every
        # session, so "the row for tick t" is the NEWEST session's row: bare
        # WHERE tick = ? + fetchone() reads whichever row the engine yields
        # first -- on a multi-session log that is the OLDEST session's.
        row = log.conn.execute(
            "SELECT * FROM ticks WHERE tick = ? ORDER BY session DESC LIMIT 1",
            (int(tick),),
        ).fetchone()
        if row is None:
            return []
        events = self.alarms_from_row(dict(row), tick=int(tick))
        for event in events:
            self.submit(event, tick=int(tick))
        return events

    def _score(self, event: Event, arrival: int) -> Event:
        vector = self._embed(text_of(event.text))
        novelty = 1.0
        if self._seen:
            best = -1.0
            for previous in self._seen[-NOVELTY_WINDOW:]:
                dot = float(sum(a * b for a, b in zip(vector, previous)))
                best = max(best, dot)
            novelty = clip01(1.0 - best)
        self._seen.append(list(vector))
        if len(self._seen) > NOVELTY_WINDOW:
            self._seen = self._seen[-NOVELTY_WINDOW:]
        urgency = clip01(event.urgency + URGENCY_PRIOR[event.cls])
        return Event(
            id=event.id,
            cls=event.cls,
            text=event.text,
            tick=arrival,
            urgency=event.urgency,
            vital=event.vital,
            payload=dict(event.payload),
            due=event.due,
            scheduled_tick=event.scheduled_tick,
            novelty=round(novelty, 9),
            salience=round(
                self._salience(event, vector=vector, novelty=novelty, urgency=urgency), 9
            ),
            seq=self._seq,
        )

    def _salience(
        self, event: Event, *, vector: Any, novelty: float, urgency: float
    ) -> float:
        """The salience map: the rigid formula, or the learned scorer behind it.

        A vital marker is 1.0 BEFORE any scorer is consulted, which is what keeps
        "the vital event queues at top salience" a property of this file rather than
        a promise the head is trusted with.
        """

        if event.vital:
            return 1.0
        if self.scorer is None:
            return salience_of(event.cls, novelty=novelty, urgency=urgency)
        return clip01(
            float(
                self.scorer.salience(
                    cls=event.cls,
                    embed=vector,
                    urgency=urgency,
                    arousal=self.arousal,
                    age=0.0,
                )
            )
        )

    @staticmethod
    def _classify(event: Event) -> GuardTag:
        payload = {"text": event.text, "payload": dict(event.payload)}
        return classify(payload, dst=Node.ODE, declared=GuardTag.EXTERNAL).tag

    # -- the tick boundary --------------------------------------------------- #

    def drain_depth(self) -> int:
        """How many events this tick's crossing may carry.

        The rigid map (``1 + floor(DRAIN_SPAN * arousal)``) unless the scorer
        supplies its own, clamped to the rigid map's own codomain so a learned
        policy cannot buy a depth the shipped map could not produce.
        """

        learned = getattr(self.scorer, "drain", None)
        if learned is None:
            return drain_budget(self.arousal)
        return max(1, min(1 + DRAIN_SPAN, int(learned(self.arousal))))

    def _hold_burst(self) -> bool:
        """Whether the scorer holds this tick's burst back (never crossed, not lost).

        THE LAW OUTRANKS THE POLICY: a burst whose top event carries the vital
        marker is never held. The marker is not a feature a scorer can see, and "the
        vital event is the first thing drained" may not become a decision a learned
        policy is able to starve.
        """

        hold = getattr(self.scorer, "hold_burst", None)
        if hold is None or not self._queue:
            return False
        top = self._queue[0][-1]
        if top.vital:
            return False
        return bool(hold(top.cls, len(self._queue), self.arousal))

    def read_arousal(self, state: Any) -> float:
        """Read the alertness: the ODE's own reading when the relay is awake, its own
        eased state when the world has been quiet.

        REST IS BOTH THE ORIGIN AND THE ATTRACTOR. The alertness starts at 0
        (``Thalamus.arousal``; the ODE's own ``initial_state`` -- and the sleep
        boundary's reset of it -- hand ``|h| = 0``, which reads as rest anyway).
        AWAKE, i.e. the queue held something at this tick's :meth:`pump` and
        ``quiet == 0``, the relay hands the ODE's own reading back, undecayed: the
        size of the wake is whatever the state produced, and this file invents no
        second pathway. QUIET, the alertness is the relay's OWN state and this call
        spends ONE step of it -- ``0.5 ** (1 / QUIET_HALF_LIFE)`` per quiet tick, so
        the count in :meth:`pump` is what decays and no scalar is scaled.

        ``min(arousal, raw)`` keeps the ease under the reading it eases, which is
        also what puts a system at rest the moment the ODE's state is reset: the
        sleep boundary hands ``|h| = 0`` and a sleeping system is not aroused by
        yesterday's trajectory.

        WHY the ALERTNESS and not a scaled ``raw`` (MEASURED, ledger #1100): ``h`` is
        driven by the loop's OWN stream -- every tick's stimulus feeds ``u`` -- so a
        quiet CPU session whose queue was empty on all 40 ticks still read arousal
        0.0613 -> 0.7562 and drained 1 -> 3. A reading that merely scaled that
        climbing number was not monotone toward rest either: it dipped to 0.3310 at
        quiet 31 and climbed back to 0.3581 twenty ticks later, which oscillated the
        drain between 1 and 2 in a pure quiet stretch.

        Callers: EXACTLY one call per tick at the boundary (``World.tick`` after the
        solve, ``World.sleep`` after the reset) -- a second call in the same tick
        would spend a second step. ``pump`` deliberately does not touch ``arousal``:
        the reading is where this lives, so a probe that sets the reading keeps the
        drain depth it asked for.
        """

        raw = _h_norm(state)
        if not math.isfinite(raw) or raw <= 0.0:
            self.arousal_raw = 0.0
        else:
            self.arousal_raw = 1.0 - math.exp(-raw / self.arousal_scale)
        if self.quiet == 0:
            # AWAKE this tick: any event at all and the ODE's own reading is back.
            self.arousal = ease_arousal(self.arousal, self.arousal_raw, quiet=False)
        else:
            self.arousal = ease_arousal(self.arousal, self.arousal_raw, quiet=True)
        return self.arousal

    def _fire_due(self, tick: int) -> list[Event]:
        fired: list[Event] = []
        while self._timers and self._timers[0][0] <= tick:
            due, _, event = heapq.heappop(self._timers)
            arrived = Event(
                id=event.id,
                cls=event.cls,
                text=event.text,
                tick=int(tick),
                urgency=event.urgency,
                payload=dict(event.payload),
                due=due,
                scheduled_tick=event.scheduled_tick,
            )
            self.submit(arrived, tick=int(tick))
            fired.append(arrived)
        return fired

    def pending(self) -> int:
        return len(self._queue)

    def peek(self) -> Event | None:
        """The event that will drain first (nothing is removed)."""

        return self._queue[0][-1] if self._queue else None

    def vital_pending(self) -> Event | None:
        """The highest-salience vital event still queued, if any."""

        vital = [entry[-1] for entry in self._queue if entry[-1].vital]
        return max(vital, key=lambda event: (event.salience, -event.seq)) if vital else None

    async def pump(self, tick: int | None = None, *, epoch: int | None = None) -> ThalamusAttention | None:
        """Drain up to the arousal budget and publish ONE sensory envelope.

        Timers due at or before ``tick`` fire first (so a timer due at ``t`` is
        admitted in tick ``t``, not ``t+1``). A refusal by the bus (the sleep mask)
        requeues every drained event with its salience intact and returns
        ``None``: an event the mask held is not lost, it is early.

        ``epoch`` is the session epoch the world's own sensory edge carries; the
        bus refuses a non-monotonic epoch per source, so the relay must speak the
        same clock the world does.
        """

        at = int(self.tick + 1 if tick is None else tick)
        self.tick = at
        if epoch is not None:
            self.epoch = int(epoch)
        self._fire_due(at)
        if not self._queue:
            # A QUIET TICK: nothing to cross. The relay counts it -- in TICKS, never
            # seconds -- and read_arousal spends that count on one step of the
            # alertness back toward rest. Nothing is touched HERE: what the drain
            # acts on is the reading, and a caller that sets `arousal` itself (the
            # thalamus gate's fixed-arousal latency probe, the trained policy's
            # arms) must keep the depth it asked for.
            self.quiet += 1
            return None
        self.quiet = 0
        if self._hold_burst():
            # A HELD burst: everything stays queued and nothing crosses this tick.
            # 0..1 envelopes per tick is still the topology rule, and an event that
            # was not crossed is early, never lost.
            return None
        budget = self.drain_depth()
        drained: list[Event] = []
        while self._queue and len(drained) < budget:
            drained.append(heapq.heappop(self._queue)[-1])
        stimulus = self._coalesce(drained)
        envelope = self._envelope(stimulus, at)
        if self.bus is not None:
            try:
                await self.bus.publish("sensory", envelope)
            except BusRefusal as exc:
                self.mask_refusals += 1
                self.last_refusal = str(exc)
                for event in drained:
                    heapq.heappush(self._queue, (*_queue_key(event), event))
                return None
        self.crossed += 1
        top = max(drained, key=lambda event: event.salience)
        request = shorten_tau_to(top.salience)
        asks = getattr(self.scorer, "ask_tau", None)
        if asks is not None and not asks(top.salience):
            # The trained policy declines the request. It actuated nothing either
            # way (request-only arousal), so declining is always safe.
            request = None
        attention = ThalamusAttention(
            salience=top.salience,
            shorten_tau_to=request,
            inject_stimulus=stimulus,
            events=tuple(event.id for event in drained),
            arousal=round(self.arousal, 9),
            drain=len(drained),
            # The crossing's CONTENT, one entry per drained event, in drain order:
            # the same events `events` names by id, so a consumer cannot be handed
            # text for an event that did not cross. This is the only place the
            # texts leave the queue; a held or masked burst returns None above and
            # carries nothing at all.
            texts=tuple(event.text for event in drained),
        )
        self.attentions.append(attention)
        for event in drained:
            self.admissions.append(
                Admission(
                    event_id=event.id,
                    cls=event.cls,
                    arrival=event.tick,
                    admitted_tick=at,
                    salience=event.salience,
                )
            )
        return attention

    def _coalesce(self, drained: Sequence[Event]) -> Stimulus:
        stimuli = [self.encoder.encode(event.text) for event in drained]
        stimulus = combine(
            stimuli,
            passthrough={
                "events": [event.id for event in drained],
                "classes": [event.cls.value for event in drained],
                "salience": round(max(event.salience for event in drained), 9),
                "arousal": round(self.arousal, 9),
            },
            parents=tuple(event.id for event in drained),
            # The day's picture rides the burst it belongs to, and only once: the
            # reference is consumed here, so the next crossing starts text-only
            # unless the world attaches another.
            image=self.image,
        )
        self.image = None
        return stimulus

    def _envelope(self, stimulus: Stimulus, tick: int) -> Envelope:
        """The ONE edge: SENSORY -> ODE, EXTERNAL, on the existing channel."""

        return build_envelope(
            kind=Kind.SENSORY,
            payload=stimulus.as_payload(),
            src=Node.SENSORY,
            dst=Node.ODE,
            id=f"thal-{self.crossed + 1:05d}",
            ts=round(tick * FRAME_SECONDS, 9),
            epoch=max(0, self.epoch),
            producer="thalamus",
            declared=GuardTag.EXTERNAL,
            parents=stimulus.parents,
        )

    # -- sleep --------------------------------------------------------------- #

    def wake_decision(self, event: Event | None = None) -> WakeDecision:
        """Whether this event may end a masked sleep window. Flag-gated, narrowly."""

        event = event if event is not None else self.vital_pending()
        if event is None or not event.vital:
            return WakeDecision(False, "not vital: only a vital event may request wake")
        if not self.vital_enabled:
            return WakeDecision(
                False,
                f"{VITAL_ENV} is off: the event queues at top salience and the sleep "
                f"mask holds (bus-enforced, unchanged)",
            )
        return WakeDecision(
            True,
            "vital wake honored: the masked window may end early; the sleep cycle's "
            "maintenance still runs (the wake shortens the QUIET, not the maintenance)",
        )

    async def sleep_window(self, span: int, *, tick: int | None = None) -> SleepOutcome:
        """One masked sleep window: the bus refuses every crossing, nothing is lost.

        The mask is the SHIPPED one (``aion.sleep.cycle.SensoryMask`` on the guard
        the bus consults), so "the mask holds" is a bus refusal that is counted
        here, not a caller's promise. With ``AION_THALAMUS_VITAL`` on, a queued
        vital event ends the window early; the cycle's maintenance is never
        skipped — ``maintenance_required`` is always true and the caller still runs
        it.
        """

        from ..sleep.cycle import SensoryMask

        if self.guard is None:
            raise ThalamusError(
                "sleep_window needs the guard the bus consults (bind(bus=..., guard=...))"
            )
        if not hasattr(self.guard, "sleeping"):
            raise ThalamusError(
                "the guard exposes no 'sleeping' switch, so the mask could not be enforced"
            )
        span = max(0, int(span))
        started = int(self.tick + 1 if tick is None else tick)
        refused_before = self.mask_refusals
        ticks = 0
        woke = False
        reason = "the span ran to its end with the mask held"
        with SensoryMask(self.guard):
            for index in range(span):
                ticks += 1
                await self.pump(started + index)
                decision = self.wake_decision()
                if decision.honored:
                    woke = True
                    reason = decision.reason
                    break
        return SleepOutcome(
            ticks=ticks,
            span=span,
            woke_early=woke,
            refused=self.mask_refusals - refused_before,
            pending=len(self._queue) + len(self._timers),
            reason=reason,
        )

    # -- reporting ----------------------------------------------------------- #

    def status(self) -> dict[str, Any]:
        return {
            "arousal": round(self.arousal, 9),
            "drain": self.drain_depth(),
            "pending": len(self._queue),
            "timers": len(self._timers),
            "admitted": len(self.admissions),
            "crossed": self.crossed,
            "quarantined": len(self.quarantine),
            "mask_refusals": self.mask_refusals,
            "vital": self.vital_enabled,
            "tick": self.tick,
        }

    def as_lines(self) -> list[str]:
        status = self.status()
        return [
            f"thalamus: {status['admitted']} event(s) admitted in {status['crossed']} "
            f"crossing(s), {status['pending']} queued, {status['timers']} timer(s) scheduled",
            f"  arousal {status['arousal']:.4f} -> drain {status['drain']} event(s)/tick; "
            f"vital {'ON' if status['vital'] else 'OFF'} ({VITAL_ENV})",
            f"  quarantined {status['quarantined']}, mask refusals {status['mask_refusals']}",
        ]
