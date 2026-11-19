#!/usr/bin/env python3
"""aion/real/chat.py — THE CHAT SURFACE: a free-running loop that hears and speaks.

WHAT THIS IS. One ``World``, one session, and a loop that ticks on its OWN cadence
— forever, or until ``:quit``. A line typed by a human is submitted as an EVENT to
the relay the architecture already has (``Thalamus.submit``), the same door every
other event source uses; the loop picks it up when the relay's pump drains it, at
its own arousal-scaled depth and in SALIENCE ORDER. The loop never blocks on
input, never waits for a keystroke, and never treats a message as a turn.

WHY HEARING AND NOT INJECTION. The human's line does NOT become the tick's
sensory line, the memory feed's retrieval key, or the DMN's context. There is no
seam for it to enter through: ``World.tick`` takes the curriculum's rotation and
nothing else (this unit added no kwarg; ``git diff`` against HEAD shows no change
to ``sim/world.py``). What an event DOES do is what hearing is in this
architecture — it crosses the relay's one existing edge (``SENSORY -> ODE``, the
``EXTERNAL`` tag, one envelope per crossing) with its text encoded into the 8-dim
stimulus, and from there the line's effect is DYNAMICAL: the ODE's state moves,
arousal is read off it, the drain depth and the cadence request follow, and the
gate may admit differently. The generator's train of thought is its own.

MEASURED (CPU tier, level 2, 29-slot ingested store, 10 ticks, one crossing at
tick 3): compared tick by tick against a control run with no events at all, the
day rows' ``retrieved`` set, ``association`` material, ``candidate`` text and
``candidate`` seed are IDENTICAL on every tick — including the crossing tick — and
``|h|`` differs from the crossing tick onward. So the event perturbed the regulator
(the ODE state) and never the retrieval key: the no-injection law is a measurement
here, not a promise. The gate asserts exactly that, by name.

SPEECH IS NOT SPECIAL EITHER. What the loop emits is what it says, and it says it
on its own schedule: the renderer's narration whenever the CEN's reduction reaches
the render edge (i.e. on admitted ticks — that is the gate's own executive
function doing its job, not a reply), and the effector's disposition of the loop's
own Cmd. There is no addressee and no reply framing. THE INTERNALS ARE NOT SPEECH:
the semvec, ``|h|``, the loads, the gate's readout are TELEMETRY, printed only at
``--verbosity full`` and behind a ``#`` marker so an observer can never mistake an
internal for the agent talking. The compact default prints OUTPUTS ONLY.

NO SENDER PRIVILEGE. The driver submits ``Event(id=..., cls=EXTERNAL, text=...,
tick=...)`` and nothing else — the constructor's own fields, no marker, no payload,
no urgency override. The relay scores novelty and salience on the TEXT like any
other event, so a line the loop has already heard scores lower novelty. It cannot
behave differently because a person typed it, because nothing in the event says so.

THE SHAPE.

  * THE LOOP IS THE FRAME (``run_loop``). One iteration = at most one tick: drain
    whatever the inbox holds into events, tick, print, pace (``--tick-s``).
  * THE READER IS A TASK (``_reader``). A daemon thread blocks on ``input()`` and
    posts the raw text with ``call_soon_threadsafe``. Typing never pauses the
    agent. (A daemon thread rather than ``asyncio.to_thread``: ``asyncio.run``
    joins the default executor on the way out, so a reader parked in ``input()``
    would hang the exit behind a keystroke that is never coming. The daemon is
    skipped by ``threading._shutdown`` and the post is guarded against a closed
    loop.)
  * ONE OWNER FOR THE RELAY. The reader posts TEXT; the LOOP calls ``submit``.
    ``Thalamus.submit`` mutates the relay's heap and ``pump`` drains it, so a
    second writer in the reader thread would be a data race the relay does not
    guard. The queue is the thread boundary; the relay has exactly one writer.
  * COMMANDS ARE THE DRIVER'S (``:quit`` ``:sleep`` ``:status``), never events:
    they are the observer's controls over a process, not things the agent hears.
    They arrive on the same inbox and are handled by the loop.

TWO TIERS. default = the CPU tier: fixture seats, deterministic, no network, no
GPU, no model — the same scripted inputs give the same outputs, which is what
makes ``tests/world/test_chat.py`` a claim rather than a transcript. ``--live`` =
the four seats resident under the GPU lock for the session, placed as
``seats.DEVICES`` records (dmn+cen on Vulkan0, renderer+embedder on Vulkan1), using
``seats``' own bring-up shapes and ``live_dmn``'s seam; a seat that does not answer
is the loud typed error, never a silent fall back to fixtures. A human's line does
not reach the live DMN's prompt either — that is the ruling above, and it holds in
both tiers.

COMMANDS AND CADENCE. ``--tick-s`` is a PRINT CADENCE, never a law: the loop's own
pacing, and no number asserted anywhere in this tree reads a wall clock.
``--verbosity compact|full`` is a VIEW of the same stream; the loop's behaviour is
identical either way.

WHAT THIS DRIVER DOES NOT DO. It writes nothing to memory the loop did not write:
no transcript slot, no second store, no table of messages. The store and the
working set stay flat across a session (the gate asserts it); the one thing that
grows is the world's own day log, which is what a run's record IS.

BUDGET (CPU tier, MEASURED): ~18 ms of loop per tick on a level-2 ingested store
(29 slots), plus ~1 s of curriculum ingest at open.

THE ACTING STREAM'S RECORDED GAP. The loop's Cmd is ``(emit slot-N)``, which the
effector's whitelist refuses BY DESIGN (the whitelist is a security surface:
``read-file``, ``http-get``, ``prolog-query``). The driver prints that disposition
as the acting stream — the command the loop attempted and the journal's reason it
did not run. Making ``emit`` real is the recorded gap (ledger'd since w-eff) and is
NOT this unit's: when it lands, actions appear in the same place.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence, TextIO

LANE = Path(__file__).resolve().parents[1]
METACIRCULAR = Path(__file__).resolve().parent / "metacircular"
for _path in (LANE, METACIRCULAR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from aion.effect.executor import Executor, ExecutorConfig   # noqa: E402
from aion.interface.thalamus import Event, EventClass, Thalamus  # noqa: E402
from aion.sim.world import SimConfig, World                 # noqa: E402
from aion.training.curriculum import Curriculum              # noqa: E402

#: The curriculum level a session ingests. Level 2 is the system's own wiring
#: diagram — the material a person chatting with this thing is most likely to ask
#: about — and it is the level every existing feed/e2e gate drives, so a chat
#: session's retrieval numbers are comparable with theirs.
LEVEL = 2

#: The observer's commands. They never become events: they are controls over the
#: process, not things the agent hears.
COMMANDS = (":quit", ":sleep", ":status")

#: The prompt, printed ONCE (a per-turn prompt would be the request/response shape
#: this driver exists not to be).
BANNER = "listening; :quit :sleep :status  (the loop ticks on its own)"

#: The telemetry marker. Everything the loop EMITS prints bare; everything the
#: observer can see into the loop prints behind this, so an internal is never
#: mistakable for the agent speaking.
TELEMETRY = "#"

VERBOSITIES = ("compact", "full")

#: The reader's end-of-input sentinel. NOT a user command: EOF means "nothing more
#: is coming", so the loop runs ONE more tick — the lines already heard get their
#: crossing — and then closes. (A piped one-liner therefore still gets an answer.)
_EOF = "\x04"


# --------------------------------------------------------------------------- #
# The session
# --------------------------------------------------------------------------- #


@dataclass
class Chat:
    """One chat session over ONE World: the state persists tick to tick.

    The ODE's ``h``, the store, the epoch book, the tabled goals, the feed's rate
    limiter and the relay's queue are the world's, so they carry across the whole
    session exactly as they carry across the ticks of a ``wake()``.
    """

    world: World
    level: int = LEVEL
    label: str = "cpu (fixture seats)"
    ingest: bool = True
    dream: Any = None
    dreamer: Any = None
    swap: Any = None
    #: The slots the curriculum wrote at open (0 when the session opened on the
    #: store it was handed).
    ingested: int = field(default=0, init=False)
    tick: int = field(default=0, init=False)
    #: How many lines were submitted as events (the arrival ids are ``ext-NNNNN``).
    heard: int = field(default=0, init=False)
    closed: bool = field(default=False, init=False)
    #: The invariant the previous tick carried, so the stream can say whether this
    #: tick MOVED it (the delta is the interesting part; the value alone is a state).
    _last_invariant: str | None = field(default=None, init=False, repr=False)
    opened_s: float = field(default_factory=time.monotonic, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.world.day:
            # A chat session is the world's FIRST session: ``wake()`` is what clears
            # the day, the sent-goal set and the depth histogram, and a driver that
            # half-reimplemented that reset would measure a world whose per-session
            # state came from somewhere else.
            raise RuntimeError(
                "the chat session opens on a fresh World; this one already carries "
                f"{len(self.world.day)} day row(s) — build a new World per session")
        if self.world.thalamus is None:
            raise RuntimeError(
                "a chat session hears through the relay: construct the World with "
                "thalamus=Thalamus(...) — there is no other intake, by design")
        self.level = int(self.level)
        self.world.session += 1
        self.world.session_epoch = int(self.world.clock.epoch)
        if self.ingest:
            self.ingested = len(self.world.curriculum.ingest(
                self.world.store, level=self.level, epoch=0))

    # -- hearing ----------------------------------------------------------- #
    def hear(self, text: str) -> str:
        """Submit one line as an EXTERNAL event — the constructor's fields only.

        NO SENDER PRIVILEGE: the id, the class, the text and the arrival tick, and
        nothing else. The relay scores novelty and salience on the text like any
        other event, quarantines what its deny-bias classifier escalates, and
        queues it behind whatever else is pending.
        """

        self._open()
        body = text.strip()
        if not body:
            raise ValueError("an empty line is not an event: nothing was submitted")
        self.heard += 1
        event = Event(id=f"ext-{self.heard:05d}", cls=EventClass.EXTERNAL,
                      text=body, tick=self.tick)
        self.world.thalamus.submit(event)
        return event.id

    # -- one tick of the stream -------------------------------------------- #
    async def step(self, *, verbosity: str = "compact") -> list[str]:
        """One tick, printed as the loop's stream: crossings, speech, actions.

        Every tick returns at least one line — the loop's own life — whether or not
        anything was heard. Speech is not conditioned on input.
        """

        self._open()
        if verbosity not in VERBOSITIES:
            raise ValueError(f"verbosity is one of {', '.join(VERBOSITIES)}; "
                             f"got {verbosity!r}")
        world = self.world
        tick = self.tick
        relay = world.thalamus
        executor = world.executor
        before_admissions = len(relay.admissions)
        before_quarantine = len(relay.quarantine)
        before_refusals = int(getattr(executor, "refusals", 0)) if executor else 0

        record = await world.tick(tick)
        self.tick += 1
        row = world.day[-1]

        lines: list[str] = []
        # A CROSSING IS JUST ANOTHER LINE IN THE STREAM, and it comes FIRST: what
        # the relay drained, at what salience and with what arousal, so the human
        # sees their line was HEARD before the loop's own tick prints. Whether the
        # loop says anything about it is the loop's business.
        for admission in relay.admissions[before_admissions:]:
            lines.append(
                f"  heard  {admission.event_id} {admission.cls.value} "
                f"arrived t{admission.arrival} -> crossed t{admission.admitted_tick} "
                f"salience={admission.salience:.3f} "
                f"arousal={relay.arousal:.3f}"
            )
        for event, reason in relay.quarantine[before_quarantine:]:
            lines.append(f"  wait   {event.id} held by the guard: {reason}")

        status = "admitted" if record.admitted else "held"
        delta = "moved" if record.invariant != self._last_invariant else "same"
        self._last_invariant = record.invariant
        lines.append(
            f"t{tick:04d}  gate={status} "
            f"goal={record.goal or '-'} "
            f"{'ok' if record.ok else 'no-proof' if record.admitted else 'no-reduction'} "
            f"residue={record.residue} inv_delta={delta} "
            f"inv={record.invariant}"
        )

        # THE VOICE: the renderer's narration, whenever the loop's reduction
        # reached the render edge. It is one of the loop's emissions, not a reply.
        for text in world.renderer.drain():
            lines.append(f"         voice  {text}")

        # THE ACTING STREAM: the Cmd the loop attempted and the effector's
        # disposition of it (the whitelist refuses the loop's own shape by design).
        if executor is not None and int(executor.refusals) > before_refusals:
            newest = executor.journal[-1] if executor.journal else None
            if newest is not None:
                lines.append(f"         act    {newest.sexpr} -> refused: "
                             f"{newest.reason}")

        if verbosity == "full":
            lines.extend(self._telemetry(record, row))
        return lines

    def _telemetry(self, record: Any, row: dict[str, Any]) -> list[str]:
        """The internals, behind the marker: never part of what the loop SAYS."""

        load = ", ".join(f"{value:.3f}" for value in record.load)
        return [
            f"         {TELEMETRY} telemetry g={record.g:.4f} tau={record.tau_ms:.1f}ms "
            f"route={record.route} mask={record.mask} conf={record.conf:.3f} "
            f"novelty={record.novelty:.3f} relevance={record.relevance:.3f} "
            f"safety={record.safety:.3f}",
            f"         {TELEMETRY} state |h|={record.h_norm:.4f} depth={record.depth} "
            f"inferences={record.inferences} envelopes={record.envelopes} "
            f"load=[{load}]",
            f"         {TELEMETRY} feed retrieved={len(row['retrieved'])} "
            f"reconsolidated={len(row['reconsolidated'])} "
            f"rejected={len(row['blends_rejected'])} "
            f"diversity={row['diversity']:.3f} table_hit={record.table_hit} "
            f"stale={record.stale} emission_chars={record.emission_chars}",
        ]

    # -- the observer's commands ------------------------------------------- #
    def sleep(self) -> Any:
        """One maintenance cycle; the report is what the loop prints."""

        self._open()
        if self.dream is not None and self.swap is not None:
            # THE BRACKET: the waking DMN out, the twin in, the waking DMN back.
            with self.swap:
                return self.world.sleep(dream=self.dream, dreamer=self.dreamer)
        return self.world.sleep(dream=self.dream, dreamer=self.dreamer)

    def status(self) -> list[str]:
        """The session's own numbers — printed, never asserted."""

        world = self.world
        stats = world.feed.summary()
        relay = world.thalamus
        return [
            f"session: {self.label}, level {self.level}, {self.tick} tick(s), "
            f"{self.heard} line(s) heard, {len(world.day)} day row(s), "
            f"sleep cycle {world.cycle}",
            f"  store: {len(world.store)} slot(s) ({self.ingested} ingested at open)",
            f"  tables: {len(world.tables)} tabled goal(s), "
            f"{len(world.tables.promoted)} promoted by a sleep",
            f"  epoch: clock {int(world.clock.epoch)}, newest write "
            f"{int(world.book.write_epoch)}",
            f"  relay: {relay.crossed} crossing(s), {relay.pending()} queued, "
            f"{len(relay.quarantine)} quarantined, arousal {relay.arousal:.3f}",
            f"  invariant: {world.invariant}",
            f"  feed: {stats['retrievals']} retrieval(s), {stats['hits']} hit(s), "
            f"{stats['blends_accepted']} reconsolidation(s), "
            f"{stats['blends_snr_rejected']} SNR-rejected, "
            f"{stats['blends_rate_limited']} rate-limited",
            f"  effector: {getattr(world.executor, 'executed', 0)} executed, "
            f"{getattr(world.executor, 'refusals', 0)} refused (the journal is a "
            f"bounded ring)",
            f"  renderer: {world.renderer.summary()}",
            f"  wall: {time.monotonic() - self.opened_s:.1f}s since the session "
            f"opened (a clock reading, printed and never asserted)",
        ]

    # -- the boundary ------------------------------------------------------ #
    def residue_max(self) -> int:
        return max((int(row["residue"]) for row in self.world.day), default=0)

    def close(self) -> None:
        """Close the session, with the residue check the loop's contract demands."""

        if self.closed:
            return
        self.closed = True
        try:
            worst = self.residue_max()
            if worst != 0:
                tick = next(int(row["tick"]) for row in self.world.day
                            if int(row["residue"]) == worst)
                raise RuntimeError(
                    f"residue {worst} dynamic clause(s) left after the reduction at "
                    f"tick {tick}: the loop's contract is residue == 0 per "
                    f"reduction, and a chat session that broke it is not a session "
                    f"to report")
        finally:
            self.world.close()

    def _open(self) -> None:
        if self.closed:
            raise RuntimeError("this chat session is closed")


# --------------------------------------------------------------------------- #
# The loop
# --------------------------------------------------------------------------- #


def _drain(inbox: asyncio.Queue) -> list[str]:
    """Everything the inbox holds right now — the thread boundary, consumed here."""

    out: list[str] = []
    while True:
        try:
            out.append(inbox.get_nowait())
        except asyncio.QueueEmpty:
            return out


def _command(chat: Chat, word: str, out: TextIO) -> bool:
    """Run one observer command; True when the loop should end."""

    if word == ":quit":
        return True
    if word == ":status":
        for text in chat.status():
            print(text, file=out, flush=True)
        return False
    if word == ":sleep":
        print(":sleep — one maintenance cycle", file=out, flush=True)
        report = chat.sleep()
        for text in report.as_lines():
            print(f"  {text}", file=out, flush=True)
        dream = getattr(report, "dream", None)
        if dream is None:
            print("  dream: the arm is off for this session (no dreamer wired)",
                  file=out, flush=True)
        else:
            print(f"  dream: model {dream.model}, thinking {dream.thinking}, "
                  f"{dream.replayed} replayed, {dream.emitted} emitted, "
                  f"{dream.verified} verified, {len(dream.promoted)} promoted, "
                  f"{len(dream.refused)} refused", file=out, flush=True)
        return False
    print(f"the loop knows {', '.join(COMMANDS)}; {word!r} is not one of them "
          f"(a line is heard without a prefix)", file=out, flush=True)
    return False


async def run_loop(chat: Chat, inbox: asyncio.Queue, *, ticks: int | None = None,
                   tick_s: float = 0.0, verbosity: str = "compact",
                   out: TextIO = sys.stdout) -> int:
    """THE LOOP. One iteration = at most one tick, then pace; never waits on input.

    ``ticks`` caps the iteration count for a scripted or headless run (None = until
    ``:quit``); ``tick_s`` is the print cadence — ``0.0`` in the gate, so the loop's
    pacing is never a test's clock.
    """

    while ticks is None or chat.tick < ticks:
        quitting = False
        ending = False
        for item in _drain(inbox):
            text = item.strip()
            if not text:
                continue
            if text == _EOF:
                ending = True
                continue
            if text.startswith(":"):
                if _command(chat, text.split()[0], out):
                    quitting = True
                    break
            else:
                chat.hear(text)
        if quitting:
            break
        lines = await chat.step(verbosity=verbosity)
        print("\n".join(lines), file=out, flush=True)
        if ending:
            break
        await asyncio.sleep(tick_s if tick_s > 0 else 0)

    print(file=out)
    print(f"closing: {chat.tick} tick(s), {chat.heard} line(s) heard, "
          f"{len(chat.world.day)} day row(s), "
          f"{time.monotonic() - chat.opened_s:.1f}s "
          f"(a clock reading, printed only)", file=out)
    worst = chat.residue_max()
    print(f"  residue: {worst} dynamic clause(s) left after any reduction "
          f"({'clean' if worst == 0 else 'THE LOOP BROKE ITS CONTRACT'})", file=out)
    chat.close()
    return 0


# --------------------------------------------------------------------------- #
# The reader: a task, not the frame
# --------------------------------------------------------------------------- #


def _post(loop: asyncio.AbstractEventLoop, inbox: asyncio.Queue, line: str) -> None:
    try:
        loop.call_soon_threadsafe(inbox.put_nowait, line)
    except RuntimeError:
        pass       # the loop closed under us: the session is already over


def _reader(loop: asyncio.AbstractEventLoop, inbox: asyncio.Queue) -> None:
    """Block on stdin in a DAEMON thread; the loop never waits for a keystroke."""

    while True:
        try:
            line = input()
        except (EOFError, RuntimeError):
            # A closed stdin means nothing more is coming: the loop finishes the
            # tick it is on (so a line heard in the same batch still crosses) and
            # closes. A piped one-liner gets its crossing; a terminal gets the same
            # path out from Ctrl-D as from ``:quit``.
            _post(loop, inbox, _EOF)
            return
        _post(loop, inbox, line)


def repl(chat: Chat, inbox: asyncio.Queue, *, ticks: int | None = None,
         tick_s: float = 0.0, verbosity: str = "compact",
         out: TextIO = sys.stdout) -> int:
    """Run the loop over a live stdin, with the reader as its own task."""

    print(BANNER, file=out, flush=True)

    async def main() -> int:
        threading.Thread(target=_reader,
                         args=(asyncio.get_running_loop(), inbox),
                         name="aion-chat-reader", daemon=True).start()
        return await run_loop(chat, inbox, ticks=ticks, tick_s=tick_s,
                              verbosity=verbosity, out=out)

    try:
        return asyncio.run(main())
    finally:
        # A loop that died mid-tick still owns a world (its Prolog server is a
        # thread). The residue check belongs to the ordinary path; on a crash the
        # original error is the report and this only releases the process.
        if not chat.closed:
            try:
                chat.close()
            except RuntimeError:
                pass


# --------------------------------------------------------------------------- #
# The two tiers
# --------------------------------------------------------------------------- #


def open_cpu(*, level: int, state_dir: Path | None, ingest: bool = True) -> Chat:
    """The CPU tier: fixture seats, deterministic, no seat to bring up."""

    from aion.dmn.dream import DreamConfig, make_dreamer

    if state_dir is None:
        state_dir = Path(tempfile.mkdtemp(prefix="aion-chat-"))
    state_dir.mkdir(parents=True, exist_ok=True)
    # The fixture dreamer is the CPU tier's own dream (deterministic, no seat), so
    # ``:sleep`` has a sleeping half to print. ``--live`` never substitutes it for
    # a twin: a live session with no twin configured says so and dreams nothing.
    dream = DreamConfig(seed=0)
    world = World(SimConfig(level=int(level)), state_dir=state_dir,
                  curriculum=Curriculum(), thalamus=Thalamus(),
                  executor=Executor(ExecutorConfig(root=state_dir)),
                  dream=dream, dreamer=make_dreamer(dream))
    return Chat(world, level=level, ingest=ingest, dream=dream,
                dreamer=world.dreamer)


def open_live(*, level: int, state_dir: Path | None, work_dir: Path,
              dream_endpoint: str | None) -> tuple[Chat, list[Any], Any]:
    """The live tier: the four seats resident; the caller holds the GPU lock.

    Returns ``(chat, servers, swap)``. The caller stops ``servers`` (and the swap's
    twin) at the end; the placement is ``seats.DEVICES``' and every serve line names
    its device.
    """

    import seats  # real/metacircular/seats.py (stdlib only)

    from aion.cen.translate import DistillCen
    from aion.dmn.dream import DREAM_MODEL, DreamConfig, make_dreamer
    from aion.dmn.generator import DmnConfig, VllmDmn
    from aion.interface.renderer import LiveRenderer
    from aion.judge.embedder import LlamaEmbedder
    from aion.judge.head import Judge

    from live_dmn import LiveSeededDmn  # real/metacircular/live_dmn.py

    info = seats.describe_seats()
    for entry in info:
        print(f"  seat {entry['seat']}: {entry['model']} port {entry['port']} "
              f"weights={'present' if entry['present'] else 'ABSENT'} "
              f"answering={entry['answering']} "
              f"device={seats.DEVICES.get(entry['seat'], '?')}")
    if not all(entry["present"] for entry in info):
        raise seats.SeatError("a seat's weights are absent; the chat needs all three")

    servers: list[Any] = []
    try:
        # dmn+cen on Vulkan0, renderer+embedder on Vulkan1 (seats.DEVICES), all four
        # resident for the session: a seat loaded per crossing would pay a load per
        # crossing, and the loop does not wait for the human anyway.
        for seat in ("dmn", "cen", "renderer", "embedder"):
            server = seats.Server(seat, seats._PINS[seat]["port"],
                                  work_dir / f"serve-{seat}.log")
            server.start()
            servers.append(server)
            print(f"  served {seat} on :{server.port} "
                  f"({'reused an answering endpoint' if server.reused else 'spawned'}) "
                  f"VRAM {server.vram_loaded_mb} MiB")

        if state_dir is None:
            state_dir = Path(tempfile.mkdtemp(prefix="aion-chat-live-"))
        state_dir.mkdir(parents=True, exist_ok=True)

        curriculum = Curriculum()
        # The Judge over the embedder seat's OWN features: its dim IS the Judge's
        # feature_dim (4096, MEASURED), and the head is the CPU tier's seeded head —
        # the calibration (``build_real_judge``, harness.py) is a measurement of the
        # feature function, and a chat surface does not get to claim one. So the
        # gating here is the same unfitted head the CPU tier rides, over real
        # features.
        embedder = LlamaEmbedder(seats.endpoint_of("embedder"))
        judge = Judge(embedder.dim, seed=20_261_117, embedder=embedder)
        generator = LiveSeededDmn(
            dmn=VllmDmn(DmnConfig(seed=0, use_vllm=True,
                                  endpoint=seats.endpoint_of("dmn"),
                                  model=seats.PINS["dmn"]["model"],
                                  temperature=1.0, timeout=180.0)),
            curriculum=curriculum, level=int(level))
        backend = DistillCen(endpoint=seats.endpoint_of("cen"),
                             model=seats.PINS["cen"]["model"],
                             temperature=seats.PINS["cen"]["temp"], max_tokens=2048,
                             prompt_style="goal", timeout=300.0)
        renderer = LiveRenderer(endpoint=seats.endpoint_of("renderer"),
                                model=seats.PINS["renderer"]["model"])

        # THE TWIN IS ARMED ONLY BY A NAMED ENDPOINT. A live session with none runs
        # its sleep as consolidation + decay and PRINTS that the arm is off; it never
        # dresses the fixture dreamer up as the seat (live_dmn.py's rule, one arm on).
        dream = None
        dreamer = None
        swap = None
        if dream_endpoint:
            seats.dream_port(dream_endpoint)          # fail closed before the sleep
            dream = DreamConfig(model=DREAM_MODEL, enable_thinking=True, use_live=True,
                                endpoint=dream_endpoint, seed=0)
            dreamer = make_dreamer(dream)
            waking = next((server for server in servers if server.seat == "dmn"), None)
            swap = seats.SeatSwap(waking, endpoint=dream_endpoint,
                                  log_path=work_dir / "serve-dream.log")

        world = World(SimConfig(level=int(level)), state_dir=state_dir,
                      curriculum=curriculum, judge=judge, backend=backend,
                      seeded_dmn=generator, renderer=renderer,
                      thalamus=Thalamus(),
                      executor=Executor(ExecutorConfig(root=state_dir)))
        seat_label = ", ".join(f"{server.seat}@{seats.DEVICES.get(server.seat, '?')}"
                               for server in servers)
        chat = Chat(world, level=level, label=f"live ({seat_label})",
                    dream=dream, dreamer=dreamer, swap=swap)
        return chat, servers, swap
    except BaseException:
        for server in servers:
            server.stop()
        raise


# --------------------------------------------------------------------------- #
# argparse
# --------------------------------------------------------------------------- #


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="a free-running chat over the whole Aion loop: the loop ticks "
                    "on its own, a line is heard as an event, speech is not a reply")
    ap.add_argument("--live", action="store_true",
                    help="bring the four seats up (dmn+cen on Vulkan0, "
                         "renderer+embedder on Vulkan1) under the GPU lock for the "
                         "session, instead of the deterministic CPU tier")
    ap.add_argument("--level", type=int, default=LEVEL,
                    help=f"the curriculum level a session ingests (default {LEVEL})")
    ap.add_argument("--tick-s", type=float, default=None,
                    help="the loop's own pacing between ticks (default 1.0 on the CPU "
                         "tier, 0.0 live — a live tick is its own pace). A print "
                         "cadence, never a law: no asserted number reads it")
    ap.add_argument("--ticks", type=int, default=None,
                    help="stop after this many ticks (default: run until :quit)")
    ap.add_argument("--verbosity", choices=VERBOSITIES, default="compact",
                    help="compact (default): the loop's OUTPUTS only — gate line, "
                         "voice, action. full: adds the internals behind a '#' "
                         "marker. A view, not a shape")
    ap.add_argument("--state-dir", default=None,
                    help="where the epoch book is persisted (default: a temp dir)")
    ap.add_argument("--work", default=None,
                    help="scratch dir for the live tier's serve logs (default: a temp dir)")
    ap.add_argument("--no-ingest", action="store_true",
                    help="open on an empty store (nothing to retrieve — the feed's "
                         "prints then say so)")
    ap.add_argument("--dream-endpoint", default=None,
                    help="the live twin's endpoint (--live only; default "
                         "AION_MC_DREAM). Unset means the dream arm is OFF")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    import os

    args = parse_args(argv)
    state_dir = Path(args.state_dir).resolve() if args.state_dir else None
    tick_s = args.tick_s if args.tick_s is not None else (0.0 if args.live else 1.0)
    inbox: asyncio.Queue = asyncio.Queue()
    if args.live:
        import seats

        print(f"aion chat: LIVE tier, curriculum level {args.level}")
        print(f"  GPU lock: {seats.GPU_LOCK}")
        work_dir = Path(args.work).resolve() if args.work else Path(
            tempfile.mkdtemp(prefix="aion-chat-work-"))
        work_dir.mkdir(parents=True, exist_ok=True)
        try:
            with seats.GpuLock() as lock:
                print(f"  GPU lock held (waited {lock.waited_s:.1f}s)")
                chat, servers, swap = open_live(
                    level=args.level, state_dir=state_dir, work_dir=work_dir,
                    dream_endpoint=args.dream_endpoint
                    or os.environ.get("AION_MC_DREAM"))
                try:
                    return repl(chat, inbox, ticks=args.ticks, tick_s=tick_s,
                                verbosity=args.verbosity)
                finally:
                    if not chat.closed:
                        chat.world.close()
                    for server in servers:
                        server.stop()
                    if swap is not None and swap.twin is not None:
                        swap.twin.stop()
        except seats.SeatError as exc:
            print(f"  BLOCKED seat: {exc}", file=sys.stderr)
            return 2
    print(f"aion chat: CPU tier (fixture seats), curriculum level {args.level}")
    chat = open_cpu(level=args.level, state_dir=state_dir,
                    ingest=not args.no_ingest)
    return repl(chat, inbox, ticks=args.ticks, tick_s=tick_s,
                verbosity=args.verbosity)


if __name__ == "__main__":
    raise SystemExit(main())
