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
on its own schedule: the REPLY (the addressed composition, rendered aloud when the
addressedness belief and the external mode gate it open — the SN switch's routing),
the renderer's narration of the loop's own settled truth (INNER SPEECH, printed
only at --verbosity full behind the marker — reception without an addressee is
not speech), and the effector's disposition of the loop's own Cmd. There is no
addressee and no reply framing on the narration; the reply IS addressed, and its
addressee is the speaker the judgment found. THE INTERNALS ARE NOT SPEECH:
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

THE SCREEN (``--tui``, or auto on a tty whose ``$TERM`` is not ``dumb``). ONE
process, ONE screen, TWO DRAWN WINDOWS. The OUTPUT window is a scrollable view over
a bounded ring of exactly the lines this loop prints — the same lines, in the same
order, at the same cadence, because the loop is not re-implemented for the screen:
``run_loop``'s ``out`` is a ``RingIO`` (a ``TextIO`` over the ring) whose write
ends in one repaint request, and the headless path passes ``sys.stdout`` or a
``StringIO`` and never constructs it. The INPUT window is a ``TextBox`` — a
hand-rolled editor over ``getch`` codes, not ``curses.textpad``, because the box is
where a keystroke becomes a LINE FOR THE SAME INBOX the daemon reader posts to, and
that mapping has to be testable without a terminal. Ctrl-C is the BOX's key —
``raw`` mode means it is never a signal, so no keystroke can interrupt the loop:
over TEXT it clears the line, over an EMPTY line it returns ``:quit`` through the
inbox. Ctrl-D is ``_EOF``, the reader's own end-of-input. ``endwin`` runs on every
exit path, and a dumb terminal never engages curses at all.

THE THREAD BOUNDARY (why the screen has a worker at all). A live tick is not a
tick of this process's own time: the seats are called SYNCHRONOUSLY inside it
(``dmn/generator.py``'s ``urllib.request.urlopen``, ``cen/translate.py``'s the
same), so one tick holds its thread for the whole seat round-trip — tens of
seconds by MEASUREMENT on the live tier. A key poll on that same thread starves:
the screen freezes, the terminal buffers the keys, and they arrive in one flush
when the tick returns. So the WORLD moves to a worker thread with its own event
loop, and curses stays where curses must be: the main thread.

  * THE WORKER THREAD (``_world_worker``) runs the WHOLE drive on one loop —
    drain the inbox (a plain ``queue.Queue``: the thread boundary), handle
    commands and ``Chat.hear`` (the submit), then ONE ``await world.tick(n)``,
    then print. EVERY thalamus/relay mutation happens here, submit AND pump
    alike: ``hear`` and ``tick`` are serial on one loop, exactly as they are
    headless. A ``to_thread(just-the-tick)`` would run the pump on a second
    thread beside a submit on the first and race the relay's heap, so the
    boundary is drawn around the entire drive, not around the tick.
  * CURSES IS MAIN-ONLY: the key poll and every draw. ``Tui.draw`` asserts it
    (``threading.get_ident`` against the thread that built the object), so a
    draw from the worker is a loud error rather than a corrupted terminal.
  * THE RING IS MARSHALLED. ``RingIO.write`` is called from the WORKER: it
    appends under the ring's own lock and asks the main loop to repaint
    (``call_soon_threadsafe``). The main thread's screen task performs the draw.
  * THE EXIT HANDSHAKE. ``:quit`` posts to the inbox; the worker finishes its
    CURRENT tick (state is never interrupted mid-tick), closes the world with the
    residue check, prints the closing block, and sets a done event on the main
    loop; the main thread draws the last frame, ``endwin``s and returns. A
    SIGINT/SIGTERM handler is the same path — it posts ``:quit`` and nothing
    else, so the in-flight tick still completes (rc 130 says a signal asked).
    A worker exception is carried to the main thread and re-raised there, after
    ``endwin``.

THE HEADLESS PATH DOES NOT MOVE. ``repl`` keeps today's shape — one loop on the
main thread, the reader as a daemon thread posting into an ``asyncio.Queue`` —
because a pipe has no screen to keep responsive and its bytes are what the gates
and the tests read. The loop itself is the same ``run_loop`` in both drivers;
only the queue and the thread it runs on differ. (``--live`` HEADLESS is the one
place the old blocking shape still bites, honestly: between prints the process is
inside a seat call and cannot be typed into. Nobody types into a pipe, and it is
not a gate case.)

WHAT IS NOT MEASURED HERE. The drawn frame is not: ``pytest tests/world/test_chat.py``
drives the ring, the box, the ring-fills-exactly-the-stream claim, the marshalling,
the thread ownership and the dumb-terminal refusal headlessly, plus TWO pty tests
(stdlib ``pty``) against a real terminal: one claims the draw path ran and the
terminal was handed back, the other claims — against a SLOW FAKE SEAT, an HTTP
server that sleeps seconds per request — that a key echoes within ~2*KEY_POLL_S
while a tick is in flight and that ``:quit`` during such a tick lands after it and
exits 0. What the eyes see between those claims — colours, flicker, a resize
mid-burst — is the human's to judge.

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
import io
import os
import queue
import signal
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence, TextIO

try:                                  # the TUI's one dependency; the headless path
    import curses                     # never touches it
except ImportError:                   # pragma: no cover - a python built without ncurses
    curses = None                     # type: ignore[assignment]

#: What curses raises for a terminal that answered badly — and, on a python with no
#: curses at all, a type the TUI's guards can still name without blowing up.
CURSES_ERROR = curses.error if curses is not None else RuntimeError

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
        # FLUSH FIRST, ONCE PER TICK: ``present()`` buffered this tick's formal
        # bodies (max_items=8) and this call is the ONLY thing that asks the
        # renderer seat for prose. MEASURED before this unit: nothing in the live
        # path called ``flush()`` at all, so the seat sat loaded (13101 MiB of
        # Ministral on :8081) while the narration pipeline was dead and the voice
        # lines carried the raw s-expr -- the human's "it never speaks". A tick's
        # batch gets ONE flush; a dead seat counts its failure and hands back
        # nothing, so the loop ticks on. The CPU tier's ``flush`` returns nothing
        # and its formal line prints byte for byte, exactly as before.
        prose = world.renderer.flush()
        formal = world.renderer.drain()
        for text in (prose or formal):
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
            f"  subjects: {_dmn_subjects(world)}",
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


def _dmn_subjects(world: Any) -> str:
    """The working-set summary for ``:status`` — one line, both tiers.

    A driven seam (CPU or live) reports its working set; a fixture workload has
    no seam summary and is named as such (it is measurement infrastructure, not
    the agent's diet).
    """

    summary = getattr(world.seeded_dmn, "summary", None)
    if summary is None:
        return "fixture workload (no working set)"
    try:
        ws = summary().get("working_set", {})
    except Exception:  # noqa: BLE001 - a bad summary must not break :status
        return "unreadable"
    if not ws:
        return "no working-set summary"
    return f"{ws.get('held', 0)} held, {ws.get('admitted', 0)} admitted, " \
           f"{ws.get('emitted', 0)} emitted, own-tail {ws.get('own_tail', 0.0):.3f}"


def _drain(inbox: Any) -> list[str]:
    """Everything the inbox holds right now — the thread boundary, consumed here.

    ONE drain for both drivers: the headless surface's ``asyncio.Queue`` and the
    TUI's plain ``queue.Queue`` (the worker thread's intake) answer the same
    ``get_nowait`` and differ only in which exception says "empty now".
    """

    out: list[str] = []
    while True:
        try:
            out.append(inbox.get_nowait())
        except (asyncio.QueueEmpty, queue.Empty):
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


async def run_loop(chat: Chat, inbox: Any, *, ticks: int | None = None,
                   tick_s: float = 0.0, verbosity: str = "compact",
                   out: TextIO = sys.stdout) -> int:
    """THE LOOP. One iteration = at most one tick, then pace; never waits on input.

    ``ticks`` caps the iteration count for a scripted or headless run (None = until
    ``:quit``); ``tick_s`` is the print cadence — ``0.0`` in the gate, so the loop's
    pacing is never a test's clock.

    ``inbox`` is an ``asyncio.Queue`` on the headless surface (the daemon reader
    posts into it from outside) or a plain ``queue.Queue`` on the TUI's worker
    thread. It is the same loop either way; ``_drain`` is the one place that knows
    the difference, and the loop never awaits the inbox.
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


def repl(chat: Chat, inbox: asyncio.Queue | None = None, *, ticks: int | None = None,
         tick_s: float = 0.0, verbosity: str = "compact",
         out: TextIO = sys.stdout) -> int:
    """Run the loop over a live stdin, with the reader as its own task."""

    if inbox is None:
        inbox = asyncio.Queue()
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
# The TUI: one process, one screen, two drawn windows
# --------------------------------------------------------------------------- #

#: The output window's backlog. Bounded on purpose: the screen is a VIEW of the
#: stream, not a transcript — nothing here is written to memory (the world's day
#: log is the run's record), so a long session costs screen space and nothing else.
RING_LINES = 5000

#: The input window's height: the rule, the line being typed, the key hint.
INPUT_ROWS = 3

#: How often the key poll looks. ``getch`` is put in ``nodelay`` mode, so this is
#: the loop's worst-case key latency and never a wait INSIDE the loop.
KEY_POLL_S = 0.03

PROMPT = "> "

#: The keys, at the codes a keyboard sends. The first values are the bytes a
#: terminal delivers; the bracketed ones are what curses reports on this box
#: (MEASURED: KEY_ENTER 343, KEY_BACKSPACE 263, KEY_LEFT 260, KEY_RIGHT 261,
#: KEY_DC 330, KEY_HOME 262, KEY_END 360, KEY_UP 259, KEY_DOWN 258,
#: KEY_PPAGE 339, KEY_NPAGE 338, KEY_RESIZE 410). Pinned here so the box is a pure
#: object: the tests feed it the same stream a terminal does, with no screen.
KEY_ENTER = (10, 13, 343)
KEY_BACKSPACE = (8, 127, 263)
KEY_CTRL_A, KEY_CTRL_C, KEY_CTRL_D, KEY_CTRL_U = 1, 3, 4, 21
KEY_UP, KEY_DOWN, KEY_LEFT, KEY_RIGHT = 259, 258, 260, 261
KEY_DC, KEY_HOME, KEY_END = 330, 262, 360
KEY_PPAGE, KEY_NPAGE, KEY_RESIZE = 339, 338, 410

#: The hint on the input window's third row. ASCII only: a terminal that cannot
#: draw a fancy glyph must never be the reason the surface dies.
HINT = " | ".join(COMMANDS) + " | up/down scroll, End follows, ^C clears a line or quits"


def _wrap(line: str, width: int) -> list[str]:
    """One stream line as the rows the window draws it on."""

    if width < 1 or len(line) <= width:
        return [line]
    return [line[start:start + width] for start in range(0, len(line), width)]


class LineRing:
    """The output window's content: the loop's lines, bounded, with a view cursor.

    Pure — no screen, no terminal, no clock — which is why the scroll and trim
    claims are testable headlessly while the drawn window is the one thing a test
    on this box cannot see.

    The cursor is an ABSOLUTE line index (``top``) or ``None`` for FOLLOWING. An
    absolute index is what makes a scrolled-back view stay put while the loop keeps
    printing: new lines append past the window, they do not push the text under the
    human's eyes. Trimming from the front moves ``base``, and a ``top`` that fell
    off the front is pinned to ``base``.

    THREAD-SAFE BY ONE LOCK, because the ring IS the thread boundary: the world's
    worker appends (``RingIO.write`` runs there) while the main thread draws and
    scrolls. The lock covers the buffer and the two cursors together — the trim
    that drops a line and moves ``base`` is one step, so a reader can never see the
    buffer trimmed and the cursor not yet moved.
    """

    def __init__(self, capacity: int = RING_LINES) -> None:
        if int(capacity) < 1:
            raise ValueError("a ring needs room for at least one line")
        self.capacity = int(capacity)
        self._lines: list[str] = []
        self._lock = threading.Lock()
        self.base = 0                  # absolute index of _lines[0]
        self.top: int | None = None    # absolute index of the first line on screen

    # -- the buffer -------------------------------------------------------- #
    def __len__(self) -> int:
        with self._lock:
            return len(self._lines)

    @property
    def total(self) -> int:
        """How many lines this ring has ever held — the index one past the last."""

        with self._lock:
            return self.base + len(self._lines)

    def add(self, line: str) -> None:
        with self._lock:
            self._lines.append(line)
            dropped = len(self._lines) - self.capacity
            if dropped > 0:
                del self._lines[:dropped]
                self.base += dropped
                if self.top is not None and self.top < self.base:
                    self.top = self.base

    def add_lines(self, lines: Iterable[str]) -> None:
        # One lock per line, not one around the loop: ``add`` takes it itself.
        for line in lines:
            self.add(line)

    def as_list(self) -> list[str]:
        """The lines still held, oldest first — the window's whole world."""

        with self._lock:
            return list(self._lines)

    # -- the view cursor --------------------------------------------------- #
    def following(self) -> bool:
        with self._lock:
            return self.top is None

    def to_tail(self) -> None:
        with self._lock:
            self.top = None

    def to_top(self) -> None:
        with self._lock:
            if self._lines:
                self.top = self.base

    def back(self) -> int:
        """How many lines the view sits behind the tail."""

        with self._lock:
            if self.top is None:
                return 0
            return max(0, self.base + len(self._lines) - int(self.top))

    def scroll(self, lines: int, *, height: int = 1) -> None:
        """Move the view by ``lines`` LOGICAL lines (negative = into the backlog).

        A following view moves from a screenful above the tail, so the first
        scroll-up can overlap what is already on screen; the backlog is not lost,
        it is one line further up. Reaching the tail resumes the follow, so the
        window never sits in a stale place while the loop runs.
        """

        with self._lock:
            if not self._lines:
                return
            total = self.base + len(self._lines)
            floor = max(self.base, total - max(1, int(height)))
            here = self.top if self.top is not None else floor
            top = max(self.base, min(total - 1, here + int(lines)))
            self.top = None if top >= floor else top

    # -- the window's rows ------------------------------------------------- #
    def rows(self, height: int, width: int) -> list[str]:
        """``height`` rows of ``width`` columns, wrapped, newest at the bottom."""

        with self._lock:
            lines = list(self._lines)
            base, top = self.base, self.top
        if height <= 0 or width <= 0 or not lines:
            return []
        if top is None:
            out: list[str] = []
            for line in reversed(lines):
                wrapped = _wrap(line, width)
                room = height - len(out)
                if len(wrapped) >= room:
                    return wrapped[len(wrapped) - room:] + out
                out = wrapped + out
            return out
        start = max(0, min(int(top) - base, len(lines)))
        out = []
        for line in lines[start:]:
            out.extend(_wrap(line, width))
            if len(out) >= height:
                break
        return out[:height]


class TextBox:
    """The input window's line editor — a pure object over key codes.

    NOT ``curses.textpad.TextBuffer``: the box is where a keystroke becomes a LINE
    FOR THE INBOX, and that mapping has to be driveable without a terminal. It is
    forty lines, it owns its own cursor, and it takes exactly what a keyboard sends.
    It sets NO terminal state of its own: curses already put the terminal in its
    mode, and the box is UI, not terminal discipline.
    """

    def __init__(self) -> None:
        self.text = ""
        self.cursor = 0

    # -- the editor -------------------------------------------------------- #
    def clear(self) -> None:
        self.text = ""
        self.cursor = 0

    def insert(self, char: str) -> None:
        self.text = self.text[:self.cursor] + char + self.text[self.cursor:]
        self.cursor += len(char)

    def _backspace(self) -> None:
        if self.cursor > 0:
            self.text = self.text[:self.cursor - 1] + self.text[self.cursor:]
            self.cursor -= 1

    def _delete(self) -> None:
        if self.cursor < len(self.text):
            self.text = self.text[:self.cursor] + self.text[self.cursor + 1:]

    def render(self, width: int) -> tuple[str, int]:
        """The text to draw and the cursor's column, for a window ``width`` wide.

        A line longer than the window scrolls horizontally instead of being cut, so
        the cursor is always where the typist put it.
        """

        if width <= 0:
            return "", 0
        start = max(0, self.cursor - width + 1)
        return self.text[start:start + width], self.cursor - start

    def handle(self, key: int) -> str | None:
        """One ``getch`` code in; the line to submit out, or ``None``.

        ``None`` means "nothing to submit": an ordinary editing key, or an Enter on
        an empty line (an empty line is not an event — ``Chat.hear`` refuses it, and
        the headless reader's empty lines are skipped by the same loop).

        THE FOUR ENDINGS, all of them the loop's own:

        * Enter returns the typed line, which the caller posts to the same INBOX
          the headless daemon posts to — one inbox, one drain.
        * Ctrl-C over TEXT clears the line (an editor key while you are typing);
          Ctrl-C over an EMPTY line returns ``:quit``, the loop's own command,
          through that same inbox. Chosen because the alternative — a bare quit —
          throws away a half-typed line a person cannot get back, and because
          ``raw`` mode means this key is never a signal: no keystroke can interrupt
          the loop.
        * Ctrl-D returns ``_EOF``, the reader's own end-of-input sentinel, so a
          terminal leaves exactly the way a piped EOF does.
        """

        if key in KEY_ENTER:
            line = self.text.strip()
            self.clear()
            return line or None
        if key in KEY_BACKSPACE:
            self._backspace()
            return None
        if key == KEY_DC:
            self._delete()
            return None
        if key == KEY_LEFT:
            self.cursor = max(0, self.cursor - 1)
            return None
        if key == KEY_RIGHT:
            self.cursor = min(len(self.text), self.cursor + 1)
            return None
        if key in (KEY_HOME, KEY_CTRL_A):
            self.cursor = 0
            return None
        if key == KEY_END:
            self.cursor = len(self.text)
            return None
        if key in (KEY_CTRL_U,):
            self.clear()
            return None
        if key == KEY_CTRL_C:
            if self.text:
                self.clear()
                return None
            return ":quit"
        if key == KEY_CTRL_D:
            return _EOF
        if key >= 32:
            char = chr(key)
            if char.isprintable():
                self.insert(char)
        return None


class RingIO(io.TextIOBase):
    """``run_loop``'s ``out`` for the TUI: the loop's print path, wired to the ring.

    THE LOOP DOES NOT MOVE. It still prints the same lines, in the same order, at
    the same cadence; the only differences are where the bytes land and that each
    burst ends in a repaint REQUEST. The headless surface passes ``sys.stdout`` or
    a ``StringIO`` and this class is never constructed, so the two cannot drift —
    and ``test_the_output_window_is_the_headless_stream`` measures that they do not.

    WRITTEN FROM THE WORLD'S THREAD. On the TUI path this object's ``write`` runs on
    the worker (the tick prints inside itself), so it appends under the ring's lock
    and then calls ``on_write``, which on that path only SCHEDULES a repaint on the
    main loop (``_repainter``). No curses call happens here, ever.
    """

    def __init__(self, ring: LineRing, on_write: Any = None) -> None:
        super().__init__()
        self.ring = ring
        self.on_write = on_write
        self._partial = ""

    def writable(self) -> bool:
        return True

    def write(self, text: str) -> int:
        self._partial += text
        while True:
            head, newline, rest = self._partial.partition("\n")
            if not newline:
                break
            self.ring.add(head)
            self._partial = rest
        if self.on_write is not None:
            self.on_write()
        return len(text)

    def flush(self) -> None:
        # Nothing is buffered but a partial line (a print always ends in "\n"), so
        # there is nothing to push; the redraw already happened in write().
        return None


class Tui:
    """ONE screen: the output window over the ring, the input window over the box.

    Every draw rebuilds both windows and hands them to curses with ONE
    ``doupdate`` — the library's own update discipline, so a burst of lines is a
    single repaint and the screen does not flicker. The geometry is re-read on every
    draw, so KEY_RESIZE needs no handler: the next draw IS the new shape.

    MAIN THREAD ONLY, and it is checked rather than promised: the object records the
    thread that built it and ``draw`` refuses to run on any other (the world's drive
    is on a worker thread, so a draw from there would be a bug with a corrupted
    terminal as its symptom). ``keys`` is the same thread's, by construction: the
    screen task is the only caller of either.
    """

    def __init__(self, ring: LineRing, box: TextBox, *,
                 input_rows: int = INPUT_ROWS) -> None:
        self.ring = ring
        self.box = box
        self.input_rows = max(1, int(input_rows))
        self._owner = threading.get_ident()
        self.screen: Any = None
        self._out: Any = None
        self._in: Any = None
        self._geom: tuple[int, int] | None = None
        self._out_h = 1

    # -- the terminal ------------------------------------------------------ #
    def start(self) -> None:
        """Take the terminal.

        ``raw`` on purpose: with ``raw`` a Ctrl-C arrives as a KEY the box handles
        instead of a SIGINT, so a keystroke can never interrupt the loop — and the
        loop is in this same process.
        """

        if curses is None:
            raise RuntimeError("this python has no curses: the TUI is unavailable")
        self.screen = curses.initscr()
        curses.noecho()
        curses.raw()
        self.screen.keypad(True)
        self.screen.nodelay(True)
        try:
            curses.curs_set(1)
        except CURSES_ERROR:          # a terminal that cannot place a cursor
            pass
        self.draw()

    def stop(self) -> None:
        """Hand the terminal back. Called on EVERY exit path, and only once."""

        screen, self.screen = self.screen, None
        self._out = self._in = None
        self._geom = None
        if screen is None or curses is None:
            return
        for undo in (curses.noraw, curses.echo):
            try:
                undo()
            except CURSES_ERROR:
                pass
        try:
            curses.endwin()
        except CURSES_ERROR:
            pass

    def keys(self) -> list[int]:
        """Every code the keyboard has right now — bounded, so a paste cannot starve
        the loop's next tick."""

        if self.screen is None:
            return []
        out: list[int] = []
        while len(out) < 256:
            try:
                key = self.screen.getch()
            except CURSES_ERROR:
                return out
            if key == -1:
                return out
            out.append(key)
        return out

    # -- the frame --------------------------------------------------------- #
    def draw(self) -> None:
        if threading.get_ident() != self._owner:
            raise RuntimeError(
                "curses is main-thread only: draw() was called from "
                f"{threading.current_thread().name!r}, not the thread that owns the "
                "screen (the world's worker prints into the ring and never draws)")
        if self.screen is None or curses is None:
            return
        try:
            rows, cols = self.screen.getmaxyx()
        except CURSES_ERROR:
            return
        if rows < 2 or cols < 2:
            return
        if (rows, cols) != self._geom:
            self._geom = (rows, cols)
            try:
                self.screen.clear()   # a resize leaves the old frame's debris
            except CURSES_ERROR:
                pass
            self._out_h = max(1, rows - self.input_rows)
            self._out = curses.newwin(self._out_h, cols, 0, 0)
            self._in = curses.newwin(rows - self._out_h, cols, self._out_h, 0)
        width = cols - 1              # the last cell of a row is the wrap trap
        out_h = self._out_h
        in_h = rows - out_h

        self._out.erase()
        for index, text in enumerate(self.ring.rows(out_h, width)):
            self._put(self._out, index, text[:width])
        self._out.noutrefresh()

        self._in.erase()
        self._put(self._in, 0, self._note(width))
        text, column = self.box.render(max(1, width - len(PROMPT)))
        self._put(self._in, 1, (PROMPT + text)[:width])
        if in_h > 2:
            self._put(self._in, 2, HINT[:width])
        try:
            self._in.move(1, min(width - 1, max(0, len(PROMPT) + column)))
        except CURSES_ERROR:
            pass
        self._in.noutrefresh()
        try:
            curses.doupdate()
        except CURSES_ERROR:
            pass

    def _note(self, width: int) -> str:
        """The rule above the box: whether the window is following the loop."""

        where = ("following the loop" if self.ring.following()
                 else f"{self.ring.back()} line(s) back")
        return f"-- {where} --".ljust(width)[:width]

    @staticmethod
    def _put(window: Any, row: int, text: str) -> None:
        try:
            window.addstr(row, 0, text)
        except CURSES_ERROR:
            pass                      # the bottom-right cell: nothing to say


def _repainter(loop: asyncio.AbstractEventLoop, wanted: asyncio.Event) -> Callable[[], None]:
    """The worker's ONLY way to reach the screen: ask, never draw.

    Handed to ``RingIO`` as ``on_write``, so a world thread's ``print`` ends here:
    set a flag ON THE MAIN LOOP. The screen task reads the flag on its next turn
    and performs the draw there. There is no other channel from the world to the
    screen, which is what makes "no curses call off main" checkable rather than
    hopeful.
    """

    def request() -> None:
        try:
            loop.call_soon_threadsafe(wanted.set)
        except RuntimeError:
            pass          # the loop closed under us: the screen is already gone

    return request


@dataclass
class _Handshake:
    """The world thread's word to the screen: how the drive ended, and why.

    ``ended`` is an ``asyncio.Event`` of the MAIN loop, set from the worker through
    ``call_soon_threadsafe``; ``rc``/``error`` are written by the worker before the
    set, so a main thread that has seen ``ended`` reads a decided handshake.
    """

    ended: asyncio.Event
    rc: int | None = None
    error: BaseException | None = None


def _world_worker(chat: Chat, inbox: queue.Queue, out: TextIO, handshake: _Handshake,
                  loop: asyncio.AbstractEventLoop, *, ticks: int | None,
                  tick_s: float, verbosity: str) -> None:
    """THE WORLD'S THREAD: its own event loop runs the whole drive.

    THE DESIGN CONSTRAINT, stated where it bites: every thalamus/relay mutation —
    ``Chat.hear``'s submit AND ``World.tick``'s pump — happens on THIS one thread,
    serial on one loop, exactly as it does headless. That is why the boundary is
    drawn around the entire drive rather than around the tick: ``to_thread`` on
    ``tick`` alone would run the pump on this thread beside a submit on the main
    one and race the relay's heap, which the relay does not guard.

    It prints through ``out`` (a ``RingIO``), which appends to the ring under the
    ring's lock and schedules a repaint. It never touches curses.

    The exit is the loop's own: ``:quit`` (or ``_EOF``) in the inbox ends
    ``run_loop`` between ticks — never inside one — so the world closes with the
    residue check and prints the closing block before this thread says it is done.
    """

    try:
        handshake.rc = asyncio.run(run_loop(chat, inbox, ticks=ticks, tick_s=tick_s,
                                            verbosity=verbosity, out=out))
    except BaseException as exc:      # noqa: BLE001 — the surface re-raises on main
        handshake.error = exc
    finally:
        try:
            loop.call_soon_threadsafe(handshake.ended.set)
        except RuntimeError:
            pass


async def _screen(chat: Chat, inbox: queue.Queue, ring: LineRing, box: TextBox,
                  tui: Tui, *, ticks: int | None, tick_s: float,
                  verbosity: str) -> int:
    """THE MAIN THREAD'S HALF: the keyboard, the draws, and the handshake's wait.

    Curses lives here and nowhere else. The world is on ``_world_worker``'s thread,
    because a live tick blocks its thread for the whole seat round-trip and a key
    poll beside it on the same thread starves — keys then arrive in one flush when
    the tick returns. The ring is the only thing the two halves share.

    One poll loop: read the keys, hand them to the box (which posts to the inbox),
    draw if there is anything to draw, yield for ``KEY_POLL_S``. That interval is
    the worst-case key latency AND the worst-case repaint latency, and it is never a
    wait inside the loop.
    """

    loop = asyncio.get_running_loop()
    repaints = asyncio.Event()
    handshake = _Handshake(ended=asyncio.Event())
    worker = threading.Thread(
        target=_world_worker, name="aion-chat-world", daemon=True,
        args=(chat, inbox, RingIO(ring, _repainter(loop, repaints)), handshake, loop),
        kwargs={"ticks": ticks, "tick_s": tick_s, "verbosity": verbosity})
    worker.start()
    while not handshake.ended.is_set():
        keys = tui.keys()
        if keys:
            for key in keys:
                if key in (KEY_UP, KEY_DOWN, KEY_PPAGE, KEY_NPAGE, KEY_HOME, KEY_END):
                    _scroll(ring, tui, key)
                    continue
                line = box.handle(key)      # the box's line goes to THE inbox
                if line is not None:
                    inbox.put_nowait(line)
        if keys or repaints.is_set():
            repaints.clear()
            tui.draw()
        await asyncio.sleep(KEY_POLL_S)
    tui.draw()          # the last lines the world wrote, before the screen goes
    if handshake.error is not None:
        # A worker that died must surface on the main thread — after this point
        # ``tui()``'s ``finally`` still endwins, so the terminal is never left in
        # curses mode because of it.
        raise handshake.error
    return int(handshake.rc or 0)


def _scroll(ring: LineRing, tui: Tui, key: int) -> None:
    """The backlog's keys. They never reach the box, so a line being typed survives
    a look back at what the loop said."""

    page = max(1, tui._out_h - 2)
    if key == KEY_UP:
        ring.scroll(-1, height=tui._out_h)
    elif key == KEY_DOWN:
        ring.scroll(+1, height=tui._out_h)
    elif key == KEY_PPAGE:
        ring.scroll(-page, height=tui._out_h)
    elif key == KEY_NPAGE:
        ring.scroll(+page, height=tui._out_h)
    elif key == KEY_HOME:
        ring.to_top()
    else:
        ring.to_tail()


def _can_curses() -> bool:
    """A tty on both ends and a terminal curses can actually drive.

    MEASURED: ``$TERM`` is ``dumb`` on this box's non-tty runs, and curses on a dumb
    terminal draws nothing and dies on the first ``getch``. A dumb term therefore
    NEVER engages curses, whatever the flags say.
    """

    if curses is None:
        return False
    if os.environ.get("TERM", "") in ("", "dumb", "unknown"):
        return False
    try:
        return bool(sys.stdin.isatty() and sys.stdout.isatty())
    except (AttributeError, ValueError):
        return False


def _wants_tui(args: argparse.Namespace) -> bool:
    """``--tui`` / ``--no-tui`` / auto: a tty and a terminal that is not dumb."""

    if getattr(args, "no_tui", False):
        return False
    if getattr(args, "tui", False):
        return True
    return _can_curses()


def tui(chat: Chat, *, ticks: int | None = None,
        tick_s: float = 0.0, verbosity: str = "compact",
        preamble: Sequence[str] = ()) -> int:
    """Run the loop with the two drawn windows, in this process.

    ``preamble`` is what the screen starts with — the banner, and whatever the setup
    printed before curses took the terminal. ``endwin`` runs on EVERY exit path
    (``:quit``, EOF, an exception, SIGINT, SIGTERM): a terminal left in curses mode
    is the worst bug this surface could ship.

    THE INBOX HERE IS A PLAIN ``queue.Queue``, not the headless path's
    ``asyncio.Queue``: it is the boundary between the main thread (the box, the
    signal handler) and the world's worker thread, and a plain queue is the object a
    second THREAD may post to without a loop to schedule on.
    """

    if not _can_curses():
        print(f"no tty (TERM={os.environ.get('TERM', '')!r}): the chat runs headless",
              flush=True)
        return repl(chat, ticks=ticks, tick_s=tick_s, verbosity=verbosity)

    ring = LineRing()
    ring.add_lines(preamble)
    box = TextBox()
    screen = Tui(ring, box)
    try:
        screen.start()
    except (CURSES_ERROR, RuntimeError) as exc:
        print(f"curses could not start ({exc}): the chat runs headless", flush=True)
        screen.stop()
        return repl(chat, ticks=ticks, tick_s=tick_s, verbosity=verbosity)

    inbox: queue.Queue = queue.Queue()
    asked: list[int] = []
    saved: dict[int, Any] = {}

    def _stop(signum: int, frame: Any) -> None:
        # THE SAME PATH AS :quit, and only that path: a signal posts the loop's own
        # quit word and nothing else, so the worker's in-flight tick completes and
        # the world closes with its residue check instead of being torn down mid-tick.
        asked.append(signum)
        inbox.put_nowait(":quit")

    for number in (signal.SIGINT, signal.SIGTERM):
        saved[number] = signal.getsignal(number)
        signal.signal(number, _stop)
    try:
        rc = asyncio.run(_screen(chat, inbox, ring, box, screen, ticks=ticks,
                                 tick_s=tick_s, verbosity=verbosity))
    finally:
        screen.stop()
        for number, handler in saved.items():
            signal.signal(number, handler)
        if not chat.closed:
            # The same release the headless path does on a crash: the world's Prolog
            # server is a thread, and the residue check belongs to the clean path.
            try:
                chat.close()
            except RuntimeError:
                pass
    if asked:          # a clean shutdown, and still not the human's :quit
        print(f"the terminal was interrupted (signal {asked[0]}); the screen is back",
              flush=True)
        return 130
    return rc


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
    ap.add_argument("--tui", action="store_true",
                    help="the two-window TUI (a scrollable output window and a text "
                         "box that posts to the same inbox), in this process. "
                         "Default: engaged automatically on a tty whose $TERM is not "
                         "'dumb'; a dumb term never engages curses")
    ap.add_argument("--no-tui", action="store_true",
                    help="force the headless surface (the daemon reader on stdin) even "
                         "on a tty — the gates' path, and the one to reach for when "
                         "the screen is being read by something else")
    return ap.parse_args(argv)


def _surface(chat: Chat, args: argparse.Namespace, tick_s: float,
             preamble: Sequence[str]) -> int:
    """The two surfaces, one choice: the drawn screen or the byte stream.

    ``preamble`` is the TUI's alone (what the screen starts with); the headless path
    prints its own lines exactly as it always has, so its bytes cannot move. Each
    surface builds its own INBOX — the headless one an ``asyncio.Queue`` for the
    daemon reader, the TUI a plain ``queue.Queue`` for the worker thread — because
    the queue IS the thread boundary and only the surface knows which thread it has.
    """

    if not _wants_tui(args):
        return repl(chat, ticks=args.ticks, tick_s=tick_s,
                    verbosity=args.verbosity)
    return tui(chat, ticks=args.ticks, tick_s=tick_s,
               verbosity=args.verbosity, preamble=preamble)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    state_dir = Path(args.state_dir).resolve() if args.state_dir else None
    tick_s = args.tick_s if args.tick_s is not None else (0.0 if args.live else 1.0)
    if args.live:
        import seats

        tier = f"aion chat: LIVE tier, curriculum level {args.level}"
        print(tier)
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
                    # The seat lines scrolled past before curses took the screen; the
                    # placement the seats landed on rides in with the label instead.
                    return _surface(chat, args, tick_s,
                                    preamble=[tier, chat.label, BANNER])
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
    tier = f"aion chat: CPU tier (fixture seats), curriculum level {args.level}"
    print(tier)
    chat = open_cpu(level=args.level, state_dir=state_dir,
                    ingest=not args.no_ingest)
    return _surface(chat, args, tick_s, preamble=[tier, BANNER])


if __name__ == "__main__":
    raise SystemExit(main())
