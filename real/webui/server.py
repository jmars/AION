#!/usr/bin/env python3
"""aion/real/webui/server.py — THE WEB UI'S BRIDGE: one World, one websocket, one port.

WHAT THIS IS. The browser surface's server. It opens ONE chat session through
``real/chat.py``'s own machinery (``open_cpu``/``open_live`` — imported, never
forked), ticks the world on the SERVER's timer, streams every tick to the connected
clients as JSON over one websocket, and serves the built client's files over HTTP
on the SAME port. The session is the TUI's session: ``Chat.hear`` is the only door a
typed line enters by, ``Chat.status``/``Chat.sleep`` are what the observer commands
answer with, and the world ticks whether or not anybody is connected.

THE THREE INVARIANTS (the human's rulings, ledger #1256; they are what the tests
measure):

1. INPUT IS NOT A GATE. The tick loop never awaits a client. An inbound message is
   queued and drained by the loop between ticks, and an outbound message is only
   ``put_nowait``-ed into that client's BOUNDED queue — a client that has stopped
   reading fills its own queue, the OLDEST message is dropped, and the drop is
   counted (``Client.dropped``). The world's clock cannot be held by a browser.

2. THE STALE-OBJECT HAZARD. ``world.last_reply`` and ``world._tick_consult`` are
   set per consult/reply and are NOT cleared per tick, so reading them AFTER a tick
   cannot tell this tick's from an earlier one. The bridge snapshots their IDENTITY
   before ``world.tick`` and emits the field only when the object CHANGED — an
   identity compare, never a deep-equal (a deep-equal would re-emit last tick's
   reply on every quiet tick).

3. READ-ONLY TAPS. Nothing under ``aion/`` is touched: every field is read off the
   world's own records (``TickRecord``, ``relay.admissions``, ``relay.quarantine``,
   ``renderer.flush``/``drain``, ``world.last_reply``, ``world._tick_consult``,
   ``executor.journal``, ``world.sn``, ``seeded_dmn.summary()``) — the same objects
   ``real/chat.py`` prints from, at the grain the schema needs instead of prose.

THE FROZEN EVENT SCHEMA (v1, one JSON text frame per message; ``memory read
handoff-aion-webui-ctx`` obs 3 is the contract, this docstring is its copy — a
change to either is a BLOCKED report, never a silent edit):

  OUTBOUND
  {"type":"session","label":str,"level":int,"tier":"cpu"|"live","tick":int}
      once, on connect, before anything else.
  {"type":"tick","tick":int,"gate":"admitted"|"held","goal":str,
   "proof":"ok"|"no-proof"|"no-reduction","residue":int,"invariant":str,
   "inv_delta":"moved"|"same","arousal":float,
   "crossings":[{"event_id":str,"cls":str,"arrival":int,"admitted_tick":int,
                 "salience":float,"arousal":float,"text":str}],
   "quarantine":[{"id":str,"reason":str}],
   "voice":[{"text":str,"formal":bool}],
   "reply":{"text":str,"reason":str,"mode":str}|null,
   "consult":{"verdict":"ok"|"reframed"|"question"|"declined","kind":str,
              "why":str,"signals":{str:float},"goal":str,"grounded":str,
              "rule":str,"residue":int,"text":str,"canon":bool}|null,
   "act":[{"sexpr":str,"reason":str}],
   "sn":{"mode":str,"a":float,"S":float,"c":float},
   "subjects":{"held":int,"admitted":int,"emitted":int,"own_tail":float}|null,
   "counters":{"consults":int,"reframes":int,"drops":int,"questions":int,
               "internal_ticks":int,"external_ticks":int,"heard":int}}
      one per tick, broadcast to every connected client.
  {"type":"status","lines":[str]} / {"type":"sleep","lines":[str]}
      on request, to the asking client only — the same lines ``Chat.status()`` /
      ``Chat.sleep()`` produce.
  {"type":"error","message":str}
      refused input (an empty ``hear`` is ``Chat.hear``'s own ``ValueError``).

  INBOUND
  {"type":"hear","text":str} · {"type":"status"} · {"type":"sleep"}

THE VOICE IS TWO STREAMS. ``renderer.flush()`` is the live seat's prose (``formal:
false``) and ``renderer.drain()`` the formal lines (``formal: true``); the CPU tier's
flush is empty by design, so its bytes are the formal line alone. The reply ALSO
appears in ``drain()`` with the renderer's ``<- dmn reply`` marker (chat.py's own
observation): the client renders the agent pane from ``reply`` and the stream pane
from ``voice``, so the marker is not a duplicate the schema hides.

DEPS: ``websockets`` 17.4 (pip-installed in the container; the only non-stdlib
import this module adds). Everything else is the loop's own — ``real/chat.py`` is
imported for ``Chat``/``open_cpu``/``open_live`` and nothing here re-implements a
seat, a world or a store.

CLI (mirrors ``real/chat.py``): ``--live`` (the four seats through ``open_live``),
``--ticks``/``--tick-s`` for a bounded run, ``--port`` (default 8300, clear of the
8081-8084 seats), ``--host`` (default 127.0.0.1), ``--static`` (default the built
client at ``real/webui/static``), plus chat.py's ``--level``/``--state-dir``/
``--work``/``--no-ingest``/``--dream-endpoint``.

  python3 real/webui/server.py                  # CPU tier, ws://127.0.0.1:8300/ws
  python3 real/webui/server.py --live --port 8300
  python3 real/webui/server.py --ticks 20 --tick-s 0.2
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence
from urllib.parse import unquote

from websockets.asyncio.server import ServerConnection
from websockets.asyncio.server import serve as ws_serve
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Response

#: ``real/`` must be importable for ``chat``; chat.py bootstraps ``aion/`` and
#: ``real/metacircular`` itself (its own LANE/METACIRCULAR lines), so this is the
#: only path this module adds.
REAL = Path(__file__).resolve().parents[1]
if str(REAL) not in sys.path:
    sys.path.insert(0, str(REAL))

import chat as chat_surface  # noqa: E402  (real/chat.py: imported, never forked)

#: The websocket's path. Anything else on the port is an HTTP request for the
#: built client.
WS_PATH = "/ws"

#: Where the built client lives (UNIT B writes it; this module only serves it).
STATIC_DIR = Path(__file__).resolve().parent / "static"

#: The default port: clear of the seats' 8081-8084.
DEFAULT_PORT = 8300

#: Loopback by default: the surface is a browser on this box. ``--host 0.0.0.0``
#: exposes it, and that is the operator's call, not this module's.
HOST = "127.0.0.1"

#: One client's outbound bound. 256 tick aggregates is minutes of stream at the
#: CPU tier's cadence; a client that falls further behind than that is not reading
#: and the NEWEST state is what it should get when it comes back (drop-oldest).
OUTBOUND_QUEUE = 256

#: The CPU tier's cadence (chat.py's own default). The live tier's tick is its own
#: pace (a seat round-trip), so its default is 0.0.
TICK_S_CPU = 1.0

_CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".map": "application/json",
    ".wasm": "application/wasm",
    ".txt": "text/plain; charset=utf-8",
}


# --------------------------------------------------------------------------- #
# The clients: one bounded queue each, and the drop that keeps the loop free
# --------------------------------------------------------------------------- #


@dataclass
class Client:
    """One connected browser: a bounded outbound queue and the socket behind it.

    THE QUEUE IS INVARIANT 1. The tick loop only ever calls :meth:`offer`, which
    never awaits: a client that has stopped reading can never hold the world's
    clock. When the queue is full the OLDEST message goes — a stream is a view of
    the present, so the newest state is the one worth keeping — and the drop is
    COUNTED, so a stalled browser is visible in the record instead of silent.
    """

    ws: Any
    bound: int = OUTBOUND_QUEUE
    queue: asyncio.Queue = field(init=False, repr=False)
    dropped: int = 0

    def __post_init__(self) -> None:
        self.queue = asyncio.Queue(maxsize=max(1, int(self.bound)))

    def offer(self, message: dict[str, Any]) -> None:
        """Queue one outbound message; drop the oldest when the queue is full."""

        try:
            self.queue.put_nowait(message)
            return
        except asyncio.QueueFull:
            pass
        try:
            self.queue.get_nowait()
        except asyncio.QueueEmpty:      # pragma: no cover - a full queue is not empty
            pass
        self.dropped += 1
        try:
            self.queue.put_nowait(message)
        except asyncio.QueueFull:       # pragma: no cover - bound >= 1
            self.dropped += 1


@dataclass
class Hub:
    """Everyone connected right now. ``broadcast`` never awaits and never fails."""

    bound: int = OUTBOUND_QUEUE
    clients: list[Client] = field(default_factory=list)

    def add(self, ws: Any) -> Client:
        client = Client(ws=ws, bound=self.bound)
        self.clients.append(client)
        return client

    def remove(self, client: Client) -> None:
        with contextlib.suppress(ValueError):
            self.clients.remove(client)

    def broadcast(self, message: dict[str, Any]) -> None:
        for client in list(self.clients):
            client.offer(message)


# --------------------------------------------------------------------------- #
# The schema's two shaped records (pure, so the four verdicts are testable)
# --------------------------------------------------------------------------- #


def reply_message(reply: dict[str, Any] | None) -> dict[str, Any] | None:
    """``world.last_reply`` as the schema's reply record (or ``None``)."""

    if reply is None:
        return None
    return {"text": str(reply.get("text") or ""),
            "reason": str(reply.get("reason") or ""),
            "mode": str(reply.get("mode") or "")}


def consult_message(consult: dict[str, Any] | None) -> dict[str, Any] | None:
    """``world._tick_consult`` as the schema's consult record (or ``None``).

    ``goal``/``grounded``/``rule`` are strings in the schema; a reduction that
    declined has no goal and no grounded form, and those print as ``""`` — the
    ``verdict`` is what says the reduction declined, so an empty string here is
    the honest spelling and not a missing field.
    """

    if consult is None:
        return None
    return {
        "verdict": str(consult.get("verdict") or ""),
        "kind": str(consult.get("kind") or ""),
        "why": str(consult.get("why") or ""),
        "signals": {str(key): float(value)
                    for key, value in (consult.get("signals") or {}).items()},
        "goal": str(consult.get("goal") or ""),
        "grounded": str(consult.get("grounded") or ""),
        "rule": str(consult.get("rule") or ""),
        "residue": int(consult.get("residue") or 0),
        "text": str(consult.get("text") or ""),
        "canon": bool(consult.get("canon")),
    }


# --------------------------------------------------------------------------- #
# The bridge: the session, the schema, and the loop that owns both
# --------------------------------------------------------------------------- #


class Bridge:
    """One chat session, its clients, and the tick loop that is the only owner.

    ONE OWNER. ``Chat.hear``, ``Chat.status`` and ``Chat.sleep`` all touch the
    world (the relay's heap, the store, the Prolog server), so every one of them
    runs on the LOOP's task, never in a connection's: an inbound message is queued
    and drained between ticks, exactly as ``chat.py``'s reader posts TEXT and the
    loop submits it.
    """

    def __init__(self, chat: Any, *, tier: str, ticks: int | None = None,
                 tick_s: float = 0.0, queue_bound: int = OUTBOUND_QUEUE) -> None:
        self.chat = chat
        self.tier = tier
        self.ticks = ticks
        self.tick_s = float(tick_s)
        self.hub = Hub(bound=queue_bound)
        #: Inbound work for the loop: (kind, client, text). Never awaited by a
        #: connection handler, so input cannot gate the tick.
        self.inbox: asyncio.Queue[tuple[str, Client, str]] = asyncio.Queue()
        #: The bridge's own view state: the last invariant it REPORTED (so
        #: ``inv_delta`` is a comparison, not a guess) and the event-id -> text map
        #: the crossings need (``Admission`` carries no text; the relay's own
        #: ``events``/``quarantine`` records do, and an event may cross ticks after
        #: it was submitted).
        self._last_invariant: str | None = None
        self._texts: dict[str, str] = {}
        self._seen_events = 0
        self._seen_quarantine = 0

    # -- the connection ---------------------------------------------------- #

    def session_message(self) -> dict[str, Any]:
        return {"type": "session", "label": str(self.chat.label),
                "level": int(self.chat.level), "tier": self.tier,
                "tick": int(self.chat.tick)}

    async def handler(self, ws: ServerConnection) -> None:
        """One websocket: the session event first, then two independent directions."""

        client = self.hub.add(ws)
        try:
            # Sent before the sender task starts, so the session event is always
            # the first frame on the wire.
            await ws.send(json.dumps(self.session_message()))
            sender = asyncio.create_task(self._sender(client))
            try:
                async for raw in ws:
                    self._inbound(client, raw)
            finally:
                sender.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await sender
        except ConnectionClosed:        # pragma: no cover - a close mid-send
            pass
        finally:
            self.hub.remove(client)

    async def _sender(self, client: Client) -> None:
        """Drain ONE client's queue onto its socket — the only place that awaits it."""

        while True:
            message = await client.queue.get()
            try:
                await client.ws.send(json.dumps(message))
            except ConnectionClosed:
                return

    def _inbound(self, client: Client, raw: str | bytes) -> None:
        """Parse one inbound message and QUEUE it for the loop. Never touches the world."""

        try:
            message = json.loads(raw)
        except (TypeError, ValueError):
            client.offer({"type": "error", "message": "not a JSON message"})
            return
        if not isinstance(message, dict):
            client.offer({"type": "error",
                          "message": "an inbound message is a JSON object"})
            return
        kind = str(message.get("type") or "")
        if kind == "hear":
            text = message.get("text")
            if not isinstance(text, str):
                client.offer({"type": "error",
                              "message": "hear needs a string 'text'"})
                return
            self.inbox.put_nowait(("hear", client, text))
            return
        if kind in ("status", "sleep"):
            self.inbox.put_nowait((kind, client, ""))
            return
        client.offer({"type": "error", "message": f"unknown message type {kind!r}"})

    # -- the loop's own commands (one owner: the loop) --------------------- #

    def _command(self, kind: str, client: Client, text: str) -> None:
        if kind == "hear":
            try:
                self.chat.hear(text)
            except (ValueError, RuntimeError) as exc:
                # An empty line is ``Chat.hear``'s own ValueError: the refusal is
                # the session's answer, not the bridge's opinion.
                client.offer({"type": "error", "message": str(exc)})
            return
        if kind == "status":
            client.offer({"type": "status",
                          "lines": [str(line) for line in self.chat.status()]})
            return
        if kind == "sleep":
            report = self.chat.sleep()
            client.offer({"type": "sleep",
                          "lines": [str(line) for line in report.as_lines()]})
            return

    async def loop(self) -> None:
        """THE LOOP: drain the inbox, tick the world, broadcast, pace. Never awaits input."""

        while self.ticks is None or self.chat.tick < self.ticks:
            for kind, client, text in _drain(self.inbox):
                self._command(kind, client, text)
            if self.chat.closed:
                break
            self.hub.broadcast(await self.tick())
            await asyncio.sleep(self.tick_s if self.tick_s > 0 else 0)

    # -- one tick, as the schema ------------------------------------------- #

    def _refresh_texts(self) -> None:
        """Keep the event-id -> text map current from the relay's own records."""

        relay = self.chat.world.thalamus
        events = getattr(relay, "events", ())
        for event in events[self._seen_events:]:
            self._texts[str(event.id)] = str(getattr(event, "text", ""))
        self._seen_events = len(events)
        quarantine = getattr(relay, "quarantine", ())
        for event, _reason in quarantine[self._seen_quarantine:]:
            self._texts[str(event.id)] = str(getattr(event, "text", ""))
        self._seen_quarantine = len(quarantine)

    async def tick(self) -> dict[str, Any]:
        """Advance the session one tick and return the aggregate the schema names.

        THE SNAPSHOT IS TAKEN BEFORE THE TICK, and compared by IDENTITY after it:
        ``world.last_reply``/``world._tick_consult`` are not cleared per tick, so a
        value read after the tick cannot say whether THIS tick set it. The three
        lines that advance the session are ``Chat.step``'s own (``world.tick``,
        ``chat.tick += 1``, the renderer's flush-then-drain); the formatted lines
        ``Chat.step`` returns cannot carry the two voice streams apart or the
        record's structured fields, which is why the aggregate is built here.
        """

        chat = self.chat
        world = chat.world
        relay = world.thalamus
        executor = world.executor
        reply_before = world.last_reply
        consult_before = getattr(world, "_tick_consult", None)
        admissions_before = len(relay.admissions)
        quarantine_before = len(relay.quarantine)
        refusals_before = int(getattr(executor, "refusals", 0)) if executor is not None else 0

        record = await world.tick(chat.tick)
        chat.tick += 1
        self._refresh_texts()

        # THE VOICE, both streams (chat.py's flush-then-drain order): the seat's
        # prose first, then the formal lines the renderer buffered.
        voice = [{"text": str(text), "formal": False}
                 for text in world.renderer.flush()]
        voice += [{"text": str(text), "formal": True}
                  for text in world.renderer.drain()]

        reply = reply_message(world.last_reply
                             if world.last_reply is not reply_before else None)
        current_consult = getattr(world, "_tick_consult", None)
        consult = consult_message(current_consult
                                 if current_consult is not consult_before else None)

        act: list[dict[str, str]] = []
        if executor is not None and int(getattr(executor, "refusals", 0)) > refusals_before:
            journal = getattr(executor, "journal", None) or []
            if journal:
                newest = journal[-1]
                act = [{"sexpr": str(getattr(newest, "sexpr", "")),
                        "reason": str(getattr(newest, "reason", ""))}]

        arousal = float(getattr(relay, "arousal", 0.0))
        crossings = [
            {"event_id": str(admission.event_id),
             "cls": str(admission.cls.value),
             "arrival": int(admission.arrival),
             "admitted_tick": int(admission.admitted_tick),
             "salience": float(admission.salience),
             "arousal": arousal,
             "text": self._texts.get(str(admission.event_id), "")}
            for admission in relay.admissions[admissions_before:]
        ]
        quarantine = [{"id": str(event.id), "reason": str(reason)}
                      for event, reason in relay.quarantine[quarantine_before:]]

        delta = "moved" if record.invariant != self._last_invariant else "same"
        self._last_invariant = record.invariant

        return {
            "type": "tick",
            "tick": int(record.tick),
            "gate": "admitted" if record.admitted else "held",
            "goal": str(record.goal or ""),
            "proof": "ok" if record.ok else ("no-proof" if record.admitted
                                             else "no-reduction"),
            "residue": int(record.residue),
            "invariant": str(record.invariant),
            "inv_delta": delta,
            "arousal": arousal,
            "crossings": crossings,
            "quarantine": quarantine,
            "voice": voice,
            "reply": reply,
            "consult": consult,
            "act": act,
            "sn": {"mode": str(record.mode), "a": float(record.attention),
                   "S": float(record.setpoint), "c": float(record.cannibalization)},
            "subjects": _subjects(world),
            "counters": {
                "consults": int(getattr(world, "consults", 0)),
                "reframes": int(getattr(world, "consult_reframes", 0)),
                "drops": int(getattr(world, "consult_drops", 0)),
                "questions": int(getattr(world, "consult_questions", 0)),
                "internal_ticks": int(getattr(world.sn, "internal_ticks", 0)),
                "external_ticks": int(getattr(world.sn, "external_ticks", 0)),
                "heard": int(chat.heard),
            },
        }


def _drain(inbox: asyncio.Queue) -> list[tuple[str, Client, str]]:
    """Everything the inbox holds right now — the loop's one read of it."""

    out: list[tuple[str, Client, str]] = []
    while True:
        try:
            out.append(inbox.get_nowait())
        except asyncio.QueueEmpty:
            return out


def _subjects(world: Any) -> dict[str, Any] | None:
    """The working set's own numbers, or ``None`` when the seam keeps none.

    ``chat.py``'s ``_dmn_subjects`` diet, at the grain the schema needs: a seam
    with no ``summary`` (the fixture workload) has no working set to report, and a
    summary that cannot be read is the same ``None`` rather than a broken stream.
    """

    summary = getattr(world.seeded_dmn, "summary", None)
    if not callable(summary):
        return None
    try:
        working = summary().get("working_set") or None
    except Exception:                   # noqa: BLE001 - a bad summary is not a crash
        return None
    if not working:
        return None
    return {"held": int(working.get("held", 0)),
            "admitted": int(working.get("admitted", 0)),
            "emitted": int(working.get("emitted", 0)),
            "own_tail": float(working.get("own_tail", 0.0))}


# --------------------------------------------------------------------------- #
# The static client: the built files, on the same port
# --------------------------------------------------------------------------- #


def _response(status: int, reason: str, body: bytes, ctype: str) -> Response:
    return Response(status, reason, Headers([
        ("Content-Type", ctype),
        ("Content-Length", str(len(body))),
        ("Cache-Control", "no-store"),
    ]), body)


def _text_response(status: int, reason: str, text: str) -> Response:
    return _response(status, reason, text.encode("utf-8"),
                     "text/plain; charset=utf-8")


def static_response(root: Path, request_path: str) -> Response:
    """One HTTP request answered from the built client's directory.

    No directory listing and no path escapes: a resolved target that is not under
    the root is a 403, and a missing file is a 404 (never an index fallback — a
    client that asks for a missing asset should see it missing).
    """

    path = unquote(request_path.split("?", 1)[0].split("#", 1)[0])
    if path in ("", "/"):
        path = "/index.html"
    root = root.resolve()
    target = (root / path.lstrip("/")).resolve()
    try:
        target.relative_to(root)
    except ValueError:
        return _text_response(403, "Forbidden", "outside the static directory\n")
    if target.is_dir():
        target = target / "index.html"
    if not target.is_file():
        return _text_response(404, "Not Found", f"not found: {path}\n")
    body = target.read_bytes()
    ctype = _CONTENT_TYPES.get(target.suffix.lower(), "application/octet-stream")
    return _response(200, "OK", body, ctype)


def static_requests(root: Path) -> Callable[[Any, Any], Response | None]:
    """The server's ``process_request``: the websocket path upgrades, the rest is HTTP."""

    def process_request(connection: Any, request: Any) -> Response | None:
        if request.path.split("?", 1)[0] == WS_PATH:
            return None                  # continue the websocket handshake
        return static_response(root, request.path)

    return process_request


# --------------------------------------------------------------------------- #
# The server
# --------------------------------------------------------------------------- #


async def serve(chat: Any, *, port: int = DEFAULT_PORT, host: str = HOST,
                ticks: int | None = None, tick_s: float = 0.0,
                static_dir: Path = STATIC_DIR, queue_bound: int = OUTBOUND_QUEUE,
                tier: str | None = None,
                on_ready: Callable[[Bridge, Any], None] | None = None) -> int:
    """Serve the client and tick the world; return when a bounded run ends.

    ``ticks`` caps the run (``None`` = until cancelled, which is what ``main``'s
    Ctrl-C is); ``port=0`` lets the OS choose (the tests do, and read the bound
    port off ``server.sockets`` in ``on_ready``). The session is closed on the way
    out through ``Chat.close`` — the loop's residue contract is not optional.
    """

    if tier is None:
        tier = "live" if str(chat.label).startswith("live") else "cpu"
    bridge = Bridge(chat, tier=tier, ticks=ticks, tick_s=tick_s,
                    queue_bound=queue_bound)
    try:
        async with ws_serve(bridge.handler, host, port,
                            process_request=static_requests(Path(static_dir))) as server:
            if on_ready is not None:
                on_ready(bridge, server)
            await bridge.loop()
    finally:
        if not chat.closed:
            chat.close()
    return 0


# --------------------------------------------------------------------------- #
# argparse / main (chat.py's shape)
# --------------------------------------------------------------------------- #


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="the Aion web UI's bridge: one World on the server's own timer, "
                    "the frozen event schema over one websocket, and the built "
                    "client served on the same port")
    ap.add_argument("--live", action="store_true",
                    help="bring the four seats up (open_live) instead of the "
                         "deterministic CPU tier")
    ap.add_argument("--level", type=int, default=chat_surface.LEVEL,
                    help=f"the curriculum level a session ingests "
                         f"(default {chat_surface.LEVEL})")
    ap.add_argument("--ticks", type=int, default=None,
                    help="stop after this many ticks (default: run until Ctrl-C)")
    ap.add_argument("--tick-s", type=float, default=None,
                    help="the loop's own pacing between ticks (default 1.0 CPU, "
                         "0.0 live)")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT,
                    help=f"the one port: websocket on {WS_PATH} and the client's "
                         f"files on everything else (default {DEFAULT_PORT})")
    ap.add_argument("--host", default=HOST,
                    help=f"the bind address (default {HOST}; 0.0.0.0 exposes it)")
    ap.add_argument("--static", default=None,
                    help=f"the built client's directory (default {STATIC_DIR})")
    ap.add_argument("--state-dir", default=None,
                    help="where the epoch book is persisted (default: a temp dir)")
    ap.add_argument("--work", default=None,
                    help="scratch dir for the live tier's serve logs (default: temp)")
    ap.add_argument("--no-ingest", action="store_true",
                    help="open on an empty store (nothing to retrieve)")
    ap.add_argument("--dream-endpoint", default=None,
                    help="the live twin's endpoint (--live only; default "
                         "AION_MC_DREAM). Unset means the dream arm is OFF")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    import os

    args = parse_args(argv)
    state_dir = Path(args.state_dir).resolve() if args.state_dir else None
    static_dir = Path(args.static).resolve() if args.static else STATIC_DIR
    tick_s = args.tick_s if args.tick_s is not None else (
        0.0 if args.live else TICK_S_CPU)

    if args.live:
        import seats

        work_dir = Path(args.work).resolve() if args.work else Path(
            tempfile.mkdtemp(prefix="aion-webui-work-"))
        work_dir.mkdir(parents=True, exist_ok=True)
        print(f"aion webui: LIVE tier, curriculum level {args.level}, "
              f"ws://{args.host}:{args.port}{WS_PATH}")
        try:
            with seats.GpuLock() as lock:
                print(f"  GPU lock held (waited {lock.waited_s:.1f}s)")
                chat, servers, swap = chat_surface.open_live(
                    level=args.level, state_dir=state_dir, work_dir=work_dir,
                    dream_endpoint=args.dream_endpoint
                    or os.environ.get("AION_MC_DREAM"))
                try:
                    print(f"  session: {chat.label}")
                    asyncio.run(serve(chat, port=args.port, host=args.host,
                                      ticks=args.ticks, tick_s=tick_s,
                                      static_dir=static_dir, tier="live"))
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
        return 0

    print(f"aion webui: CPU tier (fixture seats), curriculum level {args.level}, "
          f"ws://{args.host}:{args.port}{WS_PATH}")
    chat = chat_surface.open_cpu(level=args.level, state_dir=state_dir,
                                 ingest=not args.no_ingest)
    try:
        asyncio.run(serve(chat, port=args.port, host=args.host, ticks=args.ticks,
                          tick_s=tick_s, static_dir=static_dir, tier="cpu"))
    except KeyboardInterrupt:
        pass
    finally:
        if not chat.closed:
            chat.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
