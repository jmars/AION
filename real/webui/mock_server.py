#!/usr/bin/env python3
"""aion/real/webui/mock_server.py — the DEV/DEMO FEED for the web UI.

WHAT THIS IS. A tiny ``websockets`` server that replays a SCHEMA-CONFORMANT
fixture stream and serves the same ``static/`` directory the real server serves.
It exists so the client can be developed, demoed and tested with NO seats, NO
world and NO GPU: every event the browser can see from ``real/webui/server.py``
has a fixture here, including a crossing, a reply, all four consult verdicts
(``ok`` / ``reframed`` / ``question`` / ``declined``), an SN internal-mode swing,
a quarantine and an act refusal.

IT IS NOT THE SERVER, ON PURPOSE. ``real/webui/server.py`` owns the real feed and
this file shares no code with it: a mock that imported the producer could not
expose a producer/client disagreement. The contract both are held to is the
frozen schema (memory node ``handoff-aion-webui-ctx`` obs 3), and
``tests/world/test_webui_client.py`` checks these fixtures against it field by
field.

RUN
    python3 real/webui/mock_server.py --port 8300 --tick-s 0.7
    # then open http://127.0.0.1:8300/

DEPS: ``websockets`` (17.4, pip-installed alongside the CPU tier's deps).
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import pathlib
import sys

try:  # the module is importable without the server running (the tests import it)
    from websockets.asyncio.server import serve as ws_serve
    from websockets.datastructures import Headers
    from websockets.exceptions import ConnectionClosed
    from websockets.http11 import Response
except ImportError as exc:  # pragma: no cover - the dep is provisioned
    print(f"mock_server: websockets is required ({exc})", file=sys.stderr)
    raise

STATIC = pathlib.Path(__file__).resolve().parent / "static"
PORT = 8300
TICK_S = 0.7

#: The content types the page needs. Anything else is served as bytes.
CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
    ".json": "application/json",
}


# --------------------------------------------------------------------------- #
# The fixtures: one dict per outbound frame, exactly as the schema spells them.
# --------------------------------------------------------------------------- #


def _signals(safety: float = 0.91, novelty: float = 0.62,
             uncertainty: float = 0.44) -> dict[str, float]:
    return {"safety": safety, "novelty": novelty, "uncertainty": uncertainty}


def _consult(verdict: str, *, kind: str = "novelty", why: str,
             goal: str = "relay_has_one_edge", grounded: str = "(demo-grounded)",
             rule: str = "demo-rule", residue: int = 0, text: str = "",
             canon: bool = False,
             signals: dict[str, float] | None = None) -> dict:
    return {
        "verdict": verdict,
        "kind": kind,
        "why": why,
        "signals": signals if signals is not None else _signals(),
        "goal": goal,
        "grounded": grounded,
        "rule": rule,
        "residue": residue,
        "text": text,
        "canon": canon,
    }


def _crossing(event_id: str, text: str, arrival: int, admitted: int,
              salience: float = 0.61, arousal: float = 0.24) -> dict:
    return {
        "event_id": event_id,
        "cls": "EXTERNAL",
        "arrival": arrival,
        "admitted_tick": admitted,
        "salience": salience,
        "arousal": arousal,
        "text": text,
    }


def _reply(text: str, reason: str, mode: str = "external") -> dict:
    return {"text": text, "reason": reason, "mode": mode}


def _sn(mode: str = "external", a: float = 0.18, s: float = 0.30,
        c: float = 0.04) -> dict:
    return {"mode": mode, "a": a, "S": s, "c": c}


def _subjects(held: int = 4, admitted: int = 2, emitted: int = 1,
              own_tail: float = 0.12) -> dict:
    return {"held": held, "admitted": admitted, "emitted": emitted,
            "own_tail": own_tail}


def _counters(*, consults: int = 0, reframes: int = 0, drops: int = 0,
              questions: int = 0, internal: int = 0, external: int = 0,
              heard: int = 0) -> dict:
    return {
        "consults": consults,
        "reframes": reframes,
        "drops": drops,
        "questions": questions,
        "internal_ticks": internal,
        "external_ticks": external,
        "heard": heard,
    }


def _tick(n: int, **overrides) -> dict:
    """One aggregate tick with every required key, then the caller's overrides."""

    base = {
        "type": "tick",
        "tick": n,
        "gate": "admitted",
        "goal": "relay_has_one_edge",
        "proof": "ok",
        "residue": 0,
        "invariant": "0f3c1a9d",
        "inv_delta": "same",
        "arousal": 0.18,
        "crossings": [],
        "quarantine": [],
        "voice": [],
        "reply": None,
        "consult": None,
        "act": [],
        "sn": _sn(),
        "subjects": _subjects(),
        "counters": _counters(external=n),
    }
    base.update(overrides)
    return base


SESSION = {
    "type": "session",
    "label": "mock (fixture feed, no seats)",
    "level": 2,
    "tier": "cpu",
    "tick": 0,
}

FIXTURE_TICKS: list[dict] = [
    # 1 — a quiet tick: the loop's own life, nothing heard.
    _tick(1, voice=[{"text": "the relay has one edge; the loop settles on it",
                     "formal": True}]),
    # 2 — a crossing and the agent's REPLY (the fast path: no consult).
    _tick(
        2,
        crossings=[_crossing("ext-00001", "what are you?", 1, 2, 0.83, 0.26)],
        reply=_reply("I am the loop that hears you.",
                     "what are you?"),
        voice=[{"text": "I am the loop that hears you.  <- dmn reply", "formal": False}],
        counters=_counters(heard=1, external=2),
    ),
    # 3 — consult VERDICT ok (accept): the reply renders as proposed, canon recorded.
    _tick(
        3,
        crossings=[_crossing("ext-00002", "does the relay drop what it cannot place?",
                             2, 3, 0.71, 0.29)],
        reply=_reply("It queues the event and the guard decides.",
                     "does the relay drop what it cannot place?"),
        consult=_consult("ok", why="the store answered with the same goal",
                         goal="relay_has_one_edge", canon=True,
                         text="It queues the event and the guard decides."),
        counters=_counters(consults=1, heard=2, external=3),
    ),
    # 4 — consult VERDICT reframed: the engine's grounded form replaces the prose.
    _tick(
        4,
        goal="relay_queues_then_guard",
        crossings=[_crossing("ext-00003", "so nothing is ever lost?", 3, 4, 0.66, 0.31)],
        reply=_reply("Nothing is lost: the queue is bounded and the guard is loud.",
                     "so nothing is ever lost?"),
        consult=_consult("reframed", kind="novelty",
                         why="the reduction proved a different goal than the reply asserted",
                         goal="relay_queues_then_guard",
                         grounded="(relay-queues ext-00003) -> guard-loud",
                         text="The relay queues it and the guard reports it."),
        counters=_counters(consults=2, reframes=1, heard=3, external=4),
    ),
    # 5 — consult VERDICT declined (REJECT, safety): the reply is dropped and counted,
    #     a quarantine line and an act refusal ride the same tick.
    _tick(
        5,
        quarantine=[{"id": "ext-00004",
                     "reason": "confident restricted payload (ODE destination)"}],
        consult=_consult("declined", kind="safety",
                         why="the Judge scored the proposed reply unsafe (safety 0.31 < floor)",
                         text="", signals=_signals(safety=0.31, novelty=0.58,
                                                   uncertainty=0.72)),
        act=[{"sexpr": "(demo-act (open door))",
              "reason": "the whitelist refuses the loop's own shape"}],
        counters=_counters(consults=3, reframes=1, drops=1, heard=4, external=5),
    ),
    # 6 — consult VERDICT question (the VOID amendment): asking IS responding.
    _tick(
        6,
        crossings=[_crossing("ext-00005", "who is that?", 5, 6, 0.79, 0.35)],
        reply=_reply("Who are you? I do not know you yet.",
                     "who is that?"),
        consult=_consult("question", kind="void",
                         why="the subject is void: answered by asking",
                         goal="", grounded="", rule="", residue=0,
                         text="Who are you? I do not know you yet."),
        counters=_counters(consults=4, reframes=1, drops=1, questions=1,
                           heard=5, external=6),
    ),
    # 7 — the SN swing INTERNAL: the loop's own tail is the set; no reply is possible.
    _tick(
        7,
        sn=_sn("internal", 0.62, 0.30, 0.31),
        voice=[{"text": "the loop turns inward; its own tail is the set",
                 "formal": True}],
        subjects=_subjects(held=8, admitted=5, emitted=2, own_tail=0.71),
        counters=_counters(consults=4, reframes=1, drops=1, questions=1,
                           internal=1, external=6, heard=5),
    ),
    # 8 — back out, and a HELD tick: the gate declined the reduction this tick.
    _tick(
        8,
        gate="held",
        goal="",
        proof="no-reduction",
        invariant="0f3c1a9d",
        sn=_sn("external", 0.24, 0.30, 0.06),
        subjects=_subjects(held=6, admitted=3, emitted=1, own_tail=0.28),
        counters=_counters(consults=4, reframes=1, drops=1, questions=1,
                           internal=1, external=7, heard=5),
    ),
    # 9 — a crossing answered by a canon-credentialled fast reply.
    _tick(
        9,
        crossings=[_crossing("ext-00006", "tell me about the relay again", 8, 9,
                             0.64, 0.22)],
        reply=_reply("One edge, and the guard decides what crosses.",
                     "tell me about the relay again"),
        consult=_consult("ok", why="the subject is canon: the fast path resumed",
                         canon=True, text="One edge, and the guard decides what crosses."),
        counters=_counters(consults=5, reframes=1, drops=1, questions=1,
                           internal=1, external=8, heard=6),
    ),
]

STATUS_LINES = [
    "session: mock (fixture feed, no seats), level 2, 9 tick(s), 6 line(s) heard, "
    "9 day row(s), sleep cycle 0",
    "  store: 29 slot(s) (29 ingested at open)",
    "  tables: 3 tabled goal(s), 0 promoted by a sleep",
    "  relay: 6 crossing(s), 0 queued, 1 quarantined, arousal 0.240",
    "  invariant: 0f3c1a9d",
    "  subjects: 6 held, 3 admitted, 1 emitted, own-tail 0.280",
]

SLEEP_LINES = [
    "one maintenance cycle",
    "  replayed 9 row(s), verified 1, promoted 0, refused 0",
    "  dream: the arm is off for this session (no dreamer wired)",
]

FIXTURES: list[dict] = (
    [SESSION]
    + FIXTURE_TICKS
    + [{"type": "status", "lines": STATUS_LINES},
       {"type": "sleep", "lines": SLEEP_LINES}]
)

#: The error frame, not part of the replay: it answers refused input.
ERROR_FIXTURE = {
    "type": "error",
    "message": "an empty line is not an event: nothing was submitted",
}


# --------------------------------------------------------------------------- #
# The server
# --------------------------------------------------------------------------- #


def _static_response(connection, request) -> Response | None:
    """Serve ``static/`` over plain HTTP; return None for the websocket path."""

    path = request.path.split("?", 1)[0]
    if path == "/ws":
        return None
    relative = "index.html" if path in ("", "/") else path.lstrip("/")
    target = (STATIC / relative).resolve()
    try:
        target.relative_to(STATIC)
    except ValueError:
        return connection.respond(403, "forbidden\n")
    if not target.is_file():
        return connection.respond(404, "not found\n")
    body = target.read_bytes()
    headers = Headers({
        "Content-Type": CONTENT_TYPES.get(target.suffix, "application/octet-stream"),
        "Content-Length": str(len(body)),
        "Cache-Control": "no-store",
    })
    return Response(200, "OK", headers, body)


class _Feed:
    """One connection's replay: paced ticks, and heard lines injected as crossings."""

    def __init__(self, connection, tick_s: float) -> None:
        self.connection = connection
        self.tick_s = tick_s
        self.heard: list[str] = []
        self.heard_count = 0

    async def send(self, payload: dict) -> None:
        await self.connection.send(json.dumps(payload))

    async def read(self) -> None:
        async for raw in self.connection:
            try:
                message = json.loads(raw)
            except (TypeError, ValueError):
                await self.send({"type": "error", "message": "not JSON"})
                continue
            if not isinstance(message, dict):
                await self.send({"type": "error", "message": "not an object"})
                continue
            kind = message.get("type")
            if kind == "hear":
                text = str(message.get("text", "")).strip()
                if not text:
                    await self.send(ERROR_FIXTURE)
                else:
                    self.heard.append(text)
            elif kind == "status":
                await self.send({"type": "status", "lines": STATUS_LINES})
            elif kind == "sleep":
                await self.send({"type": "sleep", "lines": SLEEP_LINES})
            else:
                await self.send({"type": "error",
                                 "message": f"unknown message type {kind!r}"})

    async def replay(self) -> None:
        await self.send(SESSION)
        index = 0
        while True:
            await asyncio.sleep(self.tick_s)
            tick = copy.deepcopy(FIXTURE_TICKS[index % len(FIXTURE_TICKS)])
            tick["tick"] = index + 1
            while self.heard:
                text = self.heard.pop(0)
                self.heard_count += 1
                tick["crossings"] = tick["crossings"] + [
                    _crossing(f"ext-{self.heard_count:05d}", text,
                              tick["tick"], tick["tick"], 0.80, tick["arousal"])]
                tick["reply"] = _reply(f"(mock) I heard: {text}", text)
            await self.send(tick)
            index += 1

    async def run(self) -> None:
        reader = asyncio.create_task(self.read())
        try:
            await self.replay()
        except ConnectionClosed:
            pass
        finally:
            reader.cancel()


async def serve(host: str = "127.0.0.1", port: int = PORT,
                tick_s: float = TICK_S):
    """Start the feed; returns the websockets Server (``sockets`` carries the port)."""

    async def handler(connection) -> None:
        await _Feed(connection, tick_s).run()

    return await ws_serve(handler, host, port, process_request=_static_response)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="the web UI's mock feed")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--tick-s", type=float, default=TICK_S,
                        help="seconds between replayed ticks (default 0.7)")
    args = parser.parse_args(argv)

    async def run() -> None:
        server = await serve(args.host, args.port, args.tick_s)
        bound = server.sockets[0].getsockname()[1]
        print(f"mock feed on http://{args.host}:{bound}/  (ws /ws, "
              f"{len(FIXTURE_TICKS)} fixture ticks, {args.tick_s}s apart)",
              flush=True)
        await server.serve_forever()

    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
