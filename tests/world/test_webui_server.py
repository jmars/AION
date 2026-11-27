"""THE WEB UI'S BRIDGE AT GATE GRAIN: the schema, the hear path, the tick, the drop.

Every claim here is measured on a REAL session — ``chat_surface.open_cpu``, the
shipped ``World``/``Chat``/relay, no network, no model, no GPU, no container — and
a REAL websocket on a real port. The sessions are SHORT (a handful of ticks)
because the bridge is what runs a long one.

THE CLAIMS, and why each is a claim rather than a restatement of the code:

1. THE FROZEN SCHEMA. The session event arrives first, with exactly the four keys
   the contract names, and the tick aggregate carries EXACTLY the aggregate's key
   set with the right types at every level (a nested object's key set included).
   The aggregate's two conditional fields are ``null`` on the CPU tier for the
   reason the schema gives — no reply was spoken on the first tick, and the CPU
   seam declares no consult machinery — so the consult/reply RECORDS are shaped by
   ``server.consult_message``/``reply_message`` and tested directly, all four
   verdicts included, which is what the Elm client has to decode.

2. HEARING IS ``Chat.hear``. A line posted as ``{"type":"hear"}`` crosses the
   relay's own edge and appears in the NEXT aggregate's ``crossings`` with its text
   (``Admission`` carries no text; the bridge keeps the relay's own event record),
   and the aggregate's ``heard`` counter is the session's.

3. AN EMPTY LINE IS THE SESSION'S REFUSAL. ``Chat.hear``'s ``ValueError`` comes
   back as an ``error`` event carrying that sentence, and nothing was submitted.

4. INPUT IS NOT A GATE. A client that cannot accept data cannot hold the clock: the
   outbound queue is BOUNDED, the oldest message is dropped and COUNTED (measured
   directly on ``Client`` — an ``offer`` that never awaits), and a bounded run with
   one stalled peer attached still delivers EVERY tick, in order, to the peer that
   reads, with the drops counted on the stalled one. The socket is the one faked
   piece there (a real TCP peer only blocks after megabytes of buffer, which would
   measure the kernel and not this module); everything above it is shipped code.

5. THE CLIENT IS SERVED ON THE SAME PORT. ``/`` is ``index.html``, an asset comes
   back with its content type, a missing file is a 404, and a traversal attempt is
   refused — all while the websocket is live on the same port.

NO BROWSER IS IN THIS CONTAINER: that the Elm client RENDERS what these messages
say (xterm.js panes, the SVG triple network) is PROJECTION, not measured here.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

AION = Path(__file__).resolve().parents[2]
for _path in (AION, AION / "real", AION / "real" / "webui"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from websockets.asyncio.client import connect  # noqa: E402

import chat as chat_surface  # noqa: E402  (real/chat.py — the session, imported)
import server as webui        # noqa: E402  (real/webui/server.py — this unit)

#: The frozen schema (``handoff-aion-webui-ctx`` obs 3), as key sets: an extra key
#: is as much a schema change as a missing one, so the tests compare SETS.
SESSION_KEYS = {"type", "label", "level", "tier", "tick"}
TICK_KEYS = {"type", "tick", "gate", "goal", "proof", "residue", "invariant",
             "inv_delta", "arousal", "crossings", "quarantine", "voice", "reply",
             "consult", "act", "sn", "subjects", "counters"}
CROSSING_KEYS = {"event_id", "cls", "arrival", "admitted_tick", "salience",
                 "arousal", "text"}
QUARANTINE_KEYS = {"id", "reason"}
VOICE_KEYS = {"text", "formal"}
REPLY_KEYS = {"text", "reason", "mode"}
CONSULT_KEYS = {"verdict", "kind", "why", "signals", "goal", "grounded", "rule",
                "residue", "text", "canon"}
ACT_KEYS = {"sexpr", "reason"}
SN_KEYS = {"mode", "a", "S", "c"}
SUBJECT_KEYS = {"held", "admitted", "emitted", "own_tail"}
COUNTER_KEYS = {"consults", "reframes", "drops", "questions", "internal_ticks",
                "external_ticks", "heard"}

#: The line the hear test posts. It is the suite's own (``test_chat``'s stocked
#: store answers it), so a crossing is the relay's decision and not a fixture's.
HEARD = "hello, does the effector reach the dmn"


# --------------------------------------------------------------------------- #
# the harness: a real server on a real port, in this process
# --------------------------------------------------------------------------- #


@contextlib.asynccontextmanager
async def _served(chat, **kwargs):
    """Run ``server.serve`` on an OS-chosen port and hand back the bridge."""

    ready = asyncio.Event()
    box: dict = {}

    def on_ready(bridge, server):
        box["bridge"] = bridge
        box["port"] = server.sockets[0].getsockname()[1]
        ready.set()

    task = asyncio.create_task(webui.serve(chat, port=0, on_ready=on_ready, **kwargs))
    try:
        try:
            await asyncio.wait_for(ready.wait(), 20)
        except asyncio.TimeoutError:      # pragma: no cover - the server never bound
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
            raise AssertionError("the bridge never started serving")
        yield box
    finally:
        task.cancel()
        # A CancelledError is the harness's own; anything else (a residue break on
        # the way out, say) is the session's and must not be swallowed.
        with contextlib.suppress(asyncio.CancelledError):
            await task


def _url(port: int) -> str:
    return f"ws://127.0.0.1:{port}{webui.WS_PATH}"


async def _next(ws, timeout: float = 20.0) -> dict:
    return json.loads(await asyncio.wait_for(ws.recv(), timeout))


async def _until(ws, wanted, *, limit: int = 40) -> dict:
    """Read messages until ``wanted(message)`` holds; the stream is the clock."""

    for _ in range(limit):
        message = await _next(ws)
        if wanted(message):
            return message
    raise AssertionError(f"no message satisfied the predicate in {limit} messages")


def _cpu(directory: str):
    """A real CPU session, the same construction the world's tests use."""

    return chat_surface.open_cpu(level=2, state_dir=Path(directory))


# --------------------------------------------------------------------------- #
# 1. the frozen schema
# --------------------------------------------------------------------------- #


def _assert_session(message: dict) -> None:
    assert set(message) == SESSION_KEYS, sorted(message)
    assert message["type"] == "session"
    assert isinstance(message["label"], str) and message["label"]
    assert isinstance(message["level"], int) and not isinstance(message["level"], bool)
    assert message["tier"] == "cpu"
    assert isinstance(message["tick"], int) and message["tick"] >= 0


def _assert_tick(message: dict) -> None:
    assert set(message) == TICK_KEYS, sorted(set(message) ^ TICK_KEYS)
    assert message["type"] == "tick"
    assert isinstance(message["tick"], int) and not isinstance(message["tick"], bool)
    assert message["gate"] in ("admitted", "held"), message["gate"]
    assert isinstance(message["goal"], str), message["goal"]
    assert message["proof"] in ("ok", "no-proof", "no-reduction"), message["proof"]
    assert isinstance(message["residue"], int) and message["residue"] >= 0
    assert isinstance(message["invariant"], str)
    assert message["inv_delta"] in ("moved", "same"), message["inv_delta"]
    assert isinstance(message["arousal"], float)

    assert isinstance(message["crossings"], list)
    for crossing in message["crossings"]:
        assert set(crossing) == CROSSING_KEYS, sorted(crossing)
        assert isinstance(crossing["event_id"], str) and crossing["event_id"]
        assert isinstance(crossing["cls"], str)
        assert isinstance(crossing["arrival"], int)
        assert isinstance(crossing["admitted_tick"], int)
        assert isinstance(crossing["salience"], float)
        assert isinstance(crossing["arousal"], float)
        assert isinstance(crossing["text"], str)

    assert isinstance(message["quarantine"], list)
    for held in message["quarantine"]:
        assert set(held) == QUARANTINE_KEYS, sorted(held)
        assert isinstance(held["id"], str) and isinstance(held["reason"], str)

    assert isinstance(message["voice"], list)
    for line in message["voice"]:
        assert set(line) == VOICE_KEYS, sorted(line)
        assert isinstance(line["text"], str) and isinstance(line["formal"], bool)

    if message["reply"] is not None:
        assert set(message["reply"]) == REPLY_KEYS, sorted(message["reply"])
        for key in REPLY_KEYS:
            assert isinstance(message["reply"][key], str), (key, message["reply"])
    if message["consult"] is not None:
        assert set(message["consult"]) == CONSULT_KEYS, sorted(message["consult"])

    assert isinstance(message["act"], list)
    for acted in message["act"]:
        assert set(acted) == ACT_KEYS, sorted(acted)
        assert isinstance(acted["sexpr"], str) and isinstance(acted["reason"], str)

    assert set(message["sn"]) == SN_KEYS, sorted(message["sn"])
    assert isinstance(message["sn"]["mode"], str)
    for key in ("a", "S", "c"):
        assert isinstance(message["sn"][key], float), (key, message["sn"])

    if message["subjects"] is not None:
        assert set(message["subjects"]) == SUBJECT_KEYS, sorted(message["subjects"])
        for key in ("held", "admitted", "emitted"):
            assert isinstance(message["subjects"][key], int), (key, message["subjects"])
        assert isinstance(message["subjects"]["own_tail"], float)

    assert set(message["counters"]) == COUNTER_KEYS, sorted(message["counters"])
    for key, value in message["counters"].items():
        assert isinstance(value, int) and not isinstance(value, bool), (key, value)
        assert value >= 0, (key, value)


def test_the_session_event_and_the_tick_aggregate_are_the_frozen_schema() -> None:
    """Connect, get the session event, get an aggregate: every key, every type."""

    async def scenario() -> None:
        with tempfile.TemporaryDirectory(prefix="aion-webui-schema-") as directory:
            chat = _cpu(directory)
            async with _served(chat, tick_s=0.01) as box:
                async with connect(_url(box["port"]), proxy=None) as ws:
                    _assert_session(await _next(ws))
                    aggregate = await _until(ws, lambda m: m["type"] == "tick")
                    _assert_tick(aggregate)
                    # THE CPU TIER'S TWO NULLS, for the schema's own reasons: the
                    # first tick spoke no reply (nothing was heard, so nothing was
                    # addressed), and the fixture seam declares no consult
                    # machinery — the consult record's shape is tested below.
                    assert aggregate["reply"] is None, aggregate["reply"]
                    assert aggregate["consult"] is None, aggregate["consult"]
                    # A CPU seam DOES keep a working set (DrivenDmn's summary), so
                    # the subjects object is present rather than the null case.
                    assert aggregate["subjects"] is not None, aggregate["subjects"]

    asyncio.run(scenario())


def test_the_consult_and_reply_records_carry_the_frozen_keys_for_all_verdicts() -> None:
    """The two conditional records, shaped by the bridge's own pure functions.

    The Elm client decodes these four verdicts, and no CPU tick can produce one, so
    the record's SHAPE is tested here rather than through a live seat.
    """

    base = {"kind": "void", "why": "the store answers nothing about the speaker",
            "signals": {"safety": 0.4706, "novelty": 0.4690, "uncertainty": 0.92},
            "goal": None, "grounded": None, "rule": "declined", "residue": 0,
            "text": "who are you?", "canon": False}
    for verdict in ("ok", "reframed", "question", "declined"):
        record = webui.consult_message({**base, "verdict": verdict})
        assert set(record) == CONSULT_KEYS, sorted(record)
        assert record["verdict"] == verdict
        assert isinstance(record["signals"], dict)
        for key, value in record["signals"].items():
            assert isinstance(key, str) and isinstance(value, float), (key, value)
        # A declined reduction has no goal and no grounded form: the schema says
        # str, and "" is the honest spelling (the verdict carries the refusal).
        assert record["goal"] == "" and record["grounded"] == ""
        assert isinstance(record["residue"], int)
        assert isinstance(record["canon"], bool)

    assert webui.consult_message(None) is None

    reply = webui.reply_message({"text": "is self_weights denied at effector",
                                 "reason": None, "mode": "external"})
    assert set(reply) == REPLY_KEYS, sorted(reply)
    assert reply["reason"] == "" and reply["mode"] == "external"
    assert webui.reply_message(None) is None


# --------------------------------------------------------------------------- #
# 2. hearing is Chat.hear, and the crossing is the next aggregate's
# --------------------------------------------------------------------------- #


def test_a_heard_line_crosses_into_the_next_aggregate_with_its_text() -> None:
    """``{"type":"hear"}`` is submitted by the loop, and the crossing says so."""

    async def scenario() -> None:
        with tempfile.TemporaryDirectory(prefix="aion-webui-hear-") as directory:
            chat = _cpu(directory)
            async with _served(chat, tick_s=0.01) as box:
                async with connect(_url(box["port"]), proxy=None) as ws:
                    await _next(ws)                              # session
                    await _until(ws, lambda m: m["type"] == "tick")
                    await ws.send(json.dumps({"type": "hear", "text": HEARD}))
                    message = await _until(
                        ws, lambda m: m["type"] == "tick" and m["crossings"], limit=30)
                    crossing = message["crossings"][0]
                    _assert_tick(message)
                    # THE CROSSING IS THE RELAY'S, at the relay's grain: the id is
                    # ``Chat.hear``'s own, the class is the constructor's, and the
                    # text is the line that was heard (not a re-rendering of it).
                    assert crossing["event_id"].startswith("ext-"), crossing
                    # The class is the relay's enum value, exactly as chat.py
                    # prints it (``admission.cls.value``).
                    assert crossing["cls"] == "EXTERNAL", crossing
                    assert crossing["text"] == HEARD, crossing
                    assert crossing["admitted_tick"] == message["tick"], crossing
                    assert crossing["salience"] > 0.0, crossing
                    assert message["counters"]["heard"] == 1, message["counters"]
                    # AND THE SESSION HEARD EXACTLY ONE LINE: the bridge submits
                    # what the client sent, once.
                    assert chat.heard == 1

    asyncio.run(scenario())


# --------------------------------------------------------------------------- #
# 3. an empty line is Chat.hear's own refusal
# --------------------------------------------------------------------------- #


def test_an_empty_hear_answers_an_error_event_and_submits_nothing() -> None:
    """Whitespace is not an event; the refusal is the session's sentence."""

    async def scenario() -> None:
        with tempfile.TemporaryDirectory(prefix="aion-webui-empty-") as directory:
            chat = _cpu(directory)
            async with _served(chat, tick_s=0.01) as box:
                async with connect(_url(box["port"]), proxy=None) as ws:
                    await _next(ws)                              # session
                    await ws.send(json.dumps({"type": "hear", "text": "   \n\t "}))
                    error = await _until(ws, lambda m: m["type"] == "error", limit=10)
                    assert set(error) == {"type", "message"}, sorted(error)
                    assert isinstance(error["message"], str)
                    assert "empty line is not an event" in error["message"], error
                    # NOTHING WAS SUBMITTED: the session's own counter, and the
                    # relay's record, both say zero.
                    assert chat.heard == 0
                    assert len(chat.world.thalamus.events) == 0
                    aggregate = await _until(ws, lambda m: m["type"] == "tick")
                    assert aggregate["counters"]["heard"] == 0
                    assert aggregate["crossings"] == []

    asyncio.run(scenario())


# --------------------------------------------------------------------------- #
# 4. input is not a gate: the bounded queue, the drop, the stalled peer
# --------------------------------------------------------------------------- #


def test_the_outbound_queue_is_bounded_and_drops_the_oldest_without_awaiting() -> None:
    """The mechanism, measured on ``Client``: drop-oldest, counted, never awaits.

    If ``offer`` ever becomes a coroutine the tick loop could await a browser, so
    its shape is asserted too.
    """

    async def scenario() -> None:
        client = webui.Client(ws=object(), bound=2)
        for number in range(4):
            client.offer({"n": number})
        # FOUR INTO A TWO-SLOT QUEUE: the two oldest went, and each drop is counted.
        assert client.dropped == 2, client.dropped
        queued = [client.queue.get_nowait() for _ in range(client.queue.qsize())]
        assert [message["n"] for message in queued] == [2, 3], queued
        # A returning client gets the NEWEST state, never a queue-full exception.
        client.offer({"n": 4})
        assert client.queue.qsize() == 1
        assert client.dropped == 2, client.dropped

    asyncio.run(scenario())
    assert not inspect.iscoroutinefunction(webui.Client.offer), (
        "Client.offer became awaitable: the tick loop could be held by a browser")


class _Peer:
    """A websocket-shaped peer, above the socket.

    The socket is the one thing faked, because a REAL stalled TCP peer only blocks
    the server's send after megabytes of buffer (MEASURED: a 2 KiB ``SO_RCVBUF``
    client absorbed the whole stream), and a test that needs megabytes of traffic to
    reach the bound would measure the kernel's buffer sizes rather than this
    module's invariant. Everything above the socket is the shipped code:
    ``Bridge.loop``, ``Hub``, ``Client.offer`` and ``Bridge._sender``.
    """

    def __init__(self, *, stalled: bool = False) -> None:
        self.stalled = stalled
        self.sent: list[dict] = []
        self._never = asyncio.Event()

    async def send(self, payload: str) -> None:
        if self.stalled:
            await self._never.wait()      # a peer that cannot accept a byte
        self.sent.append(json.loads(payload))


def test_a_client_that_cannot_accept_data_never_holds_the_loop() -> None:
    """One stalled peer, one reading peer: the ticks arrive, the stall is counted.

    The bound is the whole invariant: the stalled peer's queue overflows (drop
    oldest, counted) while the reading peer receives EVERY tick of a bounded run,
    in order — so a browser that has stopped reading cannot gate the world.
    """

    async def scenario() -> None:
        with tempfile.TemporaryDirectory(prefix="aion-webui-stall-") as directory:
            chat = _cpu(directory)
            ticks = 6
            bridge = webui.Bridge(chat, tier="cpu", ticks=ticks, tick_s=0.0,
                                  queue_bound=1)
            stalled_peer = _Peer(stalled=True)
            reader_peer = _Peer()
            stalled = bridge.hub.add(stalled_peer)
            reader = bridge.hub.add(reader_peer)
            senders = [asyncio.create_task(bridge._sender(client))
                       for client in (stalled, reader)]
            try:
                await asyncio.wait_for(bridge.loop(), 30)
            finally:
                for task in senders:
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await task
                if not chat.closed:
                    chat.close()

            # THE LOOP FINISHED ITS OWN RUN: the stalled peer held nothing.
            assert chat.tick == ticks, chat.tick
            # THE READING PEER SAW EVERY TICK, in order, with no gap.
            assert [message["tick"] for message in reader_peer.sent] == list(range(ticks)), (
                [message["tick"] for message in reader_peer.sent])
            assert reader.dropped == 0, reader.dropped
            # THE STALLED PEER'S QUEUE OVERFLOWED, and the drop is a COUNT rather
            # than a hang: the newest state is what it would get on return.
            assert stalled.dropped > 0, stalled.dropped
            assert stalled.queue.qsize() <= 1, stalled.queue.qsize()

    asyncio.run(scenario())


# --------------------------------------------------------------------------- #
# 5. the built client is served on the same port
# --------------------------------------------------------------------------- #


def test_the_built_client_is_served_on_the_same_port_as_the_stream() -> None:
    """``/`` is index.html, assets carry their type, and traversal is refused."""

    async def scenario() -> None:
        with tempfile.TemporaryDirectory(prefix="aion-webui-static-") as directory:
            root = Path(directory)
            (root / "index.html").write_text(
                "<!doctype html><title>aion</title><script src=\"app.js\"></script>")
            (root / "app.js").write_text("console.log('aion webui')\n")
            chat = _cpu(tempfile.mkdtemp(prefix="aion-webui-state-"))

            def get(path: str):
                url = f"http://127.0.0.1:{box['port']}{path}"
                try:
                    with urllib.request.urlopen(url, timeout=20) as answer:
                        return answer.status, answer.headers.get("Content-Type"), \
                            answer.read()
                except urllib.error.HTTPError as exc:
                    return exc.code, exc.headers.get("Content-Type"), exc.read()

            async with _served(chat, tick_s=0.05, static_dir=root) as box:
                # THE SAME PORT IS ALSO A LIVE WEBSOCKET.
                async with connect(_url(box["port"]), proxy=None) as ws:
                    _assert_session(await _next(ws))
                    status, ctype, body = await asyncio.to_thread(get, "/")
                    assert status == 200, status
                    assert ctype.startswith("text/html"), ctype
                    assert b"<title>aion</title>" in body, body
                    status, ctype, body = await asyncio.to_thread(get, "/app.js")
                    assert status == 200 and b"console.log('aion webui')" in body, body
                    assert "javascript" in ctype, ctype
                    status, _, _ = await asyncio.to_thread(get, "/missing.js")
                    assert status == 404, status
                    # A TRAVERSAL IS REFUSED, plain and percent-encoded.
                    for escape in ("/../server.py", "/%2e%2e/server.py"):
                        status, _, body = await asyncio.to_thread(get, escape)
                        assert status == 403, (escape, status, body)
                    # AND THE STREAM IS STILL THE STREAM after the HTTP traffic.
                    _assert_tick(await _until(ws, lambda m: m["type"] == "tick"))

    asyncio.run(scenario())
