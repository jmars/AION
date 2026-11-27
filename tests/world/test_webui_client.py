"""The web client at gate grain: the schema holds, the build is real, the feed runs.

WHAT THIS MEASURES. Three things, all of them checkable without a browser:

1. THE CONTRACT. Every frame ``real/webui/mock_server.py`` replays is checked
   against the frozen schema (memory node ``handoff-aion-webui-ctx`` obs 3):
   the required keys are present with the schema's types, in the aggregate tick
   and in every nested object (crossing, quarantine, voice, reply, consult, act,
   sn, subjects, counters). The fixture set must also COVER the schema's
   interesting states — a crossing, a reply, all four consult verdicts, an SN
   internal tick, a question, status and sleep — because a fixture set that never
   exercises a field cannot show the field is decodable.
2. THE BUILD. ``static/elm.js`` (the compiled Elm app), the three sha256-pinned
   assets and ``index.html`` exist and are non-empty; the page wires exactly the
   three pieces it should (xterm.js, the fit addon, elm.js) and its terminals are
   OUTPUT surfaces (``disableStdin: true``) with NO input element in the page —
   the user pane is the Elm textarea, per the ruling.
3. THE FEED RUNS. The mock server is started in-process on an ephemeral port, a
   client connects, receives the session frame and ticks, sends ``hear`` and sees
   its line come back as a crossing, gets ``status``/``sleep`` lines, and gets an
   ``error`` for empty input; the same server serves ``index.html`` over plain
   HTTP.

NOT MEASURED HERE, AND NOT CLAIMED: the RENDERING. There is no browser in this
container, so the xterm panes and the Elm SVG are PROJECTION — they are proven to
compile and to be wired, not proven to draw. That claim needs a real browser and
is not this gate's.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import pathlib
import time
import urllib.request

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]      # aion/
WEBUI = ROOT / "real" / "webui"
STATIC = WEBUI / "static"
ELM_SRC = WEBUI / "elm" / "src" / "Main.elm"


def _load_mock():
    spec = importlib.util.spec_from_file_location(
        "webui_mock_server", WEBUI / "mock_server.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mock = _load_mock()


# --------------------------------------------------------------------------- #
# The frozen schema, as obs 3 spells it (required keys and their types)
# --------------------------------------------------------------------------- #

SESSION_SPEC = {"type": str, "label": str, "level": int, "tier": str, "tick": int}

CROSSING_SPEC = {"event_id": str, "cls": str, "arrival": int,
                 "admitted_tick": int, "salience": float, "arousal": float,
                 "text": str}
QUARANTINE_SPEC = {"id": str, "reason": str}
VOICE_SPEC = {"text": str, "formal": bool}
REPLY_SPEC = {"text": str, "reason": str, "mode": str}
CONSULT_SPEC = {"verdict": str, "kind": str, "why": str, "signals": dict,
                "goal": str, "grounded": str, "rule": str, "residue": int,
                "text": str, "canon": bool}
ACT_SPEC = {"sexpr": str, "reason": str}
SN_SPEC = {"mode": str, "a": float, "S": float, "c": float}
SUBJECTS_SPEC = {"held": int, "admitted": int, "emitted": int, "own_tail": float}
COUNTERS_SPEC = {"consults": int, "reframes": int, "drops": int, "questions": int,
                 "internal_ticks": int, "external_ticks": int, "heard": int}
TICK_SPEC = {"type": str, "tick": int, "gate": str, "goal": str, "proof": str,
             "residue": int, "invariant": str, "inv_delta": str, "arousal": float,
             "crossings": list, "quarantine": list, "voice": list, "reply": object,
             "consult": object, "act": list, "sn": dict, "subjects": object,
             "counters": dict}
STATUS_SPEC = {"type": str, "lines": list}
SLEEP_SPEC = {"type": str, "lines": list}
ERROR_SPEC = {"type": str, "message": str}

VERDICTS = {"ok", "reframed", "question", "declined"}


def _kind(value) -> str:
    if isinstance(value, bool):
        return "bool"
    return {str: "str", int: "int", float: "float", list: "list",
            dict: "dict", type(None): "null"}.get(type(value), type(value).__name__)


def _matches(value, expected) -> bool:
    if expected is float:
        # JSON numbers: the schema says float and an int literal is still a number.
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected is object:
        return True
    return isinstance(value, expected) and not (expected is int and isinstance(value, bool))


def check(spec: dict, payload: dict, where: str) -> None:
    """The required keys are present and typed; extra keys are allowed (a decoder
    contract: the client ignores what it does not know, so a superset is compatible)."""

    missing = [key for key in spec if key not in payload]
    assert not missing, f"{where}: missing required key(s) {missing}"
    for key, expected in spec.items():
        value = payload[key]
        assert _matches(value, expected), (
            f"{where}.{key}: want {_kind(expected) if expected is not object else 'any'}, "
            f"got {_kind(value)} ({value!r})")


def check_tick(payload: dict, where: str) -> None:
    check(TICK_SPEC, payload, where)
    for index, crossing in enumerate(payload["crossings"]):
        check(CROSSING_SPEC, crossing, f"{where}.crossings[{index}]")
    for index, held in enumerate(payload["quarantine"]):
        check(QUARANTINE_SPEC, held, f"{where}.quarantine[{index}]")
    for index, voice in enumerate(payload["voice"]):
        check(VOICE_SPEC, voice, f"{where}.voice[{index}]")
    for index, act in enumerate(payload["act"]):
        check(ACT_SPEC, act, f"{where}.act[{index}]")
    if payload["reply"] is not None:
        check(REPLY_SPEC, payload["reply"], f"{where}.reply")
    if payload["consult"] is not None:
        check(CONSULT_SPEC, payload["consult"], f"{where}.consult")
        assert payload["consult"]["verdict"] in VERDICTS, (
            f"{where}.consult.verdict: {payload['consult']['verdict']!r} is not one of "
            f"{sorted(VERDICTS)}")
        for name, value in payload["consult"]["signals"].items():
            assert isinstance(value, (int, float)) and not isinstance(value, bool), (
                f"{where}.consult.signals.{name}: want float, got {_kind(value)}")
    check(SN_SPEC, payload["sn"], f"{where}.sn")
    assert payload["sn"]["mode"] in ("internal", "external"), (
        f"{where}.sn.mode: {payload['sn']['mode']!r}")
    if payload["subjects"] is not None:
        check(SUBJECTS_SPEC, payload["subjects"], f"{where}.subjects")
    check(COUNTERS_SPEC, payload["counters"], f"{where}.counters")


def dispatch(payload: dict, where: str) -> None:
    kind = payload.get("type")
    if kind == "session":
        check(SESSION_SPEC, payload, where)
    elif kind == "tick":
        check_tick(payload, where)
    elif kind == "status":
        check(STATUS_SPEC, payload, where)
    elif kind == "sleep":
        check(SLEEP_SPEC, payload, where)
    elif kind == "error":
        check(ERROR_SPEC, payload, where)
    else:
        pytest.fail(f"{where}: {kind!r} is not a schema event type")


# --------------------------------------------------------------------------- #
# 1. The contract
# --------------------------------------------------------------------------- #


def test_every_fixture_conforms_to_the_frozen_schema():
    assert mock.FIXTURES, "the mock replays nothing"
    for index, payload in enumerate(mock.FIXTURES):
        dispatch(payload, f"FIXTURES[{index}]")
    dispatch(mock.ERROR_FIXTURE, "ERROR_FIXTURE")


def test_the_fixtures_cover_every_state_the_schema_names():
    ticks = [payload for payload in mock.FIXTURES if payload["type"] == "tick"]
    assert ticks, "no tick fixture"

    verdicts = {tick["consult"]["verdict"] for tick in ticks if tick["consult"]}
    assert verdicts == VERDICTS, (
        f"the fixture set must exercise all four consult verdicts; has {sorted(verdicts)}")
    assert any(tick["crossings"] for tick in ticks), "no crossing fixture"
    assert any(tick["reply"] for tick in ticks), "no reply fixture"
    assert any(tick["sn"]["mode"] == "internal" for tick in ticks), "no SN internal fixture"
    assert any(tick["quarantine"] for tick in ticks), "no quarantine fixture"
    assert any(tick["act"] for tick in ticks), "no act fixture"
    assert any(tick["subjects"] is None for tick in ticks) or any(
        tick["subjects"] for tick in ticks), "no subjects fixture"
    kinds = {payload["type"] for payload in mock.FIXTURES}
    assert {"session", "tick", "status", "sleep"} <= kinds, (
        f"the replay must carry every outbound type; has {sorted(kinds)}")


def test_the_client_decoder_names_every_schema_key():
    """A key the Elm decoder never names is a field the UI silently drops."""

    source = ELM_SRC.read_text(encoding="utf-8")
    required = (
        list(TICK_SPEC) + list(CROSSING_SPEC) + list(QUARANTINE_SPEC)
        + list(VOICE_SPEC) + list(REPLY_SPEC) + list(CONSULT_SPEC)
        + list(ACT_SPEC) + list(SN_SPEC) + list(SUBJECTS_SPEC)
        + list(COUNTERS_SPEC) + list(SESSION_SPEC) + list(STATUS_SPEC)
        + list(SLEEP_SPEC) + list(ERROR_SPEC)
    )
    # "type" is the envelope's discriminator, read as D.field "type"; every other
    # key must appear as a field decoder or an encoder key.
    for key in sorted(set(required) - {"type", "lines"}):
        assert f'"{key}"' in source, (
            f"Main.elm never names the schema key {key!r}: the decoder is incomplete")
    assert '"lines"' in source, "Main.elm does not decode the status/sleep lines"


# --------------------------------------------------------------------------- #
# 2. The build
# --------------------------------------------------------------------------- #


def test_the_build_outputs_exist_and_are_not_empty():
    expected = {
        "elm.js": b"Main",
        "index.html": b"elm.js",
        "lib/xterm.js": b"Terminal",
        "lib/xterm.css": b".xterm",
        "lib/addon-fit.js": b"FitAddon",
    }
    for relative, marker in expected.items():
        path = STATIC / relative
        assert path.is_file(), f"static/{relative} is missing — run real/webui/build.sh"
        body = path.read_bytes()
        assert body, f"static/{relative} is empty"
        assert marker in body, f"static/{relative} does not look like itself (no {marker!r})"


def test_the_page_wires_the_three_pieces_and_no_input_terminal():
    page = (STATIC / "index.html").read_text(encoding="utf-8")
    for asset in ("lib/xterm.js", "lib/addon-fit.js", "elm.js", "lib/xterm.css"):
        assert asset in page, f"index.html does not load {asset}"
    assert '"/ws"' in page or "/ws" in page, "index.html does not open the /ws socket"
    assert "Elm.Main.init" in page, "index.html does not embed the Elm app"
    # THE RULING: both terminals are output surfaces, and the page has no input
    # element — the user's input is the Elm textarea (xterm-as-keyboard is the
    # "weird hack" class the human ruled out).
    assert "disableStdin: true" in page, (
        "the terminals are not declared output surfaces (disableStdin)")
    for terminal in ("term-agent", "term-stream"):
        assert f'makeTerm(document.getElementById("{terminal}"))' in page, (
            f"{terminal} is not built by the one output-only makeTerm")
    assert "<textarea" not in page.lower(), (
        "index.html carries its own textarea: the input pane must be Elm's")
    assert "<input" not in page.lower(), "index.html carries an input element"


# --------------------------------------------------------------------------- #
# 3. The feed runs
# --------------------------------------------------------------------------- #


def _http_get(port: int, path: str) -> tuple[int, bytes, str]:
    url = f"http://127.0.0.1:{port}{path}"
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            return response.status, response.read(), response.headers.get("Content-Type", "")
    except urllib.error.HTTPError as error:  # 404/403 are answers, not failures
        return error.code, error.read(), error.headers.get("Content-Type", "")


def test_the_mock_serves_the_page_and_the_socket():
    asyncio.run(_roundtrip())


async def _roundtrip() -> None:
    import websockets

    server = await mock.serve(host="127.0.0.1", port=0, tick_s=0.02)
    port = server.sockets[0].getsockname()[1]
    try:
        status, body, content_type = await asyncio.to_thread(_http_get, port, "/")
        assert status == 200, f"GET / -> {status}"
        assert b"elm.js" in body, "GET / did not serve index.html"
        assert "text/html" in content_type, f"GET / content-type {content_type!r}"

        status, _, _ = await asyncio.to_thread(_http_get, port, "/lib/xterm.js")
        assert status == 200, f"GET /lib/xterm.js -> {status}"
        status, _, _ = await asyncio.to_thread(_http_get, port, "/no-such-file")
        assert status == 404, f"GET /no-such-file -> {status}"

        async with websockets.connect(f"ws://127.0.0.1:{port}/ws") as socket:
            first = json.loads(await asyncio.wait_for(socket.recv(), 5))
            assert first["type"] == "session", f"first frame is {first['type']!r}"
            check(SESSION_SPEC, first, "live session")

            await socket.send(json.dumps({"type": "hear", "text": "hello?"}))
            crossing_tick = await _await_frame(
                socket, lambda frame: frame["type"] == "tick" and any(
                    crossing["text"] == "hello?" for crossing in frame["crossings"]))
            check_tick(crossing_tick, "live crossing tick")
            assert crossing_tick["reply"] is not None, (
                "the heard line came back without a reply on the same tick")

            await socket.send(json.dumps({"type": "status"}))
            status_frame = await _await_frame(
                socket, lambda frame: frame["type"] == "status")
            assert status_frame["lines"], "status answered with no lines"

            await socket.send(json.dumps({"type": "sleep"}))
            sleep_frame = await _await_frame(
                socket, lambda frame: frame["type"] == "sleep")
            assert sleep_frame["lines"], "sleep answered with no lines"

            await socket.send(json.dumps({"type": "hear", "text": "   "}))
            error_frame = await _await_frame(
                socket, lambda frame: frame["type"] == "error")
            assert "empty" in error_frame["message"], (
                f"empty hear answered {error_frame['message']!r}")
    finally:
        server.close()
        await server.wait_closed()


async def _await_frame(socket, predicate, timeout_s: float = 5.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        frame = json.loads(await asyncio.wait_for(socket.recv(), timeout_s))
        if predicate(frame):
            return frame
    raise AssertionError("the expected frame never arrived")
