# aion/real/webui — the browser client

The Aion loop, in a browser window. Four panes over one websocket, the same
`World` the terminal chat surface (`real/chat.py`) drives.

```
agent pane          the loop's SPOKEN output — `reply`, session/status/sleep/error
dmn + cen pane      the per-tick stream — gate/goal/proof/residue, crossings,
                    quarantine, voice, act, and every consult BY VERDICT
you                 a textarea that posts {"type":"hear"} (Enter sends,
                    Shift+Enter is a newline)
the visualisation   Elm SVG — DMN / CEN / SN, the consult edge lit by the
                    tick's verdict, the SN switch drawn as a vs S with c
```

The contract is the **frozen event schema** on memory node
`handoff-aion-webui-ctx` obs 3. Every outbound frame is decoded against it in
`elm/src/Main.elm`; a frame that does not decode is surfaced as a decode error,
never silently dropped. The server half (`server.py`, the real feed) is a
different unit; `mock_server.py` here is the dev/demo feed that needs no seats,
no world and no GPU.

## The input ruling, carried to the web

**The user's input pane is a plain Elm textarea, not a terminal.** xterm used as
a keyboard is the "weird hack" class the human ruled out (#1139/#1147), and the
ruling's shape is two windows: what the agent says is its own surface, what the
user says is a different one. So both xterm.js terminals on this page are
**output-only** (`disableStdin: true`), and there is no `<input>` or `<textarea>`
in `index.html` at all — the composer belongs to Elm.

The agent pane shows `reply` and nothing else the loop emits: inner speech and
telemetry stay in the stream pane, where they are visibly the loop's internals.

## Build

```
bash real/webui/build.sh
```

1. **Vendors the three pinned assets** into `static/lib/` — xterm.js 5.5.0,
   xterm.css, @xterm/addon-fit 0.10.0 — each **sha256-checked before it lands**.
   They are fetched only when absent or off-pin, and once fetched they are
   committed, so every later build is offline.
2. **Compiles the Elm client** with the provisioned `elm` 0.19.1
   (`/usr/local/bin/elm`) into `static/elm.js`. `elm.json` is committed and
   `elm init` is never run: it prompts, and a bare init under a pipe writes
   nothing.
3. **Checks the page** is complete (`index.html` + the four assets).

The build is idempotent and needs no network once `static/lib/` is present.

## Run

```
# the real feed — CPU tier, then --live for the four seats
python3 real/webui/server.py                  # binds 127.0.0.1:8300 by default
python3 real/webui/server.py --live
# the bind address is a param: --host 0.0.0.0 exposes it beyond this box
python3 real/webui/server.py --host 0.0.0.0 --port 8300
# the mock feed — fixtures only, no seats, no world (same --host/--port)
python3 real/webui/mock_server.py --port 8300 --tick-s 0.7
# then open http://127.0.0.1:8300/ (or http://<host>:8300/ when bound wider;
# the client connects to window.location.host, so any bind address works)
```

The mock replays a schema-conformant stream — a crossing, a reply, all four
consult verdicts, an SN internal swing, a quarantine, an act refusal, a held
tick, status and sleep — and serves this same `static/` directory. A line you
send is injected into the next tick as a crossing with a reply, so the input pane
is live against it.

## The mock is not the server, on purpose

`mock_server.py` shares no code with `server.py`: a mock that imported the
producer could not expose a producer/client disagreement. Both are held to the
same frozen schema, and `aion/tests/world/test_webui_client.py` checks the
fixtures against it key by key, runs the mock over a real socket (hear → crossing
→ reply, status, sleep, empty-input error, static HTTP), and asserts the build
outputs exist and the page wires the three pieces.

## What the gate does NOT prove

**The rendering.** There is no browser in this container, so the xterm panes and
the Elm SVG are *projection*: they compile, the ports are wired, the assets load
— but nothing here has watched a pixel. That claim needs a browser and is not
this unit's.

## Layout

```
build.sh                 vendor (once) + elm make + page check
mock_server.py           the dev/demo feed (websockets 17.4)
static/index.html        the page + the port glue (socket, terminals)
static/lib/              the three pinned assets (committed)
static/elm.js            the compiled client (committed; build output)
elm/elm.json             the application, packages pinned
elm/src/Main.elm         the whole client: schema decode, panes, SVG
elm/README.md            the module map and the ports
```
