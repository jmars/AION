# elm/ — the client source

One module, `src/Main.elm`. It is deliberately one file: the client is four panes
and a decoder, and splitting it would put the schema in one file and the renderer
in another for no gain at this size.

## The ports (the only boundary)

| port | direction | payload |
| --- | --- | --- |
| `socketEvent` | JS → Elm | one raw `Json.Decode.Value`, a frame already parsed by the page's glue |
| `socketSend` | Elm → JS | one encoded frame for the socket (`hear`, `status`, `sleep`) |
| `termWrite` | Elm → JS | `{ pane, line, cls }` — one line for `agent` or `stream`, and its kind |

Elm never touches a terminal's DOM and never holds the socket. The page
(`../static/index.html`) owns both: it parses each frame and pushes it into
`socketEvent`, and it maps `termWrite`'s `cls` to an ANSI colour.

## The map

- **the schema** — `Session`, `Crossing`, `Quarantine`, `Voice`, `Reply`,
  `Consult`, `Act`, `Sn`, `Subjects`, `Counters`, `Tick`, and one `eventDecoder`
  that dispatches on `type`. Every key is named explicitly; the wire's `S` and
  `c` arrive as `setpoint` and `cann` because Elm fields are lower-case.
- **the update** — `applyEvent` routes a decoded frame: the agent pane takes
  `reply` and the session/status/sleep/error lines, the stream pane takes the
  tick rendered by `streamLines` (gate line, crossings, quarantine, voice,
  consult, act), and `verdicts` keeps the four consult counts for the viz.
- **the user pane** — `userPane`: a textarea plus send/status/sleep buttons.
  `sendOnEnter` prevents the default on Enter and lets Shift+Enter through, so
  the newline is the browser's own.
- **the visualisation** — `viz`: the triple network in SVG. Node radii grow with
  the working set (`held`) and the consult count; the DMN–CEN edge takes the
  tick's verdict colour (`verdictColour`: ok green, reframed amber, question
  blue, declined red); the CEN–SN edge takes the SN mode's colour; `snSwitch`
  draws `a` on a 0–1 track against the setpoint `S` with the guard `c` as a ring;
  `meters` carries arousal and the own-tail share; `verdictLegend` the counts.

## Adding a field

Add it to the schema node first, then to the record, the decoder and the render.
`aion/tests/world/test_webui_client.py` fails if a schema key is not named in
this file, which is the tripwire against a silently dropped field.
