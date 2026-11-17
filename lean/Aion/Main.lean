import Aion.Guard

/-!
# Aion.Main — `guard-check`, the insertion validator's line protocol

Reads one JSON AST per line on stdin (`klambda_subset.md` §3 grammar, wrapped
as `{"k":"defun","name":…,"fn":…}` or `{"k":"expr","fn":…}`) and writes exactly
one verdict per line:

    {"accept": true,  "reason": "ok"}
    {"accept": false, "reason": "<class>:<detail>"}

EXIT CODES: 0 always for a verdict — a REJECT is the binary doing its job, not
an error, so the shen-scheme hook (and bridge.py) must distinguish them by the
`accept` field alone. A nonzero exit (2) means the PROTOCOL failed: a line that
is not JSON, or JSON that is not a unit of the subset grammar. In that case the
offending line gets one verdict carrying `protocol:` and the process stops,
because a caller that cannot speak the grammar is not a caller whose later
lines mean anything.

stdout is flushed per verdict: the caller is a persistent subprocess reader
(aion/aion/shenhost/bridge.py) and a buffered verdict is a hang.

`AION_GUARD_MODE=normalize` switches the reply from a verdict to the unit
RE-ENCODED through
`Aion.KlAst`'s encoder — that is how the gate checks the grammar's two
directions against each other (`KlAst.lean`'s docstring claims encode/decode are
exact inverses on well-formed input; the fixed-point run is that claim's
measurement, and the verdict of a normalized unit must be the verdict of the
original).
-/

open Lean

namespace Aion

def verdictJson (v : Verdict) : Json :=
  match v with
  | .accept => Json.mkObj [("accept", Json.bool true), ("reason", Json.str "ok")]
  | .reject r => Json.mkObj [("accept", Json.bool false), ("reason", Json.str r)]

def protocolJson (e : String) : Json :=
  Json.mkObj [("accept", Json.bool false), ("reason", Json.str s!"protocol: {e}")]

/-- Strip the line terminator `getLine` keeps (the handle primitive returns the
line INCLUDING `\n`, per Init/System/IO.lean). -/
def chomp (s : String) : String :=
  let s := if s.endsWith "\n" then s.dropEnd 1 |>.copy else s
  if s.endsWith "\r" then s.dropEnd 1 |>.copy else s

/-- The read-check-reply loop. An empty read is EOF. `normalize` replies with
the re-encoded unit instead of a verdict (see the module note). -/
partial def loop (normalize : Bool) (stdin : IO.FS.Stream) (stdout : IO.FS.Stream) : IO Unit := do
  let line ← stdin.getLine
  if line.isEmpty then
    return ()
  else
    match Json.parse (chomp line) with
    | .error e =>
        stdout.putStrLn (Json.compress (protocolJson s!"bad json: {e}"))
        stdout.flush
        IO.Process.exit 2
    | .ok j =>
        match Def.ofJson j with
        | .error e =>
            stdout.putStrLn (Json.compress (protocolJson e))
            stdout.flush
            IO.Process.exit 2
        | .ok d =>
            let reply := if normalize then Def.toJson d else verdictJson (checkDef d)
            stdout.putStrLn (Json.compress reply)
            stdout.flush
            loop normalize stdin stdout

end Aion

/-- `main` at the ROOT namespace: Lean's exe code generator looks the entry
point up by that name, and a namespaced `Aion.main` links silently against
whatever `main` the toolchain's libraries provide (MEASURED: with `main` inside
`namespace Aion`, `guard-check` linked and ran `leanexport` instead). -/
def main : IO Unit := do
  -- Mode from the ENVIRONMENT, not argv: `IO.getArgs` is not in Init's surface
  -- at this toolchain (MEASURED: "Unknown constant `IO.getArgs`"), and an env
  -- var is what the bridge can set per spawn anyway.
  let normalize := (← IO.getEnv "AION_GUARD_MODE") == some "normalize"
  Aion.loop normalize (← IO.getStdin) (← IO.getStdout)
