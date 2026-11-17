"""Persistent SWI-Prolog subprocess speaking JSONL over stdio.

WHY A SUBPROCESS. The plan's D3 settles the reducer as SWI tabling; what it does
not settle is how Python reaches it. ``pyswip`` (ctypes embedding) puts the
engine in this process, so a crashing goal takes the orchestrator with it and a
restart loses the whole working memory with no seam to replay into. A line
protocol has the seam: when swipl dies the server restarts it and replays its
own state log.

WHAT CROSSES. One JSON object per line in, one JSON object per line out. Terms
and goals cross as *strings* and are parsed Prolog-side with
``read_term_from_chars/3``; they are never spliced into Prolog source, so there
is no place for a term to become a directive.

THE INJECTION SURFACE, and what is actually closed (measured in the gate):
  * a directive — a sentence whose top-level operator is ``:-`` at the START —
    is REJECTED on both sides: Python's sentence scanner refuses text matching
    ``^\\s*:-``, and the Prolog side refuses any parsed term of the shape
    ``(:- _)``. A *rule* (``Head :- Body``) is NOT a directive and is allowed,
    because rules are the content: they are parsed as one term and asserted or
    compiled as a clause.
  * full-stop injection — more than one sentence in one payload — is REJECTED
    by a quote- and bracket-aware scanner (``_split_sentences``), so
    ``"asserted(1). retract(p(_))."`` never reaches the parser as two clauses.
  * table declarations are COMPOSED SERVER-SIDE from a validated ``name/arity``
    indicator, never taken from a caller string.
  RESIDUAL RISK, honestly: the scanner is a Python lexer, not a Prolog parser,
  so its idea of a sentence boundary could differ from SWI's on exotic input
  (a ``.`` inside an operator name, a block comment). Every payload is
  additionally parsed by SWI with ``syntax_errors(error)`` and checked for the
  directive shape, so the failure mode of a scanner disagreement is a parse
  error reply, not a directive that runs.

PROOF TRACE (what the spec asks ``query`` to return and what this returns).
A full clause-level derivation would need SWI's debugger API
(``prolog_trace_interception/4``), which is a different unit's risk. What the
CEN actually needs from a trace is the *premise set* the answer rested on — so
that it knows what to retract and what to re-derive — and that is available
exactly: the plan's edge (7)-(9) makes the working set the premise set by
construction (retrieved slots are asserted, solved against, retracted).
``query(goal, trace=True)`` therefore returns ``{goal, premises, inferences,
wall_us}``; it is a provenance trace, not a proof tree, and this is a stated
divergence from the spec's word ``proof_trace``.

INVALIDATION (plan R5/R7, settled by measurement in
``scripts/check-memory.sh``). MEASURED on SWI 10.0.2: modifying a dynamic
predicate does NOT invalidate tables that depend on it — a retracted-and-
replaced clause keeps being served from the table. MEASURED also: the plan's
fallback tier 2 (``abolish_table_subgoals/1`` on the goal) is UNSOUND when
tables nest, because an inner predicate's stale table survives the outer goal's
purge. So this server ships **tier 3**: any mutation (assert/retract/consult)
advances ``mutation_seq``, and the next query calls ``abolish_all_tables/0``
first. Warmth is preserved within a mutation-free window, which is exactly the
window the muscle-memory claim (plan M6) lives in. ``invalidate(goal)`` is kept
as the tier-2 API for callers that know their dependency set; the gate proves it
insufficient alone.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

RUNTIME = r"""
:- use_module(library(http/json)).
:- use_module(library(readutil)).

aion_server_loop :-
    (   read_line_to_string(user_input, Line)
    ->  (   Line == end_of_file
        ->  true
        ;   catch(aion_handle(Line), _, aion_broken_reply),
            flush_output,
            aion_server_loop
        )
    ;   true
    ).

aion_broken_reply :-
    catch(json_write_dict(current_output,
                          _{status:"error", error:"internal_error"}, [width(0)]), _, true),
    nl.

aion_handle(Line) :-
    atom_json_dict(Line, D, [value_string_as(atom)]),
    get_dict(op, D, Op),
    get_dict(req, D, Id),
    (   catch(aion_dispatch(Op, D, R0), E,
              ( aion_err_text(E, Msg),
                R0 = _{status:"error", error:Msg} ))
    ->  true
    ;   R0 = _{status:"error", error:"dispatch_failed"}
    ),
    put_dict(_{req:Id}, R0, Out),
    json_write_dict(current_output, Out, [width(0)]),
    nl.

aion_err_text(E, Msg) :-
    (   catch(message_to_string(E, M), _, fail)
    ->  Msg = M
    ;   aion_term_text(E, Msg)
    ).

aion_term_text(T, S) :-
    (   catch(format(string(S), "~q", [T]), _, fail)
    ->  true
    ;   S = "<unrenderable>"
    ).

%% -- ops -------------------------------------------------------------

aion_dispatch(ping, _, _{status:"ok", pong:true}) :- !.

aion_dispatch(version, _, R) :- !,
    current_prolog_flag(version_data, swi(Ma, Mi, Pa, _)),
    aion_term_text(swi(Ma, Mi, Pa), V),
    R = _{status:"ok", version:V}.

aion_dispatch(consult, D, R) :- !,
    get_dict(clauses, D, Clauses),
    get_dict(dynamic, D, Dyn),
    aion_consult(Clauses, Dyn, N),
    R = _{status:"ok", count:N}.

aion_dispatch(table, D, R) :- !,
    get_dict(indicator, D, Ind),
    aion_parse_indicator(Ind, F, A),
    aion_declare_table(F, A),
    R = _{status:"ok", indicator:Ind}.

aion_dispatch(assertz, D, R) :- !,
    get_dict(term, D, Text),
    aion_parse_term(Text, T),
    assertz(T),
    R = _{status:"ok"}.

aion_dispatch(retract, D, R) :- !,
    get_dict(term, D, Text),
    aion_parse_term(Text, T),
    (   retract(T)
    ->  R = _{status:"ok"}
    ;   R = _{status:"fail"}
    ).

aion_dispatch(query, D, R) :- !,
    get_dict(goal, D, Text),
    aion_parse_goal(Text, Goal, VNames),
    (   catch(aion_solved(Goal, VNames, Solved), E, true)
    ->  (   var(E)
        ->  R = Solved
        ;   aion_err_text(E, Msg),
            R = _{status:"error", error:Msg}
        )
    ;   R = _{status:"fail"}
    ).

aion_solved(Goal, VNames, R) :-
    call_time(once(call(Goal)), Time),
    maplist(aion_binding, VNames, Pairs),
    dict_pairs(Bindings, aion, Pairs),
    aion_time_fields(Time, WallUs, Inferences),
    R = _{status:"ok", bindings:Bindings, wall_us:WallUs, inferences:Inferences}.

aion_dispatch(invalidate, D, R) :- !,
    get_dict(goal, D, Text),
    aion_parse_term(Text, G),
    (   catch(abolish_table_subgoals(G), _, fail)
    ->  R = _{status:"ok"}
    ;   R = _{status:"error", error:"abolish_table_subgoals_failed"}
    ).

aion_dispatch(invalidate_all, _, R) :- !,
    abolish_all_tables,
    R = _{status:"ok"}.

aion_dispatch(_, _, _{status:"error", error:"unknown_op"}).

%% -- helpers ---------------------------------------------------------

aion_parse_term(Text, T) :-
    atom_codes(Text, Codes),
    catch(read_term_from_chars(Codes, T0, [syntax_errors(error)]), E, throw(E)),
    (   T0 = (:- _)
    ->  throw(error(injection_directive, Text))
    ;   T = T0
    ).

aion_parse_goal(Text, Goal, VNames) :-
    atom_codes(Text, Codes),
    catch(read_term_from_chars(Codes, T0,
              [syntax_errors(error), variable_names(VNames)]), E, throw(E)),
    (   T0 = (:- _)
    ->  throw(error(injection_directive, Text))
    ;   T0 = (_ :- _)
    ->  throw(error(injection_rule_as_goal, Text))
    ;   Goal = T0
    ).

aion_parse_indicator(Ind, F, A) :-
    atom_codes(Ind, Codes),
    catch(read_term_from_chars(Codes, T, [syntax_errors(error)]), E, throw(E)),
    (   T = (F0 / A0), atom(F0), integer(A0), A0 >= 0, A0 =< 12
    ->  F = F0, A = A0
    ;   throw(error(bad_indicator, Ind))
    ).

aion_declare_table(F, A) :-
    (   current_predicate(F/A)
    ->  throw(error(table_declaration_too_late, F/A))
    ;   true
    ),
    catch(call(table(F/A)), E, throw(E)).

aion_consult(Clauses, true, N) :- !,
    maplist(aion_parse_term, Clauses, Terms),
    forall(member(T, Terms), assertz(T)),
    length(Terms, N).

aion_consult(Clauses, false, N) :-
    maplist(aion_parse_term, Clauses, Terms),
    forall(member(T, Terms), assertz(T)),
    forall(member(T, Terms),
           ( functor(T, F, A), catch(compile_predicates([F/A]), _, true) )),
    length(Terms, N).

aion_binding(Name = Var, Name-Value) :-
    (   var(Var)
    ->  Value = "_"
    ;   aion_term_text(Var, Value)
    ).

aion_time_fields(Time, WallUs, Inferences) :-
    (   catch(get_dict(wall, Time, W), _, fail)
    ->  WallUs is round(W * 1000000)
    ;   WallUs = 0
    ),
    (   catch(get_dict(inferences, Time, I), _, fail)
    ->  Inferences = I
    ;   Inferences = 0
    ).
"""

_DIRECTIVE_START = re.compile(r"^\s*:-")


class PrologError(RuntimeError):
    """The server could not complete the call (crash, timeout, protocol)."""


class PrologInjection(PrologError):
    """A payload was refused by the injection discipline before it was sent."""


class PrologTimeout(PrologError):
    """swipl did not answer within the deadline."""


def split_sentences(text: str) -> list[str]:
    """Quote- and bracket-aware full-stop split. The one lexer in the discipline."""
    out: list[str] = []
    buf: list[str] = []
    depth = 0
    quote: Optional[str] = None
    i = 0
    while i < len(text):
        ch = text[i]
        if quote:
            buf.append(ch)
            if ch == "\\" and i + 1 < len(text):
                buf.append(text[i + 1])
                i += 2
                continue
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in "'\"":
            quote = ch
            buf.append(ch)
        elif ch == "%":
            while i < len(text) and text[i] != "\n":
                buf.append(text[i])
                i += 1
            continue
        elif ch in "([{":
            depth += 1
            buf.append(ch)
        elif ch in ")]}":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch == "." and depth == 0 and (i + 1 == len(text) or text[i + 1].isspace()):
            sentence = "".join(buf).strip()
            if sentence:
                out.append(sentence)
            buf = []
        else:
            buf.append(ch)
        i += 1
    if quote or depth:
        raise PrologInjection(
            f"unbalanced payload (unclosed {quote or 'bracket'}): {text!r}")
    tail = "".join(buf).strip()
    if tail:
        out.append(tail)
    return out


def has_directive_operator(sentence: str) -> bool:
    """True when ``:-`` appears outside quotes — the top-level operator we refuse."""
    quote: Optional[str] = None
    i = 0
    while i < len(sentence):
        ch = sentence[i]
        if quote:
            if ch == "\\":
                i += 2
                continue
            if ch == quote:
                quote = None
        elif ch in "'\"":
            quote = ch
        elif sentence.startswith(":-", i):
            return True
        i += 1
    return False


def _require_one_sentence(text: str, what: str, *, allow_rule: bool = False) -> str:
    if not isinstance(text, str) or not text.strip():
        raise PrologInjection(f"{what}: empty payload")
    sentences = split_sentences(text)
    if len(sentences) != 1:
        raise PrologInjection(
            f"{what}: refusing {len(sentences)} sentences in one payload "
            f"(full-stop injection): {text!r}")
    sentence = sentences[0]
    if _DIRECTIVE_START.match(sentence):
        raise PrologInjection(f"{what}: refusing a directive payload: {sentence!r}")
    if not allow_rule and has_directive_operator(sentence):
        raise PrologInjection(
            f"{what}: refusing a rule/directive where a goal belongs: {sentence!r}")
    return sentence


@dataclass
class QueryResult:
    status: str                      # "ok" | "fail" | "error"
    bindings: dict[str, str] = field(default_factory=dict)
    error: Optional[str] = None
    wall_us: int = 0
    inferences: int = 0
    invalidated: bool = False        # did this query force a table purge?
    trace: Optional[dict] = None     # provenance trace, when trace=True

    @property
    def ok(self) -> bool:
        return self.status == "ok"


class PrologServer:
    """Owns one swipl process, its state log, and the invalidation counter."""

    def __init__(self, swipl: str = "swipl", *, timeout: float = 60.0):
        self.swipl = swipl
        self.timeout = timeout
        self._proc: Optional[subprocess.Popen] = None
        self._lock = threading.RLock()
        self._req = 0
        self._runtime_path: Optional[Path] = None
        self._tmpdir: Optional[tempfile.TemporaryDirectory] = None
        self._stderr_tail: list[str] = []

        #: ordered log of DB-mutating ops, replayed after a crash
        self._log: list[tuple[str, dict]] = []
        self._mutation_seq = 0
        self._tables_clean_seq = 0

        #: bookkeeping the orchestrator can read without asking Prolog
        self.assertion_epochs: dict[str, int] = {}
        self.stats = {"queries": 0, "restarts": 0, "invalidations": 0,
                      "tier2_invalidations": 0}

    # -- lifecycle -------------------------------------------------------
    def start(self) -> "PrologServer":
        if self._proc is not None and self._proc.poll() is None:
            return self
        self._write_runtime()
        self._spawn()
        return self

    def _write_runtime(self) -> None:
        if self._runtime_path is not None and self._runtime_path.exists():
            return
        self._tmpdir = tempfile.TemporaryDirectory(prefix="aion-prolog-")
        self._runtime_path = Path(self._tmpdir.name) / "aion_runtime.pl"
        self._runtime_path.write_text(RUNTIME)

    def _spawn(self) -> None:
        assert self._runtime_path is not None
        self._proc = subprocess.Popen(
            [self.swipl, "-q", "-f", str(self._runtime_path),
             "-g", "aion_server_loop", "-t", "halt"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, bufsize=1,
            env={**os.environ, "HOME": os.environ.get("HOME", "/tmp")},
        )
        self._stderr_tail = []
        threading.Thread(target=self._drain_stderr, daemon=True).start()

    def _drain_stderr(self) -> None:
        proc = self._proc
        if proc is None or proc.stderr is None:
            return
        for line in proc.stderr:
            self._stderr_tail.append(line.rstrip())
            del self._stderr_tail[:-40]

    def stop(self) -> None:
        with self._lock:
            proc, self._proc = self._proc, None
            if proc is not None:
                try:
                    if proc.poll() is None:
                        proc.stdin and proc.stdin.close()
                        proc.wait(timeout=5)
                except (OSError, subprocess.TimeoutExpired):
                    proc.kill()
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir, self._runtime_path = None, None

    def __enter__(self) -> "PrologServer":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def restart(self) -> None:
        """Kill and respawn, then replay the state log into the fresh engine."""
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                self._proc.kill()
                self._proc.wait(timeout=5)
            self._proc = None
            self.stats["restarts"] += 1
            self._spawn()
            log, self._log = list(self._log), []
            for op, fields in log:
                self._rpc(op, _replay=True, **fields)
            self._mutation_seq += 1     # nothing survives, so nothing may be trusted
            self._tables_clean_seq = -1

    # -- transport -------------------------------------------------------
    def _read_reply(self, req: int) -> dict:
        proc = self._proc
        if proc is None or proc.stdout is None:
            raise PrologError("swipl is not running")
        deadline = time.monotonic() + self.timeout
        while True:
            if proc.poll() is not None:
                raise PrologError(
                    f"swipl exited with {proc.returncode}: "
                    + " | ".join(self._stderr_tail[-3:]))
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise PrologTimeout("swipl did not answer within the deadline")
            line = proc.stdout.readline()
            if line == "":
                raise PrologError("swipl closed stdout")
            line = line.strip()
            if not line:
                continue
            try:
                reply = json.loads(line)
            except json.JSONDecodeError:
                self._stderr_tail.append(f"<stray stdout> {line}")
                del self._stderr_tail[:-40]
                continue
            if isinstance(reply, dict) and reply.get("req") == req:
                return reply

    def _rpc(self, op: str, *, _replay: bool = False, **fields: Any) -> dict:
        """One request/one reply, serialised: the process speaks one line at a time."""
        with self._lock:
            if not self.alive:
                self.restart()
            reply = self._exchange(op, fields, replay=_replay)
            if not _replay and op in ("consult", "assertz", "retract", "table"):
                self._log.append((op, dict(fields)))
                if op in ("consult", "assertz", "retract"):
                    self._mutation_seq += 1
            return reply

    def _exchange(self, op: str, fields: dict, *, replay: bool) -> dict:
        assert self._proc is not None and self._proc.stdin is not None
        try:
            return self._send(self._proc, op, fields)
        except (BrokenPipeError, OSError, PrologError) as exc:
            if replay:
                raise PrologError(f"replay of {op} failed: {exc}") from exc
            # one retry on a fresh engine, with the state log replayed into it
            self.restart()
            assert self._proc is not None
            return self._send(self._proc, op, fields)

    def _send(self, proc: subprocess.Popen, op: str, fields: dict) -> dict:
        self._req += 1
        req = self._req
        payload = json.dumps({"req": req, "op": op, **fields})
        proc.stdin.write(payload + "\n")       # type: ignore[union-attr]
        proc.stdin.flush()                     # type: ignore[union-attr]
        return self._read_reply(req)

    # -- ops -------------------------------------------------------------
    def version(self) -> str:
        return self._rpc("version").get("version", "?")

    def consult(self, clauses: list[str], dynamic: bool = True) -> int:
        checked = [_require_one_sentence(c, "consult clause", allow_rule=True)
                   for c in clauses]
        reply = self._rpc("consult", clauses=checked, dynamic=bool(dynamic))
        self._raise(reply, "consult")
        if dynamic:
            # dynamic clauses are retractable, so they are premises of any answer
            for clause in checked:
                self.assertion_epochs.setdefault(clause, 0)
        return int(reply.get("count", len(checked)))

    def table(self, indicator: str) -> None:
        name, _, arity = indicator.partition("/")
        if not re.fullmatch(r"[a-z][A-Za-z0-9_]*", name or ""):
            raise PrologInjection(f"table: bad predicate name {indicator!r}")
        if arity and not arity.isdigit():
            raise PrologInjection(f"table: bad arity {indicator!r}")
        self._raise(self._rpc("table", indicator=indicator), "table")

    def assertz(self, term: str, epoch: int = 0) -> None:
        sentence = _require_one_sentence(term, "assertz", allow_rule=True)
        self._raise(self._rpc("assertz", term=sentence, epoch=int(epoch)), "assertz")
        self.assertion_epochs[sentence] = int(epoch)

    def retract(self, term: str) -> bool:
        sentence = _require_one_sentence(term, "retract")
        reply = self._rpc("retract", term=sentence)
        self.assertion_epochs.pop(sentence, None)
        if reply.get("status") == "fail":
            return False
        self._raise(reply, "retract")
        return True

    def query(self, goal: str, *, trace: bool = False) -> QueryResult:
        sentence = _require_one_sentence(goal, "query")
        self.stats["queries"] += 1
        invalidated = False
        if self._mutation_seq != self._tables_clean_seq:
            # tier 3: any mutation makes every table suspect (see the module docstring)
            self._raise(self._rpc("invalidate_all"), "invalidate_all")
            self._tables_clean_seq = self._mutation_seq
            self.stats["invalidations"] += 1
            invalidated = True
        reply = self._rpc("query", goal=sentence)
        status = reply.get("status", "error")
        provenance = None
        if trace and status == "ok":
            provenance = {
                "goal": sentence,
                "premises": sorted(self.assertion_epochs),
                "premise_epochs": dict(self.assertion_epochs),
                "inferences": int(reply.get("inferences") or 0),
                "wall_us": int(reply.get("wall_us") or 0),
            }
        return QueryResult(
            trace=provenance,
            status=status,
            bindings=dict(reply.get("bindings") or {}),
            error=reply.get("error"),
            wall_us=int(reply.get("wall_us") or 0),
            inferences=int(reply.get("inferences") or 0),
            invalidated=invalidated,
        )

    def query_raw(self, goal: str) -> QueryResult:
        """Ask the engine with NO invalidation policy applied.

        This is the measurement door: it is how the gate shows what tier 3 adds
        over the engine's own behaviour (and how the tier-2 insufficiency is
        demonstrated), without the policy layer covering for it.
        """
        sentence = _require_one_sentence(goal, "query")
        reply = self._rpc("query", goal=sentence)
        return QueryResult(
            status=reply.get("status", "error"),
            bindings=dict(reply.get("bindings") or {}),
            error=reply.get("error"),
            wall_us=int(reply.get("wall_us") or 0),
            inferences=int(reply.get("inferences") or 0),
            invalidated=False,
        )

    def invalidate(self, goal: str) -> None:
        """Tier 2: abolish only this goal's subgoals. Insufficient alone (see gate)."""
        sentence = _require_one_sentence(goal, "invalidate")
        self._raise(self._rpc("invalidate", goal=sentence), "invalidate")
        self.stats["tier2_invalidations"] += 1

    def invalidate_all(self) -> None:
        self._raise(self._rpc("invalidate_all"), "invalidate_all")
        self._tables_clean_seq = self._mutation_seq

    # -- errors ----------------------------------------------------------
    @staticmethod
    def _raise(reply: dict, op: str) -> None:
        if reply.get("status") == "error":
            raise PrologError(f"{op}: {reply.get('error')}")
