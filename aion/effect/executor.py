"""The effector executor: the ONE host-side interpreter of a Cmd.

WHAT WAS MISSING. The loop already emits Cmd envelopes -- the ``effector``
channel admits exactly ``CEN->EFFECTOR:CMD`` (bus/channels.py:74) and the stub
world publishes one per admitted tick -- and until this module nothing consumed
them. The gap audit's item 5: specified, absent, so NOTHING EXECUTED ANY ACTION.

THE TWO LAYERS, and why both exist. The routing guard already refuses
``{SELF_WEIGHTS, ODE_PARAMS, GUARD_SPEC} -> EFFECTOR`` at the bus
(guard/routing_guard.py), so a restricted payload cannot reach this module. That
closes the *tag* surface; it says nothing about the *shape* of an ordinary CMD.
So the executor keeps a whitelist of exactly three command shapes, parsed
fail-closed: a Cmd it does not recognise is journaled with its reason and never
executed. Closed at both layers is the shen-scheme fork's own pattern -- the
inner check is not trusted alone, the outer check is not specific enough alone.

WHAT IS DELIBERATELY ABSENT. No ``eval``, no ``load``, no dynamic
interpretation, anywhere: the three heads below are the whole vocabulary, and
adding a fourth is a visible edit to one frozenset rather than an accident in a
producer. There is also no *outbound* route: a result goes to the shared
workspace (interface/workspace.py) and is never wrapped in an envelope, because
Cmds stay data and the loop must not be able to read its own act back as an
instruction.

THE WHITELIST, EXACTLY::

    (read-file    "PATH")   the file's text, resolved and prefix-checked inside
                            the workspace root only
    (http-get     "URL")    the response body, only under a CONFIGURED prefix of
                            the allowlist -- which is EMPTY by default, so the
                            transport is unreachable out of the box
    (prolog-query "GOAL")   one READ-ONLY query against the existing engine; the
                            write doors (assert/retract/consult) are not called
                            from here at all

Every argument must be a double-quoted string literal. A bare atom is refused
even where it would parse, because ``(read-file notes.txt)`` and
``(read-file "notes.txt")`` reading the same file is exactly the ambiguity a
fail-closed parser exists to remove.
"""

from __future__ import annotations

import hashlib
import re
import urllib.request
from collections import deque
from urllib.parse import urlsplit
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ..bus.envelope import Envelope, Kind, Node, Quoted, SExprError, parse_sexpr
from ..interface.workspace import ObjType, Workspace
from ..prolog.server import PrologError, has_directive_operator, split_sentences

__all__ = [
    "EffectRefused",
    "Executor",
    "ExecutorConfig",
    "JOURNAL_CAPACITY",
    "Refusal",
    "SHAPES",
]


#: The whitelist. Three heads, and the tuple is the whole vocabulary.
SHAPES: tuple[str, ...] = ("read-file", "http-get", "prolog-query")

#: Functors a ``prolog-query`` goal may not contain, outside quoted atoms.  This
#: is the SECOND layer: the executor only ever calls ``PrologServer.query``, so a
#: write is unreachable even if a name below is missed -- the list exists to
#: refuse the attempt loudly rather than to be the only thing standing in the way.
_WRITE_FUNCTORS: frozenset[str] = frozenset(
    {
        "assert",
        "asserta",
        "assertz",
        "retract",
        "retractall",
        "abolish",
        "abolish_table_subgoals",
        "consult",
        "ensure_loaded",
        "load_files",
        "include",
        "use_module",
        "module",
        "dynamic",
        "discontiguous",
        "multifile",
        "initialization",
        "set_prolog_flag",
        "op",
        "recorda",
        "recordz",
        "recorded",
        "erase",
        "flag",
        "nb_setval",
        "b_setval",
        "halt",
        "read",
        "read_term",
    }
)

#: A fetch that hangs parks the executor, and the bus callback is synchronous, so
#: the transport gets a deadline rather than the caller's patience.
FETCH_TIMEOUT_S = 5.0

#: THE JOURNAL IS A RING, and the count is monotone. A long subscribed run refuses
#: one command per admitted tick (the loop's own ``(emit slot-N)`` shape is not on
#: the whitelist), so an unbounded list would grow the executor's working set in the
#: run's length -- exactly the P33/P34 hole the drain gate exists to close. The ring
#: keeps the NEWEST ``JOURNAL_CAPACITY`` refusals (what a diagnosis reads) and
#: ``Executor.refusals`` counts every one ever made, so nothing is lost that a count
#: carries and nothing grows that the run could grow.
JOURNAL_CAPACITY = 256

_IDENT_START = re.compile(r"[A-Za-z_]")
_IDENT_PART = re.compile(r"[A-Za-z0-9_]")


class EffectRefused(Exception):
    """A command the executor will not run. It is a refusal, not a crash."""


@dataclass(frozen=True)
class Refusal:
    """One journaled refusal: what arrived, and why it did not run."""

    sexpr: str
    reason: str
    envelope_id: str | None = None


@dataclass(frozen=True)
class ExecutorConfig:
    """What the executor is allowed to touch, all of it configuration."""

    #: ``read-file`` resolves inside this root and nowhere else.
    root: Path
    #: ``http-get`` URL prefixes.  EMPTY by default: refuse-all out of the box.
    allowlist: tuple[str, ...] = ()


@dataclass
class Executor:
    """Parses a CMD payload, runs it if it is on the whitelist, journals it."""

    config: ExecutorConfig
    #: The engine a ``prolog-query`` may reach.  ``None`` refuses every query.
    prolog: Any | None = None
    #: The http transport.  ``None`` means the real one, which the allowlist still
    #: has to permit; the gate injects an offline stub and never allowlists a URL
    #: it has not stubbed, so the suite cannot touch the network.
    fetch: Callable[[str], str] | None = None
    #: Where results land.  A fresh empty blackboard when not supplied.
    workspace: Workspace = field(default_factory=Workspace)
    #: The NEWEST refusals, oldest first inside the window: a fixed-capacity ring,
    #: so a long run's memory is flat in the run's length (see JOURNAL_CAPACITY).
    journal: deque[Refusal] = field(
        default_factory=lambda: deque(maxlen=JOURNAL_CAPACITY))
    #: Every refusal ever made, monotone. The ring bounds the memory; this bounds
    #: nothing and loses nothing.
    refusals: int = 0
    executed: int = 0

    def __post_init__(self) -> None:
        self.config = ExecutorConfig(
            root=Path(self.config.root).resolve(),
            allowlist=tuple(self.config.allowlist),
        )

    # -- the doors --------------------------------------------------------- #

    def attach(self, bus: Any) -> Any:
        """Subscribe to the effector channel.  Nothing is published back."""

        return bus.subscribe("effector", self.execute)

    def execute(self, envelope: Envelope) -> Any | None:
        """The bus callback: one CMD envelope in, one workspace object (or None).

        Never raises.  A malformed payload, a refused shape, a transport failure
        and an engine error are all the same kind of event here -- the command
        did not run, the reason is journaled, and the next tick is unaffected.
        """

        envelope_id = getattr(envelope, "id", None)
        sexpr = ""
        try:
            if not isinstance(envelope, Envelope):
                raise EffectRefused(
                    f"not an envelope: {type(envelope).__name__}"
                )
            if envelope.kind is not Kind.CMD:
                raise EffectRefused(
                    f"the executor takes CMD envelopes, got {envelope.kind.value}"
                )
            if envelope.dst is not Node.EFFECTOR:
                raise EffectRefused(
                    f"the executor is the EFFECTOR endpoint, got dst={envelope.dst.value}"
                )
            payload = envelope.payload
            sexpr = getattr(payload, "sexpr", None)
            if not isinstance(sexpr, str):
                raise EffectRefused(
                    f"the CMD payload carries no s-expr text (got {type(payload).__name__})"
                )
            head, arg = parse_command(sexpr)
            body, outcome = self._run(head, arg)
            obj = self.workspace.append(
                ObjType.NOTE,
                body,
                provenance=(
                    f"command={command_id(sexpr)}",
                    f"envelope={envelope.id}",
                    f"producer={envelope.provenance.producer}",
                    f"outcome={outcome}",
                ),
            )
            self.executed += 1
            return obj
        except EffectRefused as exc:
            self._refuse(sexpr, str(exc), envelope_id)
        except Exception as exc:  # noqa: BLE001 - a refusal, never a crash
            self._refuse(sexpr, f"{type(exc).__name__}: {exc}", envelope_id)
        return None

    # -- the three shapes --------------------------------------------------- #

    def _run(self, head: str, arg: str) -> tuple[str, str]:
        if head == "read-file":
            return self._read_file(arg), "executed"
        if head == "http-get":
            return self._http_get(arg), "executed"
        return self._prolog_query(arg), "executed"

    def _read_file(self, arg: str) -> str:
        root = self.config.root
        if not arg or "\x00" in arg:
            raise EffectRefused("read-file: an empty path (or one bearing NUL) is not a path")
        candidate = Path(arg)
        if candidate.is_absolute():
            raise EffectRefused(
                f"read-file: refusing the absolute path {arg!r}; paths are relative "
                f"to the workspace root {root}"
            )
        resolved = (root / candidate).resolve()
        if resolved != root and not resolved.is_relative_to(root):
            # ``resolve()`` has already followed every symlink, so a link that
            # points out of the tree lands here rather than inside it.
            raise EffectRefused(
                f"read-file: {arg!r} resolves to {resolved}, outside the workspace "
                f"root {root}"
            )
        if not resolved.is_file():
            raise EffectRefused(f"read-file: {arg!r} is not a regular file")
        try:
            return resolved.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError) as exc:
            raise EffectRefused(f"read-file: {arg!r} could not be read as UTF-8 text: {exc}")

    def _http_get(self, url: str) -> str:
        allowlist = self.config.allowlist
        if not allowlist:
            raise EffectRefused(
                "http-get: the URL allowlist is empty -- refuse-all is the default, "
                "so the transport is unreachable until a prefix is configured"
            )
        if not url.lower().startswith(("http://", "https://")):
            raise EffectRefused(
                f"http-get: {url!r} is not an http(s) URL; the transport is never "
                f"pointed at a file or an arbitrary scheme"
            )
        path = urlsplit(url).path
        if ".." in path.split("/"):
            # The prefix match is TEXTUAL, so a dot-dot segment would walk out of
            # the allowed subtree while still passing it: "…/fx/../../admin" is
            # under "…/fx" as a string and is not under it as a URL.
            raise EffectRefused(
                f"http-get: {url!r} carries a '..' path segment, which the textual "
                f"prefix match cannot bound"
            )
        if not any(prefix and url.startswith(prefix) for prefix in allowlist):
            raise EffectRefused(
                f"http-get: {url!r} is under no allowlisted prefix ({list(allowlist)})"
            )
        fetch = self.fetch if self.fetch is not None else _urllib_fetch
        try:
            return fetch(url)
        except EffectRefused:
            raise
        except Exception as exc:  # noqa: BLE001 - a transport failure is a refusal
            raise EffectRefused(f"http-get: transport error for {url!r}: {exc}")

    def _prolog_query(self, goal: str) -> str:
        require_read_only(goal)
        if self.prolog is None:
            raise EffectRefused("prolog-query: no engine configured")
        try:
            # ``query`` is the only engine door this module opens: assertz,
            # retract, consult and invalidate are not referenced anywhere here.
            result = self.prolog.query(goal)
        except PrologError as exc:
            raise EffectRefused(f"prolog-query: the engine refused {goal!r}: {exc}")
        bindings = " ".join(f"{k}={v}" for k, v in sorted(result.bindings.items()))
        body = (
            f"prolog-query {goal}: status={result.status} "
            f"inferences={result.inferences} bindings=[{bindings}]"
        )
        if result.error:
            return f"{body} error={result.error}"
        return body

    # -- the journal -------------------------------------------------------- #

    def _refuse(self, sexpr: str, reason: str, envelope_id: str | None) -> None:
        self.journal.append(
            Refusal(sexpr=sexpr, reason=reason, envelope_id=envelope_id)
        )
        self.refusals += 1

    @property
    def refused(self) -> int:
        """Every refusal this executor ever made (monotone; the ring only trims)."""

        return int(self.refusals)

    def reasons(self) -> list[str]:
        """The refusal reasons still in the ring, oldest first -- the readable evidence."""

        return [entry.reason for entry in self.journal]


# --------------------------------------------------------------------------- #
# The parser: fail-closed, and it is the whole whitelist
# --------------------------------------------------------------------------- #


def command_id(sexpr: str) -> str:
    """A stable id for a command SHAPE, distinct from the envelope that carried it."""

    return "cmd-" + hashlib.sha256(sexpr.encode("utf-8")).hexdigest()[:16]


def parse_command(sexpr: str) -> tuple[str, str]:
    """``sexpr`` -> ``(head, arg)`` or :class:`EffectRefused`.

    The reader is ``bus.envelope.parse_sexpr`` -- the bus's own syntax check, not
    a second one -- so this module cannot disagree with the envelope layer about
    what a well-formed s-expr is.  Everything after that read is the whitelist:
    one list of exactly two elements, a plain atom head from :data:`SHAPES`, and
    one double-quoted string argument.
    """

    try:
        parsed = parse_sexpr(sexpr)
    except SExprError as exc:
        raise EffectRefused(f"unparsable command: {exc}") from exc
    if not isinstance(parsed, list):
        raise EffectRefused(f"a command is a list (HEAD ARG), got the atom {parsed!r}")
    if len(parsed) != 2:
        raise EffectRefused(
            f"a command is (HEAD ARG) -- exactly two elements, got {len(parsed)}: {sexpr}"
        )
    head, arg = parsed
    if isinstance(head, Quoted) or not isinstance(head, str):
        raise EffectRefused(f"a command head is a bare atom, got {head!r}")
    if head not in SHAPES:
        raise EffectRefused(
            f"unknown command head {head!r}; the whitelist is exactly {list(SHAPES)}"
        )
    if not isinstance(arg, Quoted):
        raise EffectRefused(
            f"{head}: the argument must be a double-quoted string literal, got {arg!r}"
        )
    return head, str(arg)


# --------------------------------------------------------------------------- #
# The prolog-query shape check
# --------------------------------------------------------------------------- #


def identifiers(sentence: str) -> list[str]:
    """Every identifier outside a quoted atom or a ``%`` comment, in order."""

    found: list[str] = []
    quote: str | None = None
    i, n = 0, len(sentence)
    while i < n:
        ch = sentence[i]
        if quote:
            if ch == "\\":
                i += 2
                continue
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in "'\"":
            quote = ch
            i += 1
            continue
        if ch == "%":
            while i < n and sentence[i] != "\n":
                i += 1
            continue
        if _IDENT_START.match(ch):
            start = i
            while i < n and _IDENT_PART.match(sentence[i]):
                i += 1
            found.append(sentence[start:i])
            continue
        i += 1
    return found


def require_read_only(goal: str) -> str:
    """One sentence, no directive, no write/load functor -- or :class:`EffectRefused`."""

    if not isinstance(goal, str) or not goal.strip():
        raise EffectRefused("prolog-query: an empty goal is not a goal")
    try:
        sentences = split_sentences(goal)
    except PrologError as exc:  # the server's own lexer: unbalanced payload
        raise EffectRefused(f"prolog-query: {exc}")
    if len(sentences) != 1:
        raise EffectRefused(
            f"prolog-query: refusing {len(sentences)} sentences in one goal "
            f"(full-stop injection): {goal}"
        )
    sentence = sentences[0]
    if has_directive_operator(sentence):
        raise EffectRefused(f"prolog-query: refusing a directive in the goal: {sentence}")
    for name in identifiers(sentence):
        if name.lower() in _WRITE_FUNCTORS:
            raise EffectRefused(
                f"prolog-query: read-only -- {name!r} is on the write/load surface "
                f"({len(_WRITE_FUNCTORS)} functors) and is unreachable through this path"
            )
    return sentence


# --------------------------------------------------------------------------- #
# The default transport
# --------------------------------------------------------------------------- #


def _urllib_fetch(url: str) -> str:
    """The real transport. Reachable only when a URL passes the allowlist."""

    with urllib.request.urlopen(url, timeout=FETCH_TIMEOUT_S) as response:  # noqa: S310
        return response.read().decode("utf-8", "replace")
