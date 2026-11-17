"""The live shen-scheme fork: boot probe, the agent namespace's door, the host bridge.

THE CONTRACT is the fork's own line protocol: one JSON request per stdin line,
one JSON reply per stdout line, flushed per reply (``aion/shenhost/fork_notes.md``
patch 3; the Scheme side is ``src/aion-bridge.scm`` in the patch series).

WHAT IS LIVE HERE. This module is a CLIENT. It never inspects a definition, never
decides whether one is guarded, and never touches the primitive table: the
validator is the Lean ``guard-check`` binary and the namespace is the fork's
(plan Rev 2 — one implementation of "guarded"). Every method below is one
protocol op and returns the reply as a dict; interpreting a reply is the test's
job, so a surprising verdict shows up as a test failure rather than being
smoothed away inside a helper.

The child is a PERSISTENT process: the same one serves the fixture corpus and
the live defun path, which is what makes a difference between them impossible
(the gate's T5 rides on that).

Paths: everything is overridable, and the defaults are the build artifacts the
gate produces under ``aion/.external`` (gitignored). Nothing here downloads or
builds; ``scripts/check-shen.sh`` owns the bootstrap.
"""

from __future__ import annotations

import json
import os
import select
import subprocess
import sys

__all__ = [
    "ShenFork",
    "ShenForkMissing",
    "ShenForkProtocolError",
    "DEFAULT_EXE",
    "DEFAULT_LIBDIR",
    "DEFAULT_GUARD",
    "PROTOCOL_VERSION",
]

HERE = os.path.dirname(os.path.abspath(__file__))
AION_DIR = os.path.normpath(os.path.join(HERE, "..", ".."))

#: the pinned fork checkout's build artifacts (aion/.external, gitignored)
FORK_DIR = os.environ.get("AION_SHEN_FORK") or os.path.join(
    AION_DIR, ".external", "tizoc-shen-scheme-c9ed732"
)
DEFAULT_EXE = os.path.join(FORK_DIR, "_build", "bin", "shen-scheme")
DEFAULT_LIBDIR = os.path.join(FORK_DIR, "_build", "lib", "shen-scheme")

#: the Lean-compiled validator (the ONE implementation of "guarded")
DEFAULT_GUARD = os.path.normpath(
    os.path.join(HERE, "..", "..", "lean", ".lake", "build", "bin", "guard-check")
)

PROTOCOL_VERSION = 1


class ShenForkMissing(RuntimeError):
    """The fork has not been built (run aion/scripts/check-shen.sh)."""


class ShenForkProtocolError(RuntimeError):
    """The fork answered something that is not a reply, or died."""

    def __init__(self, message, stderr_tail=""):
        super().__init__(message if not stderr_tail else f"{message}: {stderr_tail}")
        self.stderr_tail = stderr_tail


class ShenFork:
    """A live ``shen-scheme aion-bridge`` child plus its request/reply exchange."""

    def __init__(self, exe=None, libdir=None, guard_bin=None, timeout_s=180.0,
                 env=None):
        self.exe = exe or os.environ.get("AION_SHEN_EXE") or DEFAULT_EXE
        self.libdir = libdir or os.environ.get("AION_SHEN_LIBDIR") or DEFAULT_LIBDIR
        self.guard_bin = (
            guard_bin or os.environ.get("AION_GUARD_BIN") or DEFAULT_GUARD
        )
        self.timeout_s = timeout_s
        self.env = dict(env or {})
        self._proc = None
        self._stderr = []

    # -- process lifecycle -------------------------------------------------
    def _spawn(self):
        if not os.path.isfile(self.exe):
            raise ShenForkMissing(
                f"the fork is not built: {self.exe} (run aion/scripts/check-shen.sh)"
            )
        if not os.access(self.exe, os.X_OK):
            raise ShenForkMissing(f"{self.exe} is not executable")
        if not os.path.isfile(self.guard_bin):
            raise ShenForkMissing(
                f"the validator is not built: {self.guard_bin} "
                "(run aion/scripts/check-lean-guard.sh)"
            )
        child_env = {
            **os.environ,
            "AION_GUARD_BIN": self.guard_bin,
            "AION_SHEN_LIBDIR": self.libdir,
            **self.env,
        }
        self._proc = subprocess.Popen(
            [self.exe, "aion-bridge"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=child_env,
        )
        self._stderr = []

    def _drain_stderr(self):
        if self._proc is not None and self._proc.stderr is not None:
            try:
                tail = self._proc.stderr.read()
            except (ValueError, OSError):
                tail = ""
            if tail:
                self._stderr.append(tail)
        return "".join(self._stderr).strip()

    @property
    def pid(self):
        """The child's pid, so a test can inspect its file descriptors.

        Not a protocol op: the fork's fds are the one side effect a line protocol
        cannot report, and the gate's T7 uses them to see a port the door did or
        did not open.
        """
        return self._proc.pid if self._proc is not None else None

    def close(self):
        if self._proc is not None:
            try:
                if self._proc.poll() is None and self._proc.stdin is not None:
                    self._proc.stdin.write('{"op":"exit"}\n')
                    self._proc.stdin.flush()
            except (OSError, ValueError):
                pass
            try:
                if self._proc.stdin is not None:
                    self._proc.stdin.close()
            except (OSError, ValueError):
                pass
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()
            self._proc = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def start(self):
        self._spawn()
        reply = self._request({"op": "boot"})
        if not reply.get("ok"):
            raise ShenForkProtocolError(f"the fork did not boot: {reply}")
        if reply.get("protocol") != PROTOCOL_VERSION:
            raise ShenForkProtocolError(
                f"protocol mismatch: fork says {reply.get('protocol')!r}, "
                f"this client speaks {PROTOCOL_VERSION}"
            )
        return reply

    # -- the exchange ------------------------------------------------------
    def _readline(self):
        fd = self._proc.stdout.fileno()
        ready, _, _ = select.select([fd], [], [], self.timeout_s)
        if not ready:
            raise ShenForkProtocolError(
                f"the fork produced no reply within {self.timeout_s}s"
            )
        line = self._proc.stdout.readline()
        if line == "":
            raise ShenForkProtocolError(
                "the fork closed stdout without a reply", self._drain_stderr()
            )
        return line

    def _request(self, request):
        if self._proc is None:
            self._spawn()
        line = json.dumps(request, separators=(",", ":"))
        try:
            self._proc.stdin.write(line + "\n")
            self._proc.stdin.flush()
            raw = self._readline()
        except (BrokenPipeError, OSError) as exc:
            raise ShenForkProtocolError(
                f"the fork died on {request.get('op')}: {exc}", self._drain_stderr()
            ) from exc
        try:
            reply = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ShenForkProtocolError(
                f"the reply is not JSON: {raw!r}", self._drain_stderr()
            ) from exc
        if not isinstance(reply, dict) or "ok" not in reply:
            raise ShenForkProtocolError(f"the reply is not a reply: {reply!r}")
        return reply

    # -- ops ---------------------------------------------------------------
    def boot(self):
        return self._request({"op": "boot"})

    def agent_defun(self, sexpr):
        """Install an agent definition through the LIVE door (validate, then install)."""
        return self._request({"op": "defun", "sexpr": sexpr})

    def check_unit(self, unit):
        """Send one wire unit (a JSON AST) through the same guard client, no install."""
        return self._request({"op": "defun-json", "unit": unit})

    def call(self, name, args=()):
        """Call an installed agent function (the TEA host's update, or any agent fn)."""
        return self._request({"op": "call", "fn": name, "args": list(args)})

    def agent_eval(self, sexpr):
        """Validate then evaluate an expression in the AGENT namespace."""
        return self._request({"op": "agent-eval", "sexpr": sexpr})

    def host_eval(self, sexpr):
        """Evaluate KLambda in the HOST namespace (Shen's own, full primitives)."""
        return self._request({"op": "host-eval", "sexpr": sexpr})

    def resolve(self, name):
        """What the agent namespace binds for a KL name, and what the env answers."""
        return self._request({"op": "resolve", "name": name})

    def primitive_table(self):
        """The fork's checked copy of the guard's whitelist."""
        return self._request({"op": "primitive-table"})


def _main(argv):
    with ShenFork() as fork:
        boot = fork.boot()
        print(json.dumps({"boot": boot}, indent=2, sort_keys=True))
        print(json.dumps({"primitive-table": fork.primitive_table()},
                         indent=2, sort_keys=True))
        for name in ("+", "cons", "intern", "set", "value", "eval-kl", "load",
                     "get-time", "feed", "number->string"):
            print(json.dumps(fork.resolve(name), sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
