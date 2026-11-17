"""Persistent-subprocess client for the Lean-compiled klambda insertion guard.

THE CONTRACT THIS SPEAKS is ``klambda_subset.md`` §5 and ``aion/lean/Aion/Main.lean``:
one unit of the klambda subset per stdin line (JSON), exactly one verdict line per
unit (JSON), stdout flushed per verdict, exit 0 for every verdict, exit 2 for a
protocol error.

WHY A PERSISTENT PROCESS. The validator is a Lean binary that the shen-scheme
``defun`` hook calls on the insert path (``fork_notes.md``, patch 1). Spawning it
per definition would pay process start-up on every insert; keeping ONE process
alive pays it once. The failure policy is deliberate and is the guard's, not this
client's:

* a missing binary is a REFUSAL (fail closed) — ``GuardBinaryMissing``;
* a dead process is restarted a bounded number of times, then the unit is
  refused — ``GuardProtocolError``;
* an unparseable verdict line is a refusal — ``GuardProtocolError``;
* a nonzero exit is a protocol error (a malformed unit), not a rejection: a
  rejection is exit 0 with ``accept: false``.

NOT here: any notion of what a unit MEANS. This module never inspects the AST,
never counts parameters, never decides anything. If this file ever grows a rule,
the guard has two implementations and Rev 2 is dead (``klambda_subset.md`` §0).
"""

from __future__ import annotations

import json
import os
import select
import subprocess
import sys

__all__ = [
    "GuardBridge",
    "GuardBinaryMissing",
    "GuardProtocolError",
    "DEFAULT_BINARY",
    "compress_unit",
    "NORMALIZE_ENV",
]

HERE = os.path.dirname(os.path.abspath(__file__))

#: aion/aion/shenhost/ -> aion/lean/.lake/build/bin/guard-check
DEFAULT_BINARY = os.path.normpath(
    os.path.join(HERE, "..", "..", "lean", ".lake", "build", "bin", "guard-check")
)

#: the environment that switches the binary from verdict mode to normalize mode
NORMALIZE_ENV = {"AION_GUARD_MODE": "normalize"}

ACCEPT_KEY = "accept"
REASON_KEY = "reason"


class GuardBinaryMissing(RuntimeError):
    """The validator binary is not there. The caller must refuse the insert."""


class GuardProtocolError(RuntimeError):
    """The validator answered something that is not a verdict, or died."""

    def __init__(self, message, stderr_tail=""):
        super().__init__(message if not stderr_tail else f"{message}: {stderr_tail}")
        self.stderr_tail = stderr_tail


def compress_unit(unit):
    """One unit -> ONE line, whatever the caller's pretty-printing looked like.

    Accepts a dict (the usual case) or a JSON string. The wire format is
    line-delimited, so embedded newlines are a protocol error; ``json.dumps``
    with separators makes the line canonical and compact.
    """
    if isinstance(unit, str):
        unit = json.loads(unit)
    return json.dumps(unit, separators=(",", ":"), sort_keys=True)


class GuardBridge:
    """A live ``guard-check`` process plus the verdict exchange.

    Usage::

        with GuardBridge() as guard:
            verdict = guard.check_unit({"k": "expr", "fn": ...})
            if not verdict["accept"]:
                raise Refused(verdict["reason"])
    """

    def __init__(self, binary=None, timeout_s=60.0, max_restarts=1, env=None):
        self.binary = binary or os.environ.get("AION_GUARD_BIN") or DEFAULT_BINARY
        self.timeout_s = timeout_s
        self.max_restarts = max_restarts
        #: extra environment for the child (the gate uses
        #: ``AION_GUARD_MODE=normalize`` to read the re-encoded unit back)
        self.env = dict(env or {})
        self.restarts = 0
        self._proc = None
        self._stderr = []

    # -- process lifecycle -------------------------------------------------
    def _spawn(self):
        if not os.path.isfile(self.binary):
            raise GuardBinaryMissing(
                f"guard-check not found at {self.binary} "
                "(run aion/scripts/check-lean-guard.sh, or set AION_GUARD_BIN)"
            )
        if not os.access(self.binary, os.X_OK):
            raise GuardBinaryMissing(f"guard-check at {self.binary} is not executable")
        child_env = {**os.environ, **self.env}
        self._proc = subprocess.Popen(
            [self.binary],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=child_env,
        )
        self._stderr = []

    def _ensure(self):
        if self._proc is None or self._proc.poll() is not None:
            self._drain_stderr()
            self._spawn()

    def _drain_stderr(self):
        if self._proc is not None and self._proc.stderr is not None:
            try:
                tail = self._proc.stderr.read()
            except (ValueError, OSError):
                tail = ""
            if tail:
                self._stderr.append(tail)
        return "".join(self._stderr).strip()

    def close(self):
        if self._proc is not None:
            try:
                if self._proc.stdin is not None:
                    self._proc.stdin.close()
            except OSError:
                pass
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()
            self._proc = None

    def __enter__(self):
        self._ensure()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    # -- the exchange ------------------------------------------------------
    def _readline(self, timeout_s):
        fd = self._proc.stdout.fileno()
        ready, _, _ = select.select([fd], [], [], timeout_s)
        if not ready:
            raise GuardProtocolError(
                f"guard-check produced no verdict within {timeout_s}s"
            )
        line = self._proc.stdout.readline()
        if line == "":
            raise GuardProtocolError(
                "guard-check closed stdout without a verdict",
                self._drain_stderr(),
            )
        return line

    def exchange(self, line):
        """Send ONE unit line, return the RAW reply line. Retries after a crash."""
        line = line.rstrip("\n")
        if not line.strip():
            raise GuardProtocolError("refusing to send an empty unit")
        attempts = 0
        while True:
            self._ensure()
            try:
                self._proc.stdin.write(line + "\n")
                self._proc.stdin.flush()
                raw = self._readline(self.timeout_s)
            except (BrokenPipeError, GuardProtocolError, OSError) as exc:
                self._drain_stderr()
                self._proc = None
                if attempts >= self.max_restarts:
                    if isinstance(exc, GuardProtocolError):
                        raise
                    raise GuardProtocolError(
                        f"guard-check died while checking a unit: {exc}",
                        "".join(self._stderr).strip(),
                    ) from exc
                attempts += 1
                self.restarts += 1
                continue
            exit_code = self._proc.poll()
            if exit_code is not None and exit_code != 0:
                raise GuardProtocolError(
                    f"guard-check exited {exit_code} on this unit: {raw.strip()}",
                    self._drain_stderr(),
                )
            return raw.strip()

    def check_line(self, line):
        """Send ONE unit line, return the verdict dict."""
        raw = self.exchange(line)
        try:
            verdict = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise GuardProtocolError(
                f"verdict is not JSON: {raw!r}", self._drain_stderr()
            ) from exc
        if ACCEPT_KEY not in verdict or REASON_KEY not in verdict:
            raise GuardProtocolError(f"verdict is missing keys: {verdict!r}")
        return {ACCEPT_KEY: bool(verdict[ACCEPT_KEY]), REASON_KEY: str(verdict[REASON_KEY])}

    def normalize_line(self, line):
        """Send ONE unit line to a ``AION_GUARD_MODE=normalize`` child and return
        the unit RE-ENCODED through ``Aion.KlAst`` (canonical, one line).

        This is the codec's other direction, reachable only in that mode; using
        it against a verdict-mode child is a protocol error by construction
        (the reply has no ``accept`` key), so the failure is loud.
        """
        raw = self.exchange(line)
        try:
            unit = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise GuardProtocolError(
                f"normalized unit is not JSON: {raw!r}", self._drain_stderr()
            ) from exc
        if ACCEPT_KEY in unit:
            raise GuardProtocolError(
                "the child answered a verdict in normalize mode "
                "(spawned without AION_GUARD_MODE=normalize?)"
            )
        return compress_unit(unit)

    def check_unit(self, unit):
        """Send one unit (dict or JSON string, pretty or not) -> verdict dict."""
        return self.check_line(compress_unit(unit))

    def check_file(self, path):
        """Read a fixture file (JSON, possibly pretty-printed), send it, return the verdict."""
        with open(path, "r", encoding="utf-8") as handle:
            return self.check_unit(handle.read())


def _main(argv):
    import argparse

    parser = argparse.ArgumentParser(
        prog="bridge.py", description="check klambda units with the Lean guard"
    )
    parser.add_argument("paths", nargs="+", help="fixture files (JSON units)")
    parser.add_argument("--binary", default=None, help="path to guard-check")
    parser.add_argument("--timeout", type=float, default=60.0)
    args = parser.parse_args(argv)

    failures = 0
    try:
        with GuardBridge(binary=args.binary, timeout_s=args.timeout) as guard:
            for path in args.paths:
                verdict = guard.check_file(path)
                print(
                    json.dumps(
                        {"file": os.path.basename(path), **verdict},
                        sort_keys=True,
                    )
                )
                if not verdict[ACCEPT_KEY]:
                    failures += 1
    except (GuardBinaryMissing, GuardProtocolError) as exc:
        print(f"bridge: {exc}", file=sys.stderr)
        return 2
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
