#!/usr/bin/env python3
"""PROBE: what SWI-Prolog 10.0.2 actually does with tabled answers when a
dynamic predicate they depend on is modified.

This is a measurement, not a test: it prints the semantics and exits 0. The
gate (``aion/scripts/check-memory.sh``) runs it first and tees the output, so
the plan's R5/R7 question is answered by a quoted measurement rather than by a
doc claim — and so the *fallback tier this server ships* can be justified by
what the probe shows rather than by what we hoped.

The questions, in the order the server's design depends on them:
  S0  baseline table for a goal over a dynamic predicate
  S1  after retract + assertz of DIFFERENT content
  S2  after an EXPLICIT abolish_table_subgoals/1 on the queried goal (tier 2)
  S3  after an additive assertz
  S4  after retractall + assertz
  S5  after abolish_all_tables/0 (tier 3)
  N0..N3  the same, through a SECOND tabled predicate (nested tables): is
          tier 2 sound in general, or only when the answer came straight from
          the dynamic predicate?
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPT = r"""
:- dynamic d/1.
:- table q/1.
:- table r/1.

q(X) :- d(X).
r(X) :- q(X).

show(Label, X, Goal) :-
    (   findall(X, Goal, L)
    ->  format("~w ~w~n", [Label, L])
    ;   format("~w <failed>~n", [Label])
    ).

probe :-
    assertz(d(a)),
    show('S0 initial                    q(X)=', X0, q(X0)),
    retract(d(a)), assertz(d(b)),
    show('S1 retract+assert-different   q(X)=', X1, q(X1)),
    abolish_table_subgoals(q(_)),
    show('S2 after abolish_subgoals(q)  q(X)=', X2, q(X2)),
    assertz(d(c)),
    show('S3 additive assertz(d(c))     q(X)=', X3, q(X3)),
    retractall(d(_)), assertz(d(z)),
    show('S4 retractall+assert(d(z))    q(X)=', X4, q(X4)),
    abolish_all_tables,
    show('S5 after abolish_all_tables   q(X)=', X5, q(X5)),

    retractall(d(_)), assertz(d(a)), abolish_all_tables,
    show('N0 nested baseline            r(X)=', Y0, r(Y0)),
    retractall(d(_)), assertz(d(b)),
    abolish_table_subgoals(r(_)),
    show('N1 after abolishing outer r   r(X)=', Y1, r(Y1)),
    abolish_table_subgoals(q(_)),
    show('N2 after also abolishing q    r(X)=', Y2, r(Y2)),
    abolish_all_tables,
    show('N3 after abolish_all_tables   r(X)=', Y3, r(Y3)).
"""


def swipl_version() -> str:
    try:
        out = subprocess.run(["swipl", "--version"], capture_output=True,
                             text=True, timeout=30).stdout.strip()
        return out or "?"
    except (OSError, subprocess.SubprocessError):
        return "?"


def _has(lines: list[str], prefix: str, token: str) -> bool:
    return any(ln.startswith(prefix) and token in ln for ln in lines)


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="swi-probe-") as tmp:
        path = Path(tmp) / "probe.pl"
        path.write_text(SCRIPT)
        proc = subprocess.run(
            ["swipl", "-q", "-f", str(path), "-g", "probe", "-t", "halt"],
            capture_output=True, text=True, timeout=120,
        )
    print("== SWI tabling invalidation probe ==")
    print(f"swipl: {swipl_version()}")
    print(proc.stdout.rstrip())
    if proc.returncode != 0:
        print(f"probe exited {proc.returncode}\n{proc.stderr}", file=sys.stderr)
        return proc.returncode

    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    print("\n-- READING (the server's design rests on these lines) --")
    auto = _has(lines, "S1", "[b]")
    tier2 = _has(lines, "S2", "[b]")
    nested = _has(lines, "N1", "[b]") or _has(lines, "N2", "[b]")
    tier3 = _has(lines, "N3", "[b]")
    print(f"   auto-invalidation on dynamic change: {'YES' if auto else 'NO (stale answer served)'}")
    print(f"   tier 2 (abolish_table_subgoals on the goal), flat case: "
          f"{'suffices' if tier2 else 'does not suffice'}")
    print(f"   tier 2, nested tables: {'suffices' if nested else 'UNSOUND (stale survives)'}")
    print(f"   tier 3 (abolish_all_tables): {'fresh answer' if tier3 else 'FAILED'}")
    return 0 if tier3 else 1


if __name__ == "__main__":
    raise SystemExit(main())
