#!/usr/bin/env python3
"""The fork's primitive table vs the Lean whitelist — a checked copy, checked.

`src/aion-agent.scm` (patch 2) carries a copy of `Aion/Guard.lean`'s `whitelist`
because the agent namespace needs the same names as host bindings. A copy can
drift, so this check parses the Lean source and compares it against the LIVE
fork's table (the `primitive-table` op). The gate fails on any difference —
that is the whole reason the copy is allowed to exist (fork_notes.md patch 2).

It also prints which whitelisted names the fork cannot bind (`feed`, the ONE —
measured), because naming one is a runtime `unbound-symbol` refusal, not a
working call: fail closed, but a gap the integrator should see rather than
discover. That list is ASSERTED too, not merely printed: `feed` alone is the
expected gap, so a name that silently loses its binding (or a gap that silently
appears) is a red here rather than a line nobody reads.

Exit codes: 0 = the sets are equal AND the only unbound name is `feed`; 1 = a
difference (a real drift); 2 = a file or the fork is missing.
"""

import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
AION_DIR = os.path.normpath(os.path.join(HERE, "..", ".."))
GUARD_LEAN = os.path.join(AION_DIR, "lean", "Aion", "Guard.lean")

sys.path.insert(0, AION_DIR)

from aion.shenhost.live import ShenFork, ShenForkMissing  # noqa: E402


def lean_whitelist(path):
    """The quoted strings inside `def whitelist : List String := [ ... ]`."""
    with open(path, "r", encoding="utf-8") as handle:
        text = handle.read()
    match = re.search(r"def whitelist\s*:\s*List String\s*:=\s*\[(.*?)\]", text, re.S)
    if not match:
        raise SystemExit(f"check_whitelist: no `def whitelist` block in {path}")
    return re.findall(r'"((?:[^"\\]|\\.)*)"', match.group(1))


def main():
    if not os.path.isfile(GUARD_LEAN):
        print(f"check_whitelist: {GUARD_LEAN} is missing", file=sys.stderr)
        return 2
    lean = lean_whitelist(GUARD_LEAN)
    try:
        with ShenFork() as fork:
            table = fork.primitive_table()
    except ShenForkMissing as exc:
        print(f"check_whitelist: {exc}", file=sys.stderr)
        return 2
    if not table.get("ok"):
        print(f"check_whitelist: the fork did not answer: {table}", file=sys.stderr)
        return 2
    fork_names = list(table.get("names") or [])
    absent = list(table.get("absent") or [])

    lean_set, fork_set = set(lean), set(fork_names)
    print(f"whitelist names in Aion/Guard.lean : {len(lean_set)}")
    print(f"names in the fork's table          : {len(fork_set)}")
    problems = []
    missing = sorted(lean_set - fork_set)
    extra = sorted(fork_set - lean_set)
    if missing:
        problems.append(f"the fork's table is MISSING whitelisted names: {missing}")
    if extra:
        problems.append(f"the fork's table has NON-whitelisted names: {extra}")
    for name in sorted(lean_set & fork_set):
        print(f"  {'absent ' if name in absent else 'bound  '}{name}")
    if absent:
        print("no host binding in shen-scheme (a call is `unbound-symbol:<name>`, "
              "never a working call): " + ", ".join(sorted(absent)))
    expected_absent = {"feed"}
    if set(absent) != expected_absent:
        problems.append(
            f"the fork's unbound names are {sorted(absent)}, expected exactly "
            f"{sorted(expected_absent)} (the one whitelisted name this backend "
            "cannot bind — fork_notes.md §2)")
    if problems:
        for problem in problems:
            print(f"FAIL: {problem}", file=sys.stderr)
        return 1
    print("PASS: the fork's primitive table equals the Lean whitelist "
          f"({len(lean_set)} names, {len(absent)} without a host binding)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
