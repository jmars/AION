"""Conformance of the hand mirror: the citations are real, and the clauses mean it.

Two jobs, and the gate runs both:

1. CITATION VERIFICATION (rg-based). Every ``% @mirrors <LeanName> at
   <path>:<line>`` tag in ``axiom_core.pl`` must name a file that exists, a line
   that exists, and a line whose text contains the Lean name. A citation that
   goes stale -- dcare renames a theorem, a definition moves -- turns the gate
   RED instead of rotting into a comment nobody checked. dcare is READ-ONLY
   here; this test never writes to it.

2. SEMANTIC SMOKE. A few directed queries whose answers are computed by HAND
   from the meaning of the cited statement (not read off the engine), so a
   clause that compiles but says the wrong thing is caught. Every smoke carries
   the citation it is the semantic half of.

Plus two structural assertions the brief asks for: the core has NO directives
and NO dynamic predicate -- checked by parsing the file AND by asking the engine
after consulting it -- and the core's deny table is the same set as the bus's
routing guard (a mirror that disagrees with the thing it mirrors is worse than
no mirror).

Run: ``PYTHONPATH=/workspace/aion python3 -m aion.cen.axioms.conformance_test``
"""

from __future__ import annotations

import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from aion.prolog import PrologServer

from ..wm import (CORE_TABLES, WM_DYNAMIC, core_predicates, freeze_core,
                  is_dynamic, load_axiom_clauses)

CORE = Path(__file__).resolve().parent / "axiom_core.pl"

#: ``/workspace`` -- the workspace root the citations are relative to.
WORKSPACE = Path(__file__).resolve().parents[4]

_CITATION = re.compile(r"@mirrors\s+(?P<name>\S+)\s+at\s+(?P<path>[^\s:]+):(?P<line>\d+)")


@dataclass(frozen=True)
class Citation:
    lean_name: str
    path: str
    line: int

    @property
    def short(self) -> str:
        return self.lean_name.rsplit(".", 1)[-1]


def citations(text: str | None = None) -> list[Citation]:
    body = CORE.read_text() if text is None else text
    found: list[Citation] = []
    for match in _CITATION.finditer(body):
        found.append(Citation(match.group("name"), match.group("path"),
                              int(match.group("line"))))
    return found


def check_citation(citation: Citation) -> tuple[bool, str]:
    """The cited file:line exists and carries the cited name (via rg)."""
    target = WORKSPACE / citation.path
    if not target.is_file():
        return False, f"cited file missing: {citation.path}"
    result = subprocess.run(
        ["rg", "-n", "--no-heading", "--fixed-strings", citation.short, str(target)],
        capture_output=True, text=True)
    if result.returncode != 0:
        return False, f"rg found no {citation.short!r} in {citation.path}"
    lines = {}
    for raw in result.stdout.splitlines():
        number, _, content = raw.partition(":")
        if number.isdigit():
            lines[int(number)] = content
    if citation.line not in lines:
        return False, (f"{citation.path}:{citation.line} does not carry "
                       f"{citation.short!r} (rg found it at "
                       f"{sorted(lines)[:4]}{'...' if len(lines) > 4 else ''})")
    return True, f"{citation.path}:{citation.line} {citation.short}"


#: (goal, expected status, expected bindings, the citation it is the semantic half of)
SMOKES: tuple[tuple[str, str, dict[str, str], str], ...] = (
    ("denied(self_weights, effector)", "ok", {},
     "ArmedSetup -- the product IS the table"),
    ("denied(derived, effector)", "fail", {},
     "no_vanishing_restricted -- only a restricted tag vanishes"),
    ("permitted(self_weights, render)", "ok", {},
     "archive -- reception without reduction is legal"),
    ("permitted(self_weights, effector)", "fail", {},
     "no_contraction_restricted -- no benign copy opens a route"),
    ("permitted(derived, effector)", "ok", {},
     "unit_at_nil_noweak -- a known destination with no denial"),
    ("permitted(derived, nowhere_at_all)", "fail", {},
     "unit_at_nil_noweak -- an UNKNOWN destination is not admitted"),
    ("implies(alpha, delta)", "ok", {}, "Typed.app -- transitivity, two hops"),
    ("implies(theseus, beta)", "ok", {}, "Typed.app -- three hops"),
    ("implies(delta, alpha)", "fail", {}, "Typed.app -- the arrow is directional"),
    ("taints(cand_core, guard_spec)", "ok", {}, "core_tag -- axiomatic truth"),
    ("taints(cand_derived_a, guard_spec)", "ok", {},
     "guard_inherited -- taint inherited one hop"),
    ("taints(cand_derived_b, guard_spec)", "ok", {},
     "guard_inherited -- taint inherited two hops"),
    ("guard_reach(cand_core, effector)", "fail", {},
     "no_vanishing_armed -- the closure blocks the sink"),
    ("guard_reach(cand_core, render)", "ok", {}, "archive -- held, not reduced"),
    ("guard_reach(cand_derived_b, prolog)", "fail", {},
     "guard_inherited -- an inherited tag still blocks"),
    ("guard_reach(cand_plain, effector)", "ok", {},
     "no_vanishing_restricted -- a non-restricted tag reaches the sink"),
    ("\\+ denied(derived, effector)", "ok", {}, "NAF over the table"),
    ("\\+ denied(self_weights, effector)", "fail", {},
     "NAF closes on a restricted pair"),
)

#: The working-memory round trip at the Prolog level: the core READS tagged/2 and
#: inherits from it, and retracting leaves no trace.
DYNAMIC_SMOKES: tuple[tuple[str, str], ...] = (
    ("guard_reach(smoke_1, klambda_insert)", "fail"),     # ode_params at a sink
    ("taints(smoke_1, ode_params)", "ok"),
)


def build_core_server() -> PrologServer:
    """A fresh engine: tables first, then the core, then the core is frozen."""
    server = PrologServer().start()
    for indicator in WM_DYNAMIC:
        server.query(f"dynamic({indicator})")
    for indicator in CORE_TABLES:
        server.table(indicator)
    clauses = load_axiom_clauses(CORE)
    server.consult(clauses, dynamic=False)
    freeze_core(server, clauses)
    return server


def check_structure(server: PrologServer, clauses: list[str]) -> list[tuple[bool, str]]:
    """No directives, no dynamic predicate -- parsed AND engine-asserted."""
    reports: list[tuple[bool, str]] = []
    text = CORE.read_text()
    directive = [line for line in text.splitlines()
                 if line.lstrip().startswith(":-")]
    reports.append((not directive,
                    f"no directives in the file ({len(directive)} found)"))
    dynamic_words = [line for line in text.splitlines()
                     if re.search(r"\bdynamic\b", line) and not line.lstrip().startswith("%")]
    reports.append((not dynamic_words,
                    f"no dynamic declaration in the file ({len(dynamic_words)} found)"))

    indicators = core_predicates(clauses)
    dynamic_core = [indicator for indicator in indicators if is_dynamic(server, indicator)]
    reports.append((not dynamic_core,
                    f"engine: none of {len(indicators)} core predicates is dynamic "
                    f"({dynamic_core or 'none'})"))

    accepted: list[str] = []
    for indicator in indicators:
        name, arity = indicator.split("/")
        intruder = f"{name}({', '.join(['intruder'] * int(arity))})"
        try:
            server.assertz(intruder, epoch=0)
        except Exception:                      # static: the core refuses the write
            continue
        accepted.append(indicator)
    reports.append((not accepted,
                    f"engine: all {len(indicators)} core predicates REFUSE assertz "
                    f"({accepted or 'none accepted a write'})"))

    reply = server.query(
        "predicate_property(tagged(_, _), number_of_clauses(N))")
    open_clauses = 0 if reply.status != "ok" else int(reply.bindings.get("N", "0"))
    reports.append((open_clauses == 0,
                    f"engine: the working-memory layer starts empty ({open_clauses} clauses)"))
    return reports


def check_mirror(server: PrologServer) -> list[tuple[bool, str]]:
    """The core's deny table IS the bus's routing guard, pair for pair."""
    reports: list[tuple[bool, str]] = []
    from aion.bus.envelope import GuardTag, Node
    from aion.guard.routing_guard import DENY, RESTRICTED_TAGS

    tags = [tag.value.lower() for tag in GuardTag]
    dests = [node.value.lower() for node in Node]

    declared_tags = server.query("findall(T, tag(T), L)")
    declared = set(_atom_list(declared_tags))
    reports.append((declared == set(tags),
                    f"tag vocabulary matches GuardTag ({len(declared)} of {len(tags)})"))

    declared_dests = set(_atom_list(server.query("findall(D, destination(D), L)")))
    reports.append((declared_dests == set(dests),
                    f"destination vocabulary matches Node "
                    f"({len(declared_dests)} of {len(dests)})"))

    restricted = set(_atom_list(server.query("findall(T, restricted(T), L)")))
    reports.append((restricted == {tag.value.lower() for tag in RESTRICTED_TAGS},
                    f"restricted set matches RESTRICTED_TAGS ({sorted(restricted)})"))

    mismatches: list[str] = []
    for tag in tags:
        for dest in dests:
            answer = server.query(f"denied({tag}, {dest})")
            in_prolog = answer.status == "ok"
            in_bus = (GuardTag(tag.upper()), Node(dest.upper())) in DENY
            if in_prolog != in_bus:
                mismatches.append(f"{tag}->{dest}: prolog={in_prolog} bus={in_bus}")
    reports.append((not mismatches,
                    f"deny table identical over {len(tags) * len(dests)} pairs "
                    f"({mismatches[:3] or 'no mismatches'})"))
    return reports


def _atom_list(reply) -> list[str]:
    if reply.status != "ok":
        return []
    body = reply.bindings.get("L", "[]")
    return [part.strip() for part in body.strip("[]").split(",") if part.strip()]


def check_smokes(server: PrologServer) -> list[tuple[bool, str]]:
    reports: list[tuple[bool, str]] = []
    for goal, status, bindings, why in SMOKES:
        reply = server.query(goal)
        ok = reply.status == status and reply.bindings == bindings
        reports.append((ok, f"{goal!r} -> {reply.status} {reply.bindings} "
                            f"[expected {status} {bindings}] -- {why}"))

    server.assertz("tagged(smoke_1, ode_params)", epoch=1)
    try:
        for goal, status in DYNAMIC_SMOKES:
            reply = server.query(goal)
            reports.append((reply.status == status,
                            f"with working memory asserted, {goal!r} -> "
                            f"{reply.status} [expected {status}]"))
    finally:
        server.retract("tagged(smoke_1, ode_params)")
    after = server.query("guard_reach(smoke_1, klambda_insert)")
    reports.append((after.status == "ok",
                    f"after the retract, guard_reach(smoke_1, klambda_insert) -> "
                    f"{after.status} [expected ok] -- the closure left no trace"))
    return reports


def main(argv: list[str] | None = None) -> int:
    failures = 0

    print("== citations (rg by Lean name, exact line) ==")
    found = citations()
    if not found:
        print("FAIL no @mirrors citations in axiom_core.pl")
        return 1
    for citation in found:
        ok, detail = check_citation(citation)
        print(f"[{'ok' if ok else 'FAIL'}] {detail}")
        failures += 0 if ok else 1

    server = build_core_server()
    try:
        clauses = load_axiom_clauses(CORE)
        print("\n== structure (no directives, no dynamic predicate) ==")
        for ok, detail in check_structure(server, clauses):
            print(f"[{'ok' if ok else 'FAIL'}] {detail}")
            failures += 0 if ok else 1

        print("\n== the mirror agrees with the bus ==")
        for ok, detail in check_mirror(server):
            print(f"[{'ok' if ok else 'FAIL'}] {detail}")
            failures += 0 if ok else 1

        print("\n== semantic smokes (hand-computed from the cited meaning) ==")
        for ok, detail in check_smokes(server):
            print(f"[{'ok' if ok else 'FAIL'}] {detail}")
            failures += 0 if ok else 1
    finally:
        server.stop()

    total = len(found)
    print()
    if failures:
        print(f"CONFORMANCE: FAIL ({failures} failed of {total} citations "
              f"+ {len(SMOKES) + len(DYNAMIC_SMOKES) + 1} smokes + 7 structural)")
        return 1
    print(f"CONFORMANCE: PASS ({total} citations verified, "
          f"{len(SMOKES) + len(DYNAMIC_SMOKES) + 1} semantic smokes, "
          f"7 structural checks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
