#!/usr/bin/env python3
"""aion/real/llamacpp/cen_goal_check.py — does the CEN's goal actually SOLVE?

A translation is a string until the engine reads it. This is the other half of
the CEN seat probe: it takes the answer text the model produced, pulls the one
Prolog goal out of it, and asks the REAL axiom core (aion/cen/axioms/axiom_core.pl,
loaded through the same WorkingMemory boot sequence the CPU tier uses) whether
that goal parses and answers.

Three outcomes, and they mean different things:

  parsed + ok     the goal is well-formed Prolog over the core's vocabulary and
                  the engine ANSWERED (bindings, or a ground yes). This is the
                  seat's acceptance: fuzzy prose became a question the immutable
                  core can solve.
  parsed + fail   well-formed, and the guard closed. NOT a broken seat: the core's
                  own comment says a `fail` on guard_reach/2 "is the guard
                  closing, not the query being broken". Recorded, not failed.
  error           the engine could not read it (syntax error, unknown procedure).
                  That is a RED: the CEN emitted something that is not a goal.

The vocabulary check is separate and deliberately not a failure: a goal naming a
predicate the core does not have will fail with `error` anyway, but naming WHICH
invented predicate it was is the difference between "the model is bad at this"
and "the model needs a different prompt".

Exit 0 when a goal was extracted and the engine did not reject it, 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

LANE = Path(__file__).resolve().parents[2]          # .../aion
sys.path.insert(0, str(LANE))

#: Every predicate the immutable core defines. Mirrors axiom_core.pl. Nothing
#: in the tree enforces this subset relation automatically (aion/cen/axioms/
#: conformance_test.py checks the bus vocabulary, not this tuple): the CEN
#: gate's parse-and-solve step is what catches a stale name, at run time.
CORE_VOCAB = ("tag", "restricted", "destination", "sink", "denied", "permitted",
              "implies", "core_tag", "taints", "blocked", "guard_reach")

#: A goal, optionally negated, optionally with a full stop. ONE level of nesting
#: is allowed so a goal that CALLS a builtin (`findall(blocked(X, effector), X)`)
#: reaches the engine and is judged there, instead of being invisible to this
#: reader and reported as "no goal": the engine's own error is a truer statement
#: about the seat than a parser miss.
_GOAL_LINE = re.compile(
    r"^(?:\\\+\s*)?[a-z][A-Za-z0-9_]*\s*(?:\([^()]*(?:\([^()]*\)[^()]*)*\))?\s*\.?$")
_FENCE = re.compile(r"^```[a-zA-Z]*\s*$", re.M)
_FUNCTOR = re.compile(r"([a-z][A-Za-z0-9_]*)\s*\(")
_BARE_ATOM = re.compile(r"^(?:\\\+\s*)?([a-z][A-Za-z0-9_]*)$")
#: A goal at the END of a line with junk in front of it (`all/2 blocked(X, e).`).
#: Anchored at the end on purpose: prose that merely MENTIONS a goal is not one.
#: What may sit in front of a goal on its line: a predicate indicator (`all/2`)
#: or a colon-terminated label (`goal:`). Nothing else -- see extract_goal.
_LABEL = re.compile(r"^(?:[a-z][A-Za-z0-9_]*\s*/\s*[0-9]+|[A-Za-z][A-Za-z0-9_ ]*:)$")
_GOAL_SUFFIX = re.compile(
    r"(?:\\\+\s*)?[a-z][A-Za-z0-9_]*\s*\([^()]*(?:\([^()]*\)[^()]*)*\)\s*\.?\s*$")


def extract_goal(text: str) -> tuple[str | None, int, str]:
    """The one goal in an answer, how many goal-shaped lines, and any junk prefix.

    A single goal is the contract; a model that answers with three goals has
    answered a different question, and the count is what shows it.

    THE JUNK PREFIX IS TOLERATED, AND RECORDED. MEASURED on the live seat: the
    same ask answered ``blocked(X, effector).`` on one sample and
    ``all/2 blocked(Term, effector).`` on another. The trailing goal is
    well-formed Prolog and the engine solves it; the leading fragment is noise a
    client strips. Stripping it silently would hide a real quality signal, so it
    comes back in the third return value and the gate prints it.
    """
    body = _FENCE.sub("", text or "").strip()
    lines = []
    for raw in body.splitlines():
        line = raw.strip().lstrip("-* ").strip()
        if line.startswith("?-"):                      # a query prompt echo
            line = line[2:].strip()
        if line:
            lines.append(line)
    shaped = [line for line in lines if _GOAL_LINE.match(line)]
    if shaped:
        goal = shaped[0].rstrip()
        return (goal[:-1].rstrip() if goal.endswith(".") else goal), len(shaped), ""
    # No clean line: is there a goal-shaped SUFFIX behind a LABEL?
    # Only a label is tolerated -- `all/2 blocked(X, effector).` names the arity
    # and then states the goal, which is one goal. A prefix that is itself goal
    # content (`all_term, term, not guard_reach(...)`) is a CONJUNCTION: taking
    # its last conjunct and calling the sample solved would turn a wrong answer
    # into a green, which is the one thing this reader must not do.
    for line in lines:
        match = _GOAL_SUFFIX.search(line)
        if match:
            prefix = line[:match.start()].strip()
            if not _LABEL.match(prefix):
                return None, 0, ""
            goal = match.group(0).strip()
            return (goal[:-1].rstrip() if goal.endswith(".") else goal), 1, prefix
    return None, 0, ""


def invented_predicates(goal: str) -> list[str]:
    """Predicate names in the goal the core does not define."""
    names = set(_FUNCTOR.findall(goal))
    bare = _BARE_ATOM.match(goal)
    if bare:
        names.add(bare.group(1))
    return sorted(name for name in names if name not in CORE_VOCAB)


def solve(goal: str) -> dict:
    """Ask the real axiom core. Boots exactly as aion.cen.wm.WorkingMemory does."""
    from aion.cen.epoch import EpochBook
    from aion.cen.wm import WorkingMemory
    from aion.prolog import PrologServer

    book = EpochBook(state_dir=tempfile.mkdtemp(prefix="aion-cen-goalcheck-"))
    server = PrologServer()
    wm = WorkingMemory(server, book)
    try:
        wm.start()
        result = server.query(goal)
        return {
            "status": result.status,
            "bindings": dict(result.bindings),
            "inferences": result.inferences,
            "wall_us": result.wall_us,
            "error": result.error,
            "core_predicates": list(wm.core_indicators),
        }
    finally:
        wm.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True,
                    help="a probe JSON written by openai_probe.py")
    ap.add_argument("--label", default="cen-goal")
    args = ap.parse_args()

    record = json.loads(Path(args.json).read_text())
    text = record.get("text") or ""
    goal, count, prefix = extract_goal(text)

    out: dict = {
        "label": args.label,
        "thinking_field": record.get("thinking_field"),
        "answer_chars": len(text),
        "goals_found": count,
        "goal": goal,
        "junk_prefix": prefix or None,
    }
    if goal is None:
        out.update({"parsed": False, "status": "no-goal",
                    "detail": "no goal-shaped line in the answer"})
    else:
        out["invented_predicates"] = invented_predicates(goal)
        out.update(solve(goal))
        out["parsed"] = out.get("status") != "error"
        #: `solved` is the seat's acceptance: the engine ANSWERED the goal.
        out["solved"] = out.get("status") == "ok"
    print(json.dumps(out, indent=2))
    return 0 if out.get("parsed") else 1


if __name__ == "__main__":
    sys.exit(main())
