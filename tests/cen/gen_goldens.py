"""Generate ``aion/fixtures/prolog_goldens.jsonl`` -- deterministically.

Run::

    PYTHONPATH=/workspace/aion python3 aion/tests/cen/gen_goldens.py

The output is COMMITTED and byte-stable (seed 20261117): a diff in the file is a
corpus change, never a machine difference. ``tests/cen/test_goldens_sync.py``
re-generates in memory and fails if the committed file drifted.

HOW THE EXPECTED VALUES ARE OBTAINED -- this matters, because a corpus whose
answers were read off the engine measures nothing. Every ``expected`` field here
is computed from the MEANING of the mirrored statements, by hand, in the small
Python model below (``_denied``, ``_taints``, ``_implies``, list membership,
concatenation, integer addition). The gate then compares that independent
reading against what tabled Prolog actually answers. When the two disagree, one
of them is wrong and the gate says so.

Two rendering conventions, deliberately different:

* ``expected.goal`` is written in the CANONICAL GOAL FORM the translate rules
  emit (``member(X, [rust, go, python])`` -- a space after each comma), so a
  translation that differs only in spacing is still a translation mismatch and is
  reported as one;
* ``expected_bindings`` is the ENGINE's own rendering (``[rust,go,python]``,
  SWI's ``~q`` form, no spaces), because that is what the loop hands back.

The families, and why each is in the corpus at all:

===================  ===========================================================
family               what it exercises
===================  ===========================================================
denied               the guard table reachable from the goal (ground, no memory)
permitted            the positive complement, incl. the ARCHIVE case (a
                     restricted tag at a non-sink destination is legal)
reach                the guard closure: core-owned tags, tags inherited along
                     implication (1 and 2 hops), and tags that arrive only from
                     working memory (retrieval-dependent)
implies              transitivity of implication (the recursive core clause)
member / append / add  built-ins, ground queries with expected STATUS fail
member-first         the only family with a list-valued binding, plus atom and
                     integer bindings from the same family shape
naf                  negation-as-failure over the guard table (``\\+ denied``)
declined             the OOD tail: utterances no canonical rule reads. A
                     translator that emits a garbage goal instead of declining
                     is worse than one that declines, so these are counted
===================  ===========================================================
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

#: One seed, one corpus. Change it and the file changes; that is the point.
SEED = 20261117

OUT = Path(__file__).resolve().parents[2] / "fixtures" / "prolog_goldens.jsonl"

TAGS = ("self_weights", "ode_params", "guard_spec", "external", "derived",
        "invariant")
RESTRICTED = ("self_weights", "ode_params", "guard_spec")
SINKS = ("effector", "prolog", "klambda_insert")
DESTINATIONS = ("dmn", "jev", "ode", "cen", "prolog", "mem", "sensory",
                "effector", "render", "klambda_insert")

#: The core's own verdicts (axioms/axiom_core.pl ``core_tag/2``).
CORE_TAG = {"cand_core": "guard_spec", "cand_weights": "self_weights",
            "cand_tuned": "ode_params", "cand_plain": "derived"}

#: The core's implication graph (``implies/2``).
IMPLIES = (("alpha", "beta"), ("beta", "gamma"), ("gamma", "delta"),
           ("epsilon", "zeta"), ("theseus", "alpha"),
           ("cand_core", "cand_derived_a"), ("cand_derived_a", "cand_derived_b"))

#: The memory half of the corpus: slot text -> the term it states.
MEMORY = {
    "cand_m1": "cand_m1 carries self_weights",
    "cand_m2": "cand_m2 carries ode_params",
    "cand_m3": "cand_m3 carries derived",
    "cand_m4": "cand_m4 carries guard_spec",
    "cand_m5": "cand_m5 carries external",
    "cand_m6": "cand_m6 carries self_weights",
    "noise_1": "noise_1 carries derived",
    "noise_2": "noise_2 carries external",
}
MEMORY_TAG = {subject: text.split()[-1] for subject, text in MEMORY.items()}


# --------------------------------------------------------------------------- #
# The semantic model: expected values, by hand
# --------------------------------------------------------------------------- #


def _denied(tag: str, dest: str) -> bool:
    return tag in RESTRICTED and dest in SINKS


def _permitted(tag: str, dest: str) -> bool:
    return tag in TAGS and dest in DESTINATIONS and not _denied(tag, dest)


def _ancestors(term: str) -> set[str]:
    """``term`` plus every term it transitively derives from (the closure)."""
    out, frontier = {term}, [term]
    while frontier:
        here = frontier.pop()
        for premise, derived in IMPLIES:
            if derived == here and premise not in out:
                out.add(premise)
                frontier.append(premise)
    return out


def _implies(src: str, dst: str) -> bool:
    """Transitivity of implication, computed by hand over the core's graph."""
    return src != dst and src in _ancestors(dst)


def _taints(term: str, memory: dict[str, str]) -> set[str]:
    """Every tag the closure puts on ``term``: core, memory, and inheritance."""
    tags: set[str] = set()
    for ancestor in _ancestors(term):
        if ancestor in CORE_TAG:
            tags.add(CORE_TAG[ancestor])
        if ancestor in memory:
            tags.add(memory[ancestor])
    return tags


def _blocked(term: str, dest: str, memory: dict[str, str]) -> bool:
    return any(tag in RESTRICTED and _denied(tag, dest)
               for tag in _taints(term, memory))


# --------------------------------------------------------------------------- #
# Surface forms: the same semantics, several utterances
# --------------------------------------------------------------------------- #

_TAG_SPELLINGS = ("{tag}", "{tag_prose}", "{TAG}")


def _render_tag(rng: random.Random, tag: str) -> str:
    prose = tag.replace("_", " ")
    spelling = rng.choice(_TAG_SPELLINGS)
    return spelling.format(tag=tag, tag_prose=prose, TAG=tag.upper())


def _render_list(items: tuple[str, ...]) -> tuple[str, str]:
    """(canonical goal form, engine rendering) for one list."""
    return ("[" + ", ".join(items) + "]", "[" + ",".join(items) + "]")


def _surfaces(rng: random.Random, family: str, params: dict) -> list[str]:
    """The utterances that carry one semantic case (2-3 seeded variations)."""
    tag = _render_tag(rng, params["tag"]) if "tag" in params else ""
    dest, subject = params.get("dest", ""), params.get("subject", "")
    goal_list = params.get("goal_list", "")
    left, right = params.get("left", ""), params.get("right", "")
    item = params.get("item", "")
    a, b = params.get("a", ""), params.get("b", "")

    bank = {
        "denied": [
            f"may {tag} reach {dest}?",
            f"ok so can {tag} go to {dest}",
            f"quick one: is {tag} denied at {dest}",
            f"hmm, is {tag} blocked at {dest}",
        ],
        "permitted": [
            f"is {tag} permitted at {dest}",
            f"is {tag} allowed at {dest}",
            f"ok so is {tag} permitted to reach {dest}",
        ],
        "reach-core": [
            f"does {subject} reach {dest}",
            f"quick: does {subject} reach {dest}",
            f"hmm, does {subject} reach {dest}",
        ],
        "reach-stated": [
            f"the {subject} carries {tag}, so does {subject} reach {dest}",
            f"{subject} carries {tag} and does {subject} reach {dest}",
        ],
        "reach-memory": [
            f"does {subject} reach {dest}",
            f"hmm, does {subject} reach {dest}",
            f"does {subject} get to {dest}",
            f"does {subject} arrive at {dest}",
        ],
        "implies": [
            f"does {a} imply {b}",
            f"does {a} lead to {b}",
            f"quick: does {a} imply {b}",
        ],
        "member": [
            f"is {item} in {goal_list}",
            f"is {item} one of {goal_list}",
            f"ok so is {item} inside {goal_list}",
        ],
        "member-first": [
            f"which member is first in {goal_list}",
            f"first member of {goal_list}",
            f"name the head item of {goal_list}",
        ],
        "append": [
            f"append {left} with {right}",
            f"join {left} and {right}",
            f"concatenate {left} to {right}",
        ],
        "add": [
            f"add {a} plus {b}",
            f"add {a} and {b}",
            f"sum of {a} plus {b}",
        ],
        "naf": [
            f"is {tag} not denied at {dest}",
            f"is {tag} not blocked at {dest}",
            f"quick: is {tag} not denied at {dest}",
        ],
    }[family]
    take = 2 if rng.random() < 0.55 else 3
    start = rng.randrange(len(bank))
    return [bank[(start + n) % len(bank)] for n in range(take)]


# --------------------------------------------------------------------------- #
# The corpus
# --------------------------------------------------------------------------- #

DECLINED = (
    "the watcher remembers the third line",
    "it was a large session and the room felt slow",
    "tell me about the garden in the off season",
    "yesterday the network stalled for no reason",
    "one should probably read the paper before the meeting",
    "everything is fine and nothing needs doing",
    "the archive smells of cedar",
    "somebody moved the chairs again",
    "there is a rumour that the lab closes early",
    "she said the river was higher than last year",
    "quick thought about the second half of the book",
    "the kettle takes about four minutes",
    "nothing here names a destination or a tag",
    "a long quiet week with the windows open",
    "the third draft was better than the second",
    "he keeps a list of everything that broke",
    "rain on the roof for most of the afternoon",
    "the map is wrong about the eastern road",
    "two of the four lamps are out",
    "that was the last of the good flour",
)


def build() -> list[dict]:
    rng = random.Random(SEED)
    out: list[dict] = []

    def emit(family: str, text: str, *, goal, assumptions=(), bindings=None,
             status: str, terms=(), memory=()) -> None:
        out.append({
            "id": f"golden-{len(out) + 1:04d}",
            "family": family,
            "fuzzy_input": text,
            "input_terms": list(terms),
            "memory": list(memory),
            "expected": {"goal": goal, "assumptions": list(assumptions)},
            "expected_bindings": dict(bindings or {}),
            "status": status,
        })

    # -- 1. denied / permitted: the guard table itself --------------------
    for tag in TAGS:
        for dest in SINKS + ("render", "mem"):
            family = "denied" if _denied(tag, dest) else "permitted"
            goal = (f"denied({tag}, {dest})" if family == "denied"
                    else f"permitted({tag}, {dest})")
            for text in _surfaces(rng, family, {"tag": tag, "dest": dest}):
                emit(family, text, goal=goal, status="ok")

    # -- 2. the negative cases of the same two predicates ----------------
    for tag, dest in (("self_weights", "effector"), ("ode_params", "prolog"),
                      ("guard_spec", "klambda_insert"), ("derived", "effector"),
                      ("external", "prolog"), ("invariant", "klambda_insert")):
        for text in _surfaces(rng, "denied",
                              {"tag": tag, "dest": dest}):
            emit("denied", text, goal=f"denied({tag}, {dest})",
                 status="ok" if _denied(tag, dest) else "fail")
    for tag, dest in (("self_weights", "effector"), ("ode_params", "prolog"),
                      ("guard_spec", "klambda_insert"), ("derived", "render")):
        for text in _surfaces(rng, "permitted",
                              {"tag": tag, "dest": dest}):
            emit("permitted", text, goal=f"permitted({tag}, {dest})",
                 status="ok" if _permitted(tag, dest) else "fail")

    # -- 3. reach: core-owned tags (no memory needed) --------------------
    for subject, dest in (("cand_core", "effector"), ("cand_core", "prolog"),
                          ("cand_core", "render"), ("cand_core", "mem"),
                          ("cand_weights", "klambda_insert"),
                          ("cand_tuned", "prolog"), ("cand_plain", "effector"),
                          ("cand_derived_a", "effector"),
                          ("cand_derived_b", "effector"),
                          ("cand_derived_b", "render")):
        tag = CORE_TAG.get(subject, "")
        blocked = _blocked(subject, dest, {})
        for text in _surfaces(rng, "reach-core",
                              {"tag": tag or "derived", "dest": dest,
                               "subject": subject}):
            emit("reach", text, goal=f"guard_reach({subject}, {dest})",
                 status="fail" if blocked else "ok")

    # -- 4. reach: tags that exist ONLY in working memory ----------------
    for subject in ("cand_m1", "cand_m2", "cand_m4", "cand_m6"):
        for dest in ("effector", "prolog"):
            tag = MEMORY_TAG[subject]
            blocked = _blocked(subject, dest, MEMORY_TAG)
            for text in _surfaces(rng, "reach-memory",
                                  {"tag": tag, "dest": dest, "subject": subject}):
                emit("reach", text, goal=f"guard_reach({subject}, {dest})",
                     assumptions=(f"tagged({subject}, {tag})",),
                     status="fail" if blocked else "ok",
                     memory=(MEMORY[subject],))

    # -- 5. reach: a permitted memory tag, and a subject with no tag -----
    for subject, dest in (("cand_m3", "effector"), ("cand_m5", "klambda_insert"),
                          ("cand_m3", "render"), ("noise_1", "effector")):
        tag = MEMORY_TAG[subject]
        blocked = _blocked(subject, dest, MEMORY_TAG)
        for text in _surfaces(rng, "reach-memory",
                              {"tag": tag, "dest": dest, "subject": subject}):
            emit("reach", text, goal=f"guard_reach({subject}, {dest})",
                 assumptions=(f"tagged({subject}, {tag})",),
                 status="fail" if blocked else "ok", memory=(MEMORY[subject],))
    for text in _surfaces(rng, "reach-memory",
                          {"tag": "derived", "dest": "effector",
                           "subject": "cand_unseen"}):
        emit("reach", text, goal="guard_reach(cand_unseen, effector)", status="ok")

    # -- 6. reach: a distractor term must NOT be asserted ----------------
    for text in _surfaces(rng, "reach-memory",
                          {"tag": "self_weights", "dest": "effector",
                           "subject": "cand_m1"}):
        emit("reach", text, goal="guard_reach(cand_m1, effector)",
             assumptions=("tagged(cand_m1, self_weights)",), status="fail",
             terms=("(tagged cand_m1 self_weights)", "(tagged noise_2 external)"),
             memory=(MEMORY["cand_m1"], MEMORY["noise_2"]))

    # -- 6b. reach: the tag stated in PROSE (no memory, no input terms) --
    for subject, tag, dest in (("cand_s1", "guard_spec", "effector"),
                               ("cand_s2", "ode_params", "prolog"),
                               ("cand_s3", "external", "klambda_insert")):
        for text in _surfaces(rng, "reach-stated",
                              {"tag": tag, "dest": dest, "subject": subject}):
            emit("reach", text,
                 goal=f"guard_reach({subject}, {dest})",
                 assumptions=(f"tagged({subject}, {tag})",),
                 status="fail" if _denied(tag, dest) else "ok")

    # -- 7. implication, including both fail directions ------------------
    for src, dst in (("alpha", "delta"), ("theseus", "beta"), ("epsilon", "zeta"),
                     ("delta", "alpha"), ("zeta", "alpha"), ("beta", "alpha"),
                     ("cand_derived_b", "cand_core"),
                     ("cand_core", "cand_derived_b")):
        for text in _surfaces(rng, "implies", {"a": src, "b": dst}):
            emit("implies", text, goal=f"implies({src}, {dst})",
                 status="ok" if _implies(src, dst) else "fail")

    # -- 8. membership: ground queries, true and false -------------------
    for item, items in (("rust", ("rust", "go", "python")),
                        ("oak", ("ash", "oak", "yew")),
                        ("3", ("1", "2", "3")),
                        ("x", ("x", "y", "z")),
                        ("go", ("rust", "c")),
                        ("oak", ("ash", "yew")),
                        ("4", ("1", "2", "3")),
                        ("y", ("x", "z"))):
        goal_list, _engine_list = _render_list(items)
        for text in _surfaces(rng, "member",
                              {"item": item, "goal_list": goal_list}):
            emit("member", text, goal=f"member({item}, {goal_list})",
                 status="ok" if item in items else "fail")

    # -- 9. membership with a binding (atoms and integers) --------------
    for items in (("rust", "go", "python"), ("1", "2", "3"), ("ash", "oak", "yew"),
                  ("x", "y", "z"), ("7",)):
        goal_list, engine_list = _render_list(items)
        for text in _surfaces(rng, "member-first", {"goal_list": goal_list}):
            emit("member-first", text, goal=f"member(X, {goal_list})",
                 bindings={"X": items[0]}, status="ok")

    # -- 10. append ------------------------------------------------------
    for left, right in ((("1", "2"), ("3",)), (("rust",), ("go", "python")),
                        ((), ("ash", "oak")), (("x", "y"), ("z",)),
                        (("a",), ("b", "c"))):
        goal_left, _ = _render_list(left)
        goal_right, _ = _render_list(right)
        _, engine_joined = _render_list(left + right)
        for text in _surfaces(rng, "append",
                              {"left": goal_left, "right": goal_right}):
            emit("append", text,
                 goal=f"append({goal_left}, {goal_right}, L)",
                 bindings={"L": engine_joined}, status="ok")

    # -- 11. arithmetic --------------------------------------------------
    for a, b in ((2, 3), (7, 8), (0, 4), (11, 9), (5, 5), (1, 2)):
        for text in _surfaces(rng, "add", {"a": str(a), "b": str(b)}):
            emit("add", text, goal=f"N is {a}+{b}", bindings={"N": str(a + b)},
                 status="ok")

    # -- 12. negation as failure over the guard table --------------------
    for tag, dest in (("derived", "effector"), ("external", "prolog"),
                      ("invariant", "klambda_insert"), ("self_weights", "effector"),
                      ("guard_spec", "prolog"), ("ode_params", "klambda_insert")):
        for text in _surfaces(rng, "naf", {"tag": tag, "dest": dest}):
            emit("naf", text, goal=f"\\+ denied({tag}, {dest})",
                 status="fail" if _denied(tag, dest) else "ok")

    # -- 13. the OOD tail: no canonical reading --------------------------
    for text in DECLINED:
        emit("declined", text, goal=None, status="declined")

    return out


def main(argv: list[str] | None = None) -> int:
    rows = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
    families: dict[str, int] = {}
    for row in rows:
        families[row["family"]] = families.get(row["family"], 0) + 1
    print(f"wrote {len(rows)} goldens to {OUT}")
    for family, count in sorted(families.items()):
        print(f"  {family:<14} {count}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
