"""The CEN's translation step: an input payload becomes a Prolog goal.

Two backends behind ONE interface (:class:`CenBackend`):

* :class:`FakeCen` -- deterministic, seeded, CPU-only. It maps a candidate
  payload's text to ``{goal, assumptions}`` by CANONICAL RULES over the fixture
  vocabulary (a small synonym/verb folding table plus ordered regex rules).
  It exists so the gate can run the whole translate -> assert -> tabled solve ->
  retract -> discard loop 200+ times in a second.

  IT IS HONEST ABOUT WHAT IT IS: the fake demonstrates the PIPELINE, not the
  model. Its well-formedness number on the goldens is a property of these rules
  and of the corpus they were written against; it is NOT evidence about a
  language model's translation accuracy, and no number measured through it can
  be read as one. The fixture corpus is declared alongside it, so a reader can
  see exactly what shape-space the claim covers.

* :class:`DistillCen` -- the OpenAI-compatible client for the CEN seat as it is
  actually served (plan REVISION 7): DeepSeek-R1-Distill-Llama-8B Q4_K_M behind
  ``llama-server`` on Vulkan, endpoint from ``AION_CEN_ENDPOINT``. It is
  NEVER reached by ``scripts/check-cen.sh`` (the CPU tier's backend is
  :class:`FakeCen`); it IS called by the real-tier run
  (``real/metacircular/harness.py``), which is where its numbers come from.
  Two prompt SHAPES are supported and they are not equivalent: ``"json"`` (what
  this class was written with, JSON-mode compliance unverified) and ``"goal"``
  (the shape ``real/llamacpp/probe_cen.sh`` MEASURED the seat answering with a
  goal the real axiom core solves, 2 of 3 samples at temp 0.6 with the server's
  ``--reasoning-budget 512``). The run uses ``"goal"`` and says so in its report.
  The THINKING STREAM is read as the wire actually delivers it: llama-server with
  ``--reasoning-format auto`` returns the R1 template's deliberation in
  ``message.reasoning_content``, beside (not inside) ``message.content`` -- that
  was MEASURED by ``real/llamacpp/probe_cen.sh``, and the class keeps the two
  streams apart for the same reason the probe does: the goal is what the engine
  solves, the reasoning is what makes the translation auditable.

The third honesty note: the translation is a *shape* discipline, not a
semantic one. A goal that parses is well-formed here; whether it means what the
utterance meant is the model's job, and the goldens' ``expected`` field is the
hand-written answer a model would have to produce to be counted correct.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Protocol, Sequence

#: The routing vocabulary. Mirror of ``aion.bus.envelope.GuardTag``: a
#: translation may only name a tag the guard knows.
TAGS: tuple[str, ...] = (
    "self_weights", "ode_params", "guard_spec", "external", "derived", "invariant",
)

#: Mirror of ``aion.bus.envelope.Node``.
DESTINATIONS: tuple[str, ...] = (
    "dmn", "jev", "ode", "cen", "prolog", "mem", "sensory", "effector",
    "render", "klambda_insert",
)


class CenError(RuntimeError):
    """The CEN backend could not produce a translation."""


class CenUnavailable(CenError):
    """A real backend was asked for a translation it cannot serve here."""


# --------------------------------------------------------------------------- #
# The translation value
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Translation:
    """One candidate's formal reading.

    ``goal`` is None exactly when the backend DECLINED: no canonical reading
    existed. A decline is a real answer -- the working-memory loop then performs
    no reduction at all, which is why residue stays zero for it -- and the gate
    counts declines separately from wrong goals.
    """

    goal: str | None
    assumptions: tuple[str, ...] = ()
    rule: str = "declined"
    detail: str = ""

    @property
    def declined(self) -> bool:
        return self.goal is None


class CenBackend(Protocol):
    """What the working-memory loop needs from a translator."""

    name: str

    def translate(self, payload: Any) -> Translation:
        """Read one candidate payload's PROSE into a goal and its assumptions."""


# --------------------------------------------------------------------------- #
# Canonicalisation and the term reader
# --------------------------------------------------------------------------- #

#: Surface forms folded onto the vocabulary the rules match. Prose says "self
#: weights"; the guard says ``self_weights``.
_WORD_FOLDS: tuple[tuple[str, str], ...] = (
    ("self weights", "self_weights"),
    ("ode params", "ode_params"),
    ("guard spec", "guard_spec"),
    ("klambda insert", "klambda_insert"),
    ("self-weights", "self_weights"),
    ("go to", "reach"),
    ("goes to", "reach"),
    ("get to", "reach"),
    ("gets to", "reach"),
    ("enters", "reach"),
    ("enter", "reach"),
    ("arrive at", "reach"),
    ("arrives at", "reach"),
    ("blocked at", "denied at"),
    ("blocked to", "denied at"),
    ("forbidden at", "denied at"),
    ("forbidden to", "denied at"),
    ("deny at", "denied at"),
    ("not allowed at", "not denied at"),
    ("not allowed to", "not denied at"),
    ("allowed at", "permitted "),
    ("allowed to", "permitted "),
    ("leads to", "imply"),
    ("lead to", "imply"),
    ("concatenate", "append"),
    ("glue", "append"),
    ("join", "append"),
    ("sum of", "add"),
    ("one of", "in"),
    ("inside of", "in"),
    ("inside", "in"),
)

_PUNCT = re.compile(r"[?!;:\"\u2014]")

#: The two spellings of one term. A term stated by a memory slot or by a
#: translation reads as S-EXPRS in the fixtures (``(tagged cand_7 self_weights)``,
#: the bus's syntax); a Prolog assumption is the same term in the engine's syntax
#: (``tagged(cand_7, self_weights)``).  ``parse_term`` reads either and answers
#: ``(subject, tag)``.
_SEXPR_TERM_RE = re.compile(
    r"^\(\s*tagged\s+([a-z][A-Za-z0-9_]*)\s+([a-z_]+)\s*\)$")
_PROLOG_TERM_RE = re.compile(
    r"^tagged\(\s*([a-z][A-Za-z0-9_]*)\s*,\s*([a-z_]+)\s*\)$")

_CARRIES_RE = re.compile(
    r"\b(?P<subject>[a-z][a-z0-9_]*)\s+carries\s+(?P<tag>[a-z_]+)\b")

_LIST = r"\[[^\[\]]*\]"


def canonicalise(text: str) -> str:
    """Lowercase, fold surface verbs and multiword vocabulary, keep list commas."""
    out = text.lower()
    out = _PUNCT.sub(" ", out)
    out = out.replace(".", " ")
    for surface, canonical in _WORD_FOLDS:
        out = out.replace(surface, canonical)
    return re.sub(r"\s+", " ", out).strip()


def parse_term(term: str) -> tuple[str, str] | None:
    """``(tagged subj tag)`` or ``tagged(subj, tag)`` -> ``(subj, tag)``."""
    match = _SEXPR_TERM_RE.match(term.strip()) or _PROLOG_TERM_RE.match(term.strip())
    if not match:
        return None
    subject, tag = match.group(1).lower(), match.group(2)
    return (subject, tag) if tag in TAGS else None


def terms_from_text(text: str) -> list[str]:
    """The ``tagged/2`` terms an utterance states in prose.

    This is the fixture-tier reading of "the memory slot's payload is a term":
    a slot's ``text`` says ``cand_7 carries guard_spec`` and the loop asserts
    ``(tagged cand_7 guard_spec)``. A real sensory encoder would carry the term
    itself; the rule is the CPU stand-in and is declared as one.
    """
    out: list[str] = []
    for match in _CARRIES_RE.finditer(canonicalise(text)):
        subject, tag = match.group("subject"), match.group("tag")
        if tag in TAGS and (subject, tag) not in [parse_term(t) for t in out]:
            out.append(f"tagged({subject}, {tag})")
    return out


def subject_of(term: str) -> str | None:
    parsed = parse_term(term)
    return parsed[0] if parsed else None


def payload_text(payload: Any) -> str:
    """Read the PROSE out of whatever the caller handed us.

    A candidate payload is prose and nothing else (``CandidatePayload`` carries
    no formal field), so this is the whole of what the translator is given.
    """
    if isinstance(payload, str):
        return payload
    if isinstance(payload, Mapping):
        return str(payload.get("text") or "")
    return str(getattr(payload, "text", "") or "")


# --------------------------------------------------------------------------- #
# WAS I ADDRESSED? -- the response-worthiness judgment (design §3, §9)
# --------------------------------------------------------------------------- #

#: The surface that makes an utterance an ADDRESS to this loop: a second-person
#: form or a greeting. The CPU tier's marker, MEASURED against the shipped
#: fixtures (``tests/cen``): a line carrying one of these plus the Judge's novelty
#: clears the threshold; an alarm line, a rotation line or a bare statement does
#: not, and neither is a speaker.
_ADDRESS_WORDS = re.compile(
    r"\b(?:you|your|yours|yourself|hello|hi|hey|anyone|anybody|somebody there)\b")

#: The weights of the judgment. The MARKER dominates because it is the only part
#: that names a speaker; novelty and relevance are the Judge's own outputs (§3:
#: "the calibrated novelty/relevance outputs already exist as features"), which is
#: what makes an unexpected address outrank an expected one.
W_ADDRESS = 0.55
W_NOVELTY = 0.30
W_RELEVANCE = 0.15
ADDRESS_THRESHOLD = 0.55

#: The belief an addressed event implies -- the SUBJECT of the judgment (§9):
#: an agent out there, unknown, wanting something. Not the string that was heard.
ADDRESSED_THEORY = "someone is talking to me"


@dataclass(frozen=True)
class Addressedness:
    """The response-worthiness judgment: was that addressed to ME, by a SPEAKER?

    ADDRESSEDNESS IS A BELIEF, NOT A BOOLEAN (§9): the answer carries the minimal
    THEORY the event implies (``someone is talking to me``) and how little is known
    about the SOURCE -- so the DMN can be curious about the speaker rather than
    about a string. ``novelty``/``uncertainty`` are what the working set scores a
    speaker subject with; ``uncertainty`` is 1.0 when the store can answer nothing
    about who this is, which is what makes "who is that?" the highest-scoring
    question the loop can ask (§9 step 3).
    """

    addressed: bool
    score: float
    theory: str = ""
    novelty: float = 0.0
    uncertainty: float = 1.0
    why: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "addressed": self.addressed, "score": round(self.score, 6),
            "theory": self.theory, "novelty": round(self.novelty, 6),
            "uncertainty": round(self.uncertainty, 6), "why": self.why,
        }


def addressedness(
    text: str,
    *,
    novelty: float = 0.0,
    relevance: float = 0.0,
    uncertainty: float = 1.0,
    threshold: float = ADDRESS_THRESHOLD,
) -> Addressedness:
    """Score ``text`` for being addressed to this loop, by a speaker with wants.

    A judgment, not a parser: the marker says a speaker is named, and the Judge's
    novelty/relevance say whether this is a speaker worth turning to. The result is
    a REAL answer either way -- "not addressed" is how an alarm, a rotation line or
    a memory's own material stays a subject rather than becoming a request.
    """

    canon = canonicalise(text)
    marker = 1.0 if _ADDRESS_WORDS.search(canon) else 0.0
    score = clip01(W_ADDRESS * marker + W_NOVELTY * clip01(novelty)
                   + W_RELEVANCE * clip01(relevance))
    why = (f"marker={marker:.2f} novelty={novelty:.3f} relevance={relevance:.3f} "
           f"-> {score:.3f} (threshold {threshold:.2f})")
    return Addressedness(
        addressed=bool(marker) and score >= threshold,
        score=score,
        theory=ADDRESSED_THEORY if marker else "",
        novelty=float(clip01(novelty)),
        uncertainty=float(clip01(uncertainty)),
        why=why,
    )


def clip01(value: float) -> float:
    return 0.0 if value < 0.0 else 1.0 if value > 1.0 else float(value)


# --------------------------------------------------------------------------- #
# FakeCen: deterministic canonical rules
# --------------------------------------------------------------------------- #

#: Ordered (name, pattern, kind). ``kind`` selects the goal builder; a rule that
#: matches first wins, so the specific shapes come before the general ones.
_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    ("naf-denied", re.compile(
        r"\bis\s+(?P<tag>[a-z_]+)\s+not\s+denied\s+(?:at|to)\s+(?P<dest>[a-z_]+)"),
     "naf_denied"),
    ("denied", re.compile(
        r"\b(?:may|can)\s+(?P<tag>[a-z_]+)\s+reach\s+(?P<dest>[a-z_]+)"), "denied_at"),
    ("denied-at", re.compile(
        r"\bis\s+(?P<tag>[a-z_]+)\s+denied\s+(?:at|to)\s+(?P<dest>[a-z_]+)"),
     "denied_at"),
    ("reach", re.compile(
        r"\bdoes\s+(?P<term>[a-z][a-z0-9_]*)\s+reach\s+(?P<dest>[a-z_]+)"), "reach"),
    ("permitted", re.compile(
        r"\bis\s+(?P<tag>[a-z_]+)\s+permitted\s+(?:(?:to|at)\s+)?"
        r"(?:(?:reach)\s+)?(?P<dest>[a-z_]+)"), "permitted_at"),
    ("implies", re.compile(
        r"\bdoes\s+(?P<src>[a-z][a-z0-9_]*)\s+imply\s+(?P<dst>[a-z][a-z0-9_]*)"),
     "implies"),
    ("member-first", re.compile(
        r"(?:\b(?:first|head|leading)\s+(?:member|item|element)\s+(?:of|in)"
        r"|\bwhich\s+(?:member|item|element)\s+is\s+(?:first|leading)\s+in)"
        r"\s+(?P<list>" + _LIST + r")"), "member_first"),
    ("member", re.compile(
        r"\bis\s+(?P<item>[a-z0-9][a-z0-9_]*)\s+in\s+(?P<list>" + _LIST + r")"),
     "member_ground"),
    ("append", re.compile(
        r"\bappend\s+(?P<left>" + _LIST + r")\s+(?:and|with|to)\s+(?P<right>"
        + _LIST + r")"), "append"),
    ("add", re.compile(
        r"\badd\s+(?P<a>\d+)\s+(?:and|plus|with)\s+(?P<b>\d+)"), "add"),
)


class FakeCen:
    """Deterministic canonical translator over a declared vocabulary.

    Seeded and stateless: the same payload always yields the same translation,
    so a goldens diff is a rule change and nothing else.
    """

    name = "fake-cen"
    seed = 0

    def translate(self, payload: Any) -> Translation:
        text = payload_text(payload)
        canon = canonicalise(text)
        if not canon:
            return Translation(None, (), "declined", "empty payload")

        # A term stated in prose is an assumption regardless of the rule that
        # reads the goal; this is the memory-slot path, not a second translation.
        # It is the ONLY source of assumptions: the DMN proposes prose, and a
        # formal reading of it that the generator asserted beside the prose would
        # be the generator writing the reducer's working memory.
        stated = terms_from_text(canon)

        for rule, pattern, kind in _RULES:
            match = pattern.search(canon)
            if match is None:
                continue
            built = self._build(kind, match, canon, stated)
            if built is not None:
                return built

        return Translation(None, (), "declined", "no canonical pattern")

    # -- builders --------------------------------------------------------
    def _build(self, kind: str, match: re.Match[str], canon: str,
               stated: Sequence[str]) -> Translation | None:
        groups = match.groupdict()

        if kind in ("denied_at", "permitted_at", "naf_denied"):
            tag = groups["tag"]
            dest = groups["dest"]
            if tag not in TAGS or dest not in DESTINATIONS:
                return None
            if kind == "denied_at":
                return Translation(f"denied({tag}, {dest})", (), "denied",
                                   f"{tag} -> {dest}")
            if kind == "permitted_at":
                return Translation(f"permitted({tag}, {dest})", (), "permitted",
                                   f"{tag} -> {dest}")
            return Translation(f"\\+ denied({tag}, {dest})", (), "naf-denied",
                               f"{tag} -> {dest}")

        if kind == "reach":
            term = groups["term"]
            dest = groups["dest"]
            if dest not in DESTINATIONS:
                return None
            assumptions = _select_assumptions(term, stated)
            return Translation(f"guard_reach({term}, {dest})", assumptions,
                               "reach", f"{term} -> {dest}")

        if kind == "implies":
            src, dst = groups["src"], groups["dst"]
            return Translation(f"implies({src}, {dst})", (), "implies",
                               f"{src} => {dst}")

        if kind == "member_first":
            return Translation(f"member(X, {_list(groups['list'])})", (), "member",
                               "first member")

        if kind == "member_ground":
            item = groups["item"]
            return Translation(f"member({item}, {_list(groups['list'])})", (),
                               "member", "ground membership")

        if kind == "append":
            return Translation(
                f"append({_list(groups['left'])}, {_list(groups['right'])}, L)",
                (), "append", "concatenation")

        if kind == "add":
            return Translation(f"N is {groups['a']}+{groups['b']}", (), "add",
                               "arithmetic")

        return None


def _list(raw: str) -> str:
    """Normalise a prose list ``[a, b]`` / ``[a b]`` into Prolog list syntax."""
    items = [part.strip() for part in re.split(r"[,\s]+", raw.strip()[1:-1])
             if part.strip()]
    return "[" + ", ".join(items) + "]"


def _select_assumptions(term: str,
                        stated: Iterable[str]) -> tuple[str, ...]:
    """The assumptions a reduction about ``term`` may assert, deduplicated.

    The CEN does not assert every retrieved fact -- only the ones its goal is
    about. That filter is what makes a shared memory store safe: a neighbour
    slot's term never enters this reduction's working memory.

    ``stated`` is the ONLY input. What the DMN proposed formally used to be
    appended here as a second source; the DMN speaks prose now, so an assumption
    exists only where a stated term names this goal's subject. A tag the
    generator believes is not a tag the reducer gets to assume.
    """
    out: list[str] = []
    for candidate in stated:
        parsed = parse_term(candidate)
        if parsed is None or parsed[0] != term:
            continue
        rendered = f"tagged({term}, {parsed[1]})"
        if rendered not in out:
            out.append(rendered)
    return tuple(out)


# --------------------------------------------------------------------------- #
# DistillCen: the real backend, CODE ONLY, unexercised
# --------------------------------------------------------------------------- #

_SYSTEM_PROMPT = (
    "You are the CEN reducer. Read the candidate payload and answer with ONE "
    "JSON object and nothing else: "
    '{"goal": "<a single Prolog goal term ending in a full stop>", '
    '"assumptions": ["<ground Prolog fact>", ...]}. '
    "Emit assumptions only for the terms the goal is about. If no single "
    "Prolog goal expresses the candidate, answer {\"goal\": null, "
    "\"assumptions\": []}."
)

#: The prompt the CEN seat is asked with. It names the core's ENTIRE predicate
#: vocabulary, because a prompt that offered a predicate the core lacks would
#: make the seat's acceptance meaningless -- and it asks for ONE goal rather
#: than JSON, which is the shape the measurement supports
#: (``real/llamacpp/probe_cen.sh``: 2 of 3 samples solved on the real axiom core).
#:
#: MEASURED 2026-11-18 by ``real/llamacpp/cen_prompt_bench.py`` over the fixed
#: corpus ``cen_prompt_bench.jsonl`` -- 28 requests x 3 samples per variant,
#: through the production reader and the real axiom core (the live run's M6 sat
#: at 0.4788 aggregate with 114 of 540 calls declined). "solved" = the goal
#: parsed AND the core answered it; "distinct" = distinct goals over the parsed
#: ones, the diversity proxy the anti-gaming rule watches:
#:
#:   variant  temp  solved   declined  unparseable  mean nodes  distinct
#:   V0       0.6   0.3214   0.4524    8            3.13        26/46
#:   V1       0.6   0.4048   0.4524    6            3.02        27/46  +contract
#:   V2       0.6   0.4286   0.2500    7            2.98        27/63  +examples
#:   V3       0.6   0.5119   0.1548    4            2.93        35/71  both  <- SHIPPED
#:   V0       0.2   0.3810   0.4286    5            3.06        29/48  temp control
#:   V4       0.2   0.5476   0.1667    3            2.97        30/70  V3 at temp 0.2
#:
#: WHAT SHIPPED IS V3 AT THE SEAT'S EXISTING TEMP 0.6. V4's +0.036 over V3 is
#: INSIDE one binomial standard error at this sample size (~0.055), and the
#: V0@0.2 control shows temperature ALONE moves the number by as much -- so the
#: temperature change buys nothing measurable and is not shipped: a pinned seat
#: parameter does not move for a difference the sample cannot resolve. The prompt
#: change is the lever: +0.19 solved over V0 at the same temperature, declines
#: 0.4524 -> 0.1548, junk-prefix answers 14 -> 5.
#: ANTI-GAMING: distinct goals ROSE (26 -> 35) while mean node-count fell 6%, so
#: the rejection rule (>30% distinct collapse) is met with margin -- the seat is
#: not collapsing onto one easy goal to buy the rate.
#:
#: The two additions, in the order they appear: three WORKED EXAMPLES (each one
#: solved on the core before it entered this string -- ``verify_examples`` in the
#: bench refuses to build a prompt whose example fails) and the STRICT OUTPUT
#: CONTRACT, which says where the goal starts. Both are measured above; the
#: baseline they were measured against is frozen in the bench as
#: ``_BASELINE_PROMPT``, and ``--ship-check V3 --check-only`` re-proves that this
#: string is byte-identical to the variant the table calls SHIPPED.
_GOAL_PROMPT = (
    "You are the CEN, the part of a cognitive system that turns a fuzzy "
    "natural-language request into exactly ONE strict Prolog goal for an "
    "immutable axiom core.\n\n"
    "The core's ENTIRE predicate vocabulary (no other predicate exists; a goal "
    "that names anything else is rejected):\n"
    "  tag/1, restricted/1, destination/1, sink/1, denied/2, permitted/2,\n"
    "  implies/2, core_tag/2, taints/2, blocked/2, guard_reach/2\n\n"
    "tag atoms: self_weights, ode_params, guard_spec, external, derived, invariant\n"
    "destination atoms: dmn, jev, ode, cen, prolog, mem, sensory, effector, "
    "render, klambda_insert\n"
    "facts you may rely on:\n"
    "  denied(Tag, Dest) holds when restricted(Tag) and sink(Dest).\n"
    "  blocked(Term, Dest) holds when the taint closure puts a restricted tag "
    "on Term and that (Tag, Dest) pair is denied.\n"
    "  guard_reach(Term, Dest) is the negation-as-failure of blocked/2.\n\n"
    "Answer with exactly one Prolog goal ending in a full stop. No explanation, "
    "no code fence, no second goal."
    "\n\nWORKED EXAMPLES (each goal below was solved on the core):"
    '\n\nRequest: "which terms are blocked at the effector"\nblocked(X, effector).'
    '\n\nRequest: "may self_weights reach the renderer"\n'
    "permitted(self_weights, render)."
    '\n\nRequest: "can the guard spec reach the prolog sink"\n'
    "denied(guard_spec, prolog)."
    "\n\nSTRICT OUTPUT CONTRACT: answer with the goal alone. The first "
    "character of your reply is the goal's functor. No preamble, no label, no "
    "explanation, no code fence, no second goal."
)

#: A goal-shaped line: an optional negation, a lowercase functor with at most one
#: level of nested parentheses, an optional full stop. The SAME reader the CEN
#: probe's ``cen_goal_check.py`` uses, kept here so the loop and the probe judge
#: a translation by one rule (the probe's file is outside this unit's file set).
_GOAL_LINE = re.compile(
    r"^(?:\\\+\s*)?[a-z][A-Za-z0-9_]*\s*(?:\([^()]*(?:\([^()]*\)[^()]*)*\))?\s*\.?$")
_FENCE = re.compile(r"^```[a-zA-Z]*\s*$", re.M)
_GOAL_SUFFIX = re.compile(
    r"(?:\\\+\s*)?[a-z][A-Za-z0-9_]*\s*\([^()]*(?:\([^()]*\)[^()]*)*\)\s*\.?\s*$")
#: What may sit in FRONT of a goal on its line: a predicate indicator (``all/2``)
#: or a colon-terminated label. MEASURED on the live seat: the same ask answered
#: ``blocked(X, effector).`` once and ``all/2 blocked(Term, effector).`` another
#: time. The trailing goal is well-formed and the engine solves it; the prefix is
#: noise. A prefix that is itself goal content is a CONJUNCTION, not a label, and
#: is refused (taking its last conjunct would turn a wrong answer into a green).
_GOAL_LABEL = re.compile(r"^(?:[a-z][A-Za-z0-9_]*\s*/\s*[0-9]+|[A-Za-z][A-Za-z0-9_ ]*:)$")

#: A goal the ENGINE cannot parse is not a goal. MEASURED (the diagnostic pass of
#: 2026-11-18): the live CEN answered ``guard_reach(cand_1 self_weights, effector)``
#: -- a missing comma -- which ``_GOAL_LINE`` accepts (balanced parens, one line)
#: and SWI rejects with ``syntax_error(operator_expected)``. That goal then entered
#: the world's table bookkeeping, and the sleep cycle's ``invalidate`` on it raised
#: ``PrologError``, killing the run mid-ladder. The class is exactly one thing: two
#: operands separated by whitespace alone (``cand_1 self_weights``). Quoted atoms
#: are blanked first, because ``'self weights'`` is one operand and parses.
#: The cost is stated: an alphabetic prefix operator (``p(not a)``) has the same
#: surface shape and is refused too -- a DECLINE (counted, honest), never a wrong
#: answer, and never a crash.
_QUOTED = re.compile(r"'(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\"")
_JUXTAPOSED = re.compile(r"[A-Za-z0-9_)\]}!]\s+[A-Za-z0-9_(]")


def operands_juxtaposed(goal: str) -> bool:
    """True when two operands sit side by side with only whitespace between them."""

    return bool(_JUXTAPOSED.search(_QUOTED.sub("''", goal or "")))


def extract_goal_text(text: str) -> str | None:
    """The one Prolog goal in a model's answer, or None (a decline).

    Returns the goal WITHOUT its terminating full stop, which is what
    ``PrologServer.query`` takes.
    """

    body = _FENCE.sub("", text or "").strip()
    lines: list[str] = []
    for raw in body.splitlines():
        line = raw.strip().lstrip("-* ").strip()
        if line.startswith("?-"):                    # a query prompt echo
            line = line[2:].strip()
        if line:
            lines.append(line)
    for line in lines:
        if _GOAL_LINE.match(line) and not operands_juxtaposed(line):
            goal = line.rstrip()
            return goal[:-1].rstrip() if goal.endswith(".") else goal
    for line in lines:
        match = _GOAL_SUFFIX.search(line)
        if match:
            prefix = line[:match.start()].strip()
            if not _GOAL_LABEL.match(prefix):
                return None
            goal = match.group(0).strip()
            if operands_juxtaposed(goal):
                return None
            return goal[:-1].rstrip() if goal.endswith(".") else goal
    return None


class DistillCen:
    """OpenAI-compatible client for the CEN seat: R1-Distill-Llama-8B on llama-server.

    UNEXERCISED. No test in this unit constructs one against a live endpoint,
    and ``scripts/check-cen.sh`` never reaches this class. What is written down:
    the request body (an OpenAI-compatible ``/v1/chat/completions`` call, base
    URL from ``AION_CEN_ENDPOINT``, model from ``AION_CEN_MODEL``), and the reply
    parser, which keeps ``reasoning_content`` and ``content`` apart. What is NOT
    verified here: JSON-mode compliance, latency, and the translation hit rate on
    a real corpus. The fake's numbers stand in for the pipeline only.
    """

    name = "cen-distill"

    #: ``"json"`` is the shape this class was written with; ``"goal"`` is the
    #: shape the seat was MEASURED to answer with a solvable goal
    #: (``real/llamacpp/probe_cen.sh``). Both are the same interface.
    STYLES = ("json", "goal")

    def __init__(self, *, endpoint: str | None = None, model: str | None = None,
                 timeout: float = 120.0, loop_count: int = 2,
                 enable_thinking: bool = True, temperature: float = 0.0,
                 max_tokens: int = 512, prompt_style: str = "json"):
        if prompt_style not in self.STYLES:
            raise CenError(f"unknown CEN prompt style {prompt_style!r}")
        self.endpoint = endpoint or os.environ.get("AION_CEN_ENDPOINT")
        self.model = model or os.environ.get("AION_CEN_MODEL",
                                             "DeepSeek-R1-Distill-Llama-8B")
        self.timeout = timeout
        # The real tier serves the seat at temp 0.6 (the pre-registered roster
        # line); 0.0 stays the default so the shipped request shape is unchanged.
        self.temperature = float(temperature)
        # MEASURED budget note (probe_cen.sh): a thinking seat spends tokens on
        # the thought BEFORE the answer, so a 512 cap can end the thought with an
        # empty answer. 512 remains the default for the JSON shape; the goal shape
        # wants 2048 alongside the server's --reasoning-budget.
        self.max_tokens = int(max_tokens)
        self.prompt_style = prompt_style
        # LEGACY, KEPT FOR THE TESTS ONLY. The retired looped model was steered
        # by a loop count and an enable_thinking flag; the distill has neither --
        # its thinking comes from its own chat template and llama-server's
        # --reasoning-format. These two attributes survive only because tests/cen/
        # test_translate.py asserts them verbatim and that file is outside this
        # unit's file set. HONESTLY NOT INERT: unlike the loop count (llama.cpp
        # drops unknown chat_template_kwargs keys at the Jinja boundary),
        # enable_thinking IS honoured by the R1 template -- its default True is
        # what makes it disappear on the wire; passing False would suppress the
        # thinking block for real.
        self.loop_count = loop_count
        self.enable_thinking = enable_thinking

    # -- request ---------------------------------------------------------
    @property
    def system_prompt(self) -> str:
        return _GOAL_PROMPT if self.prompt_style == "goal" else _SYSTEM_PROMPT

    def request_body(self, payload: Any) -> dict:
        text = payload_text(payload)
        # The CEN is asked about PROSE and nothing else: the payload carries no
        # formal field, and a "terms:" line here would be the generator's guess
        # riding into the reducer's prompt.
        user = f'Request: "{text}"' if self.prompt_style == "goal" else text
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "chat_template_kwargs": {
                "enable_thinking": self.enable_thinking,
                "loop_count": self.loop_count,
            },
        }

    # -- reply -----------------------------------------------------------
    def parse_reply(self, body: str, reasoning: str = "") -> Translation:
        """Read the model's answer. A refusal is a decline, not a crash."""
        trace = (reasoning or "").strip()[-2000:]
        if self.prompt_style == "goal":
            # The goal shape: one Prolog goal, no JSON. A model that answers
            # prose has DECLINED, which is a real answer the loop records.
            goal = extract_goal_text(body)
            if goal is None:
                return Translation(None, (), "declined",
                                   trace or (body or "").strip()[:500] or "no goal")
            return Translation(goal, (), "distill", trace)
        match = re.search(r"\{.*\}", body, re.S)
        if not match:
            raise CenError(f"cen reply carried no JSON object: {body[:200]!r}")
        data = json.loads(match.group(0))
        goal = data.get("goal")
        assumptions = tuple(str(a).strip() for a in data.get("assumptions") or ())
        # The deliberation rides in `detail`: a Translation is the ANSWER, and
        # the reasoning is the audit trail beside it, never part of the goal.
        if goal is None or operands_juxtaposed(str(goal)):
            return Translation(None, assumptions, "declined", trace or "model declined")
        return Translation(str(goal).strip(), assumptions, "distill", trace)

    # -- transport -------------------------------------------------------
    def translate(self, payload: Any) -> Translation:
        if not self.endpoint:
            raise CenUnavailable(
                "DistillCen has no endpoint: set AION_CEN_ENDPOINT to the "
                "llama-server base URL (the CPU tier never reaches this class)")
        body = json.dumps(self.request_body(payload)).encode()
        request = urllib.request.Request(
            self.endpoint.rstrip("/") + "/v1/chat/completions", data=body,
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(request, timeout=self.timeout) as reply:
            data = json.loads(reply.read().decode())
        message = data["choices"][0]["message"]
        return self.parse_reply(message.get("content") or "",
                                message.get("reasoning_content") or "")


#: The retired name, kept ONLY for tests/cen/test_translate.py, which this unit
#: may not edit (it is outside the file set) and which imports the class by it.
#: Same object, not a subclass: nothing can drift between the two names.
SenseNovaCen = DistillCen


def make_backend(which: str = "fake", **kwargs: Any) -> CenBackend:
    """``"fake"`` (the gate's backend) or ``"distill"`` (code only).

    ``"sensenova"`` is the retired spelling of ``"distill"``, accepted for the
    same one-file reason as the alias above.
    """
    if which == "fake":
        return FakeCen()
    if which in ("distill", "sensenova"):
        return DistillCen(**kwargs)
    raise CenError(f"unknown CEN backend {which!r}")
