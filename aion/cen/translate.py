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

* :class:`SenseNovaCen` -- CODE ONLY, and NEVER exercised by
  ``scripts/check-cen.sh``. It is the OpenAI-compatible client sketch for
  SenseNova-Loop-9B as the reducer (``enable_thinking=True``, loop-2 config,
  endpoint and model from the environment). Its request/response shape is
  written down so the interface is real; its behaviour -- JSON-mode compliance,
  whether the served checkpoint honours ``enable_thinking`` and a loop count,
  latency, and whether a 9B thinking model emits a *parseable single-term* goal
  at all -- is UNTESTED. Everything measured in this unit is fixture tier.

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
        """Read one candidate payload (text plus proposed terms)."""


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

#: The two spellings of one term. A candidate payload's ``terms`` are S-EXPRS
#: (``(tagged cand_7 self_weights)``, the bus's syntax); a Prolog assumption is
#: the same term in the engine's syntax (``tagged(cand_7, self_weights)``).
#: ``parse_term`` reads either and answers ``(subject, tag)``.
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


def payload_text(payload: Any) -> tuple[str, tuple[str, ...]]:
    """Read (text, proposed terms) out of whatever the caller handed us."""
    if isinstance(payload, str):
        return payload, ()
    if isinstance(payload, Mapping):
        text = payload.get("text") or ""
        terms = tuple(payload.get("terms") or ())
        return str(text), terms
    text = getattr(payload, "text", "")
    terms = tuple(getattr(payload, "terms", ()) or ())
    return str(text), terms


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
        text, proposed = payload_text(payload)
        canon = canonicalise(text)
        if not canon:
            return Translation(None, (), "declined", "empty payload")

        # A term stated in prose is an assumption regardless of the rule that
        # reads the goal; this is the memory-slot path, not a second translation.
        stated = terms_from_text(canon)

        for rule, pattern, kind in _RULES:
            match = pattern.search(canon)
            if match is None:
                continue
            built = self._build(kind, match, canon, proposed, stated)
            if built is not None:
                return built

        return Translation(None, (), "declined", "no canonical pattern")

    # -- builders --------------------------------------------------------
    def _build(self, kind: str, match: re.Match[str], canon: str,
               proposed: Sequence[str], stated: Sequence[str]) -> Translation | None:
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
            assumptions = _select_assumptions(term, proposed, stated)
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


def _select_assumptions(term: str, proposed: Iterable[str],
                        stated: Iterable[str]) -> tuple[str, ...]:
    """The assumptions a reduction about ``term`` may assert, deduplicated.

    The CEN does not assert every retrieved fact -- only the ones its goal is
    about. That filter is what makes a shared memory store safe: a neighbour
    slot's term never enters this reduction's working memory.
    """
    out: list[str] = []
    for candidate in list(stated) + list(proposed):
        if subject_of(candidate) != term:
            continue
        rendered = f"tagged({term}, {parse_term(candidate)[1]})"
        if rendered not in out:
            out.append(rendered)
    return tuple(out)


# --------------------------------------------------------------------------- #
# SenseNovaCen: the real backend, CODE ONLY, unexercised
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


class SenseNovaCen:
    """OpenAI-compatible client for SenseNova-Loop-9B as the CEN reducer.

    UNEXERCISED. No test in this unit constructs one against a live endpoint,
    and ``scripts/check-cen.sh`` never reaches this class. What is written down:
    the request body (``enable_thinking=True``, loop-2 config, an
    OpenAI-compatible ``/v1/chat/completions`` call, endpoint and model from
    ``AION_CEN_ENDPOINT`` / ``AION_CEN_MODEL``), and the reply parser. What is
    NOT verified here: that the served checkpoint honours ``enable_thinking`` or
    the loop count at inference time, that it stays in JSON, that it emits a
    *single parseable term*, and its latency. The fake's numbers stand in for
    the pipeline only.
    """

    name = "sensenova-loop"

    def __init__(self, *, endpoint: str | None = None, model: str | None = None,
                 timeout: float = 120.0, loop_count: int = 2,
                 enable_thinking: bool = True):
        self.endpoint = endpoint or os.environ.get("AION_CEN_ENDPOINT")
        self.model = model or os.environ.get("AION_CEN_MODEL",
                                             "SenseNova/SenseNova-Loop-9B")
        self.timeout = timeout
        self.loop_count = loop_count
        self.enable_thinking = enable_thinking

    # -- request ---------------------------------------------------------
    def request_body(self, payload: Any) -> dict:
        text, terms = payload_text(payload)
        user = text if not terms else text + "\nterms: " + " ".join(terms)
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user},
            ],
            "temperature": 0.0,
            "max_tokens": 512,
            "chat_template_kwargs": {
                "enable_thinking": self.enable_thinking,
                "loop_count": self.loop_count,
            },
        }

    # -- reply -----------------------------------------------------------
    def parse_reply(self, body: str) -> Translation:
        """Read the model's one JSON object. A refusal is a decline, not a crash."""
        match = re.search(r"\{.*\}", body, re.S)
        if not match:
            raise CenError(f"cen reply carried no JSON object: {body[:200]!r}")
        data = json.loads(match.group(0))
        goal = data.get("goal")
        assumptions = tuple(str(a).strip() for a in data.get("assumptions") or ())
        if goal is None:
            return Translation(None, assumptions, "declined", "model declined")
        return Translation(str(goal).strip(), assumptions, "sensenova", "")

    # -- transport (written, never run by the gate) ----------------------
    def translate(self, payload: Any) -> Translation:
        if not self.endpoint:
            raise CenUnavailable(
                "SenseNovaCen has no endpoint: set AION_CEN_ENDPOINT "
                "(no network call is made by this unit)")
        body = json.dumps(self.request_body(payload)).encode()
        request = urllib.request.Request(
            self.endpoint.rstrip("/") + "/v1/chat/completions", data=body,
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(request, timeout=self.timeout) as reply:
            data = json.loads(reply.read().decode())
        return self.parse_reply(data["choices"][0]["message"]["content"])


def make_backend(which: str = "fake", **kwargs: Any) -> CenBackend:
    """``"fake"`` (the gate's backend) or ``"sensenova"`` (code only)."""
    if which == "fake":
        return FakeCen()
    if which == "sensenova":
        return SenseNovaCen(**kwargs)
    raise CenError(f"unknown CEN backend {which!r}")
