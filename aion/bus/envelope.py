"""Typed envelopes: the only thing that crosses a subsystem boundary.

Everything about an envelope is typed, and "untyped" is a construction-time
failure rather than a log line:

* ``kind`` is a :class:`Kind` (a small, explicit payload registry);
* ``payload`` is validated against that kind's model -- a CANDIDATE payload on a
  SEMVEC envelope is refused, not coerced;
* ``tag`` is a :class:`GuardTag` -- the typo guard lives here, so a payload
  claiming ``SELF_WEIGHTES`` is not a tag at all and cannot be routed;
* ``src``/``dst`` are :class:`Node` values, so a destination the guard does not
  know is refused rather than admitted by default.

The s-expression reader below exists because two payload kinds are formal terms
(``INVARIANT`` must be a *ground* s-expr, ``CMD`` must be one at all).  The
reader is deliberately small: parentheses, atoms, double-quoted strings.  It is
the bus's syntax check, not the insertion validator -- the insertion validator
is the Lean-compiled binary owned by the a0-lean unit, and duplicating its job
here would be the "checker that is not itself checked" the plan rules out.
"""

from __future__ import annotations

import re
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class EnvelopeError(ValueError):
    """An envelope could not be typed."""


# --------------------------------------------------------------------------- #
# Endpoints and tags
# --------------------------------------------------------------------------- #


class Node(StrEnum):
    """A subsystem that can send or receive an envelope."""

    DMN = "DMN"
    JEV = "JEV"
    ODE = "ODE"
    CEN = "CEN"
    PROLOG = "PROLOG"
    MEM = "MEM"
    SENSORY = "SENSORY"
    EFFECTOR = "EFFECTOR"
    RENDER = "RENDER"
    KLAMBDA_INSERT = "KLAMBDA_INSERT"


class GuardTag(StrEnum):
    """What the payload *is*, as far as the routing guard is concerned.

    ``SELF_WEIGHTS`` is spelled exactly that way.  A misspelling is not a tag,
    which is the point: the enum member is the guard's only vocabulary.
    """

    SELF_WEIGHTS = "SELF_WEIGHTS"
    ODE_PARAMS = "ODE_PARAMS"
    GUARD_SPEC = "GUARD_SPEC"
    EXTERNAL = "EXTERNAL"
    DERIVED = "DERIVED"
    INVARIANT = "INVARIANT"


class Kind(StrEnum):
    """Payload kinds.  Every kind has exactly one payload model."""

    CANDIDATE = "CANDIDATE"
    SEMVEC = "SEMVEC"
    GATE_DECISION = "GATE_DECISION"
    INVARIANT = "INVARIANT"
    CMD = "CMD"
    RENDER_TEXT = "RENDER_TEXT"
    SENSORY = "SENSORY"
    PROLOG_QUERY = "PROLOG_QUERY"
    PROLOG_RESULT = "PROLOG_RESULT"
    PROLOG_ASSERT = "PROLOG_ASSERT"
    PROLOG_RETRACT = "PROLOG_RETRACT"


class Route(StrEnum):
    DMN = "DMN"
    CEN = "CEN"


class TagSource(StrEnum):
    DECLARED = "declared"
    CLASSIFIER = "classifier"


# --------------------------------------------------------------------------- #
# The s-expression reader (syntax only)
# --------------------------------------------------------------------------- #

_VAR_RE = re.compile(r"^[A-Z][A-Za-z0-9_\-]*$")


class SExprError(ValueError):
    """A string is not exactly one well-formed s-expression."""


class Quoted(str):
    """A double-quoted string literal inside an s-expression.

    It is a ``str`` so callers can read it as text, but it is never a variable:
    ``?x`` quoted is data, not a binding site.
    """

    __slots__ = ()


_OPEN, _CLOSE, _QUOTE = "(", ")", '"'


def _tokenize(text: str) -> list[Any]:
    tokens: list[Any] = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch.isspace():
            i += 1
            continue
        if ch == _OPEN or ch == _CLOSE:
            tokens.append(ch)
            i += 1
            continue
        if ch == _QUOTE:
            end = text.find(_QUOTE, i + 1)
            if end < 0:
                raise SExprError("unterminated string literal")
            tokens.append(Quoted(text[i + 1 : end]))
            i = end + 1
            continue
        start = i
        while i < n and not text[i].isspace() and text[i] not in (_OPEN, _CLOSE, _QUOTE):
            i += 1
        tokens.append(text[start:i])
    return tokens


def parse_sexpr(text: str) -> Any:
    """Parse exactly one s-expression into nested lists of atoms.

    An atom stays a ``str``; a string literal becomes :class:`Quoted`; a list is
    a Python ``list``.  Raises :class:`SExprError` otherwise.
    """

    if not isinstance(text, str):
        raise SExprError(f"s-expression must be a string, got {type(text).__name__}")
    tokens = _tokenize(text)
    if not tokens:
        raise SExprError("empty s-expression")

    top: list[Any] = []
    stack: list[list[Any]] = []
    for tok in tokens:
        if tok == _OPEN:
            stack.append([])
        elif tok == _CLOSE:
            if not stack:
                raise SExprError("unbalanced closing parenthesis")
            done = stack.pop()
            (stack[-1] if stack else top).append(done)
        elif stack:
            stack[-1].append(tok)
        else:
            top.append(tok)
    if stack:
        raise SExprError("unbalanced opening parenthesis")
    if len(top) != 1:
        raise SExprError(f"expected exactly one s-expression, found {len(top)}")
    return top[0]


def is_ground(sexpr: Any) -> bool:
    """True if no binding site occurs: no ``?var`` and no Shen-style ``Var``."""

    if isinstance(sexpr, list):
        return all(is_ground(item) for item in sexpr)
    if isinstance(sexpr, Quoted):
        return True
    return not (sexpr.startswith("?") or _VAR_RE.match(sexpr) is not None)


def require_sexpr(text: str, *, ground: bool, what: str) -> str:
    """Validate ``text`` as one s-expression, optionally ground, and return it."""

    try:
        parsed = parse_sexpr(text)
    except SExprError as exc:
        raise ValueError(f"{what} is not a well-formed s-expression: {exc}") from exc
    if ground and not is_ground(parsed):
        raise ValueError(f"{what} must be ground (no variables): {text!r}")
    return text


# --------------------------------------------------------------------------- #
# Payload models
# --------------------------------------------------------------------------- #

_FROZEN = ConfigDict(extra="forbid", frozen=True)


class Provenance(BaseModel):
    """Where an envelope came from, and how its tag was decided."""

    model_config = _FROZEN

    producer: str = Field(min_length=1)
    parents: tuple[str, ...] = ()
    tag_source: TagSource = TagSource.DECLARED
    tag_reason: str | None = None


class CandidatePayload(BaseModel):
    """A DMN emission: associative PROSE, and nothing formal.

    The DMN proposes text.  There is deliberately no ``terms`` field: the
    generator is associative, and the formal reading of what it said is the
    CEN's job (``cen.translate`` canonicalises the prose and builds the goal
    itself).  A terms channel would let the generator, which is the part of the
    loop that cannot be trusted with the guard's vocabulary, hand the reducer
    its assumptions -- and it did, until this unit removed it: the reach rule
    asserted whatever tag the DMN declared beside a prose that need not say it.
    """

    model_config = _FROZEN

    text: str
    seed: str
    retrieved: list[int]


class SemVecPayload(BaseModel):
    """The Judge's calibrated read: three probabilities and a confidence."""

    model_config = _FROZEN

    novelty: float = Field(ge=0.0, le=1.0)
    relevance: float = Field(ge=0.0, le=1.0)
    safety: float = Field(ge=0.0, le=1.0)
    conf: float = Field(gt=0.0, lt=1.0)


class GateDecisionPayload(BaseModel):
    """The ODE regulator's tick-boundary readout."""

    model_config = _FROZEN

    g: float = Field(ge=0.0, le=1.0)
    tau_ms: float = Field(ge=0.0)
    route: Route
    flush: list[int]
    sensory_mask: bool


class InvariantPayload(BaseModel):
    """The macro-loop edge: a ground s-expr and nothing else."""

    model_config = _FROZEN

    sexpr: str

    @field_validator("sexpr")
    @classmethod
    def _ground(cls, value: str) -> str:
        return require_sexpr(value, ground=True, what="invariant")


class CmdPayload(BaseModel):
    """An effector command: an s-expr from the guarded klambda function table."""

    model_config = _FROZEN

    sexpr: str

    @field_validator("sexpr")
    @classmethod
    def _well_formed(cls, value: str) -> str:
        return require_sexpr(value, ground=False, what="command")


class RenderTextPayload(BaseModel):
    model_config = _FROZEN

    text: str


class SensoryPayload(BaseModel):
    """An encoded stimulus.  The bus carries it; only the ODE may gate it."""

    model_config = _FROZEN

    stimulus: list[float]
    payload: dict[str, Any] | str | None = None


class PrologQueryPayload(BaseModel):
    model_config = _FROZEN

    goal: str
    clauses: list[str]

    @field_validator("goal")
    @classmethod
    def _goal_sexpr(cls, value: str) -> str:
        return require_sexpr(value, ground=False, what="prolog goal")

    @field_validator("clauses")
    @classmethod
    def _clause_sexprs(cls, value: list[str]) -> list[str]:
        for clause in value:
            require_sexpr(clause, ground=False, what="prolog clause")
        return value


class PrologResultPayload(BaseModel):
    model_config = _FROZEN

    ok: bool
    bindings: dict[str, str]
    proof: list[str]


class PrologAssertPayload(BaseModel):
    model_config = _FROZEN

    clauses: list[str]
    epoch: int = Field(ge=0)

    @field_validator("clauses")
    @classmethod
    def _clause_sexprs(cls, value: list[str]) -> list[str]:
        for clause in value:
            require_sexpr(clause, ground=False, what="asserted clause")
        return value


class PrologRetractPayload(BaseModel):
    model_config = _FROZEN

    goal: str
    epoch: int = Field(ge=0)

    @field_validator("goal")
    @classmethod
    def _goal_sexpr(cls, value: str) -> str:
        return require_sexpr(value, ground=False, what="retracted goal")


PAYLOAD_MODELS: dict[Kind, type[BaseModel]] = {
    Kind.CANDIDATE: CandidatePayload,
    Kind.SEMVEC: SemVecPayload,
    Kind.GATE_DECISION: GateDecisionPayload,
    Kind.INVARIANT: InvariantPayload,
    Kind.CMD: CmdPayload,
    Kind.RENDER_TEXT: RenderTextPayload,
    Kind.SENSORY: SensoryPayload,
    Kind.PROLOG_QUERY: PrologQueryPayload,
    Kind.PROLOG_RESULT: PrologResultPayload,
    Kind.PROLOG_ASSERT: PrologAssertPayload,
    Kind.PROLOG_RETRACT: PrologRetractPayload,
}


def payload_of_kind(kind: Kind, payload: Any) -> BaseModel:
    """Validate ``payload`` against ``kind``'s model, or raise :class:`EnvelopeError`."""

    model = PAYLOAD_MODELS.get(kind) if isinstance(kind, Kind) else None
    if model is None:
        raise EnvelopeError(f"unknown payload kind: {kind!r}")
    if isinstance(payload, model):
        return payload
    try:
        return model.model_validate(payload)
    except Exception as exc:  # pydantic.ValidationError and friends
        raise EnvelopeError(f"payload does not validate as {Kind(kind).value}: {exc}") from exc


# --------------------------------------------------------------------------- #
# The envelope
# --------------------------------------------------------------------------- #


class Envelope(BaseModel):
    """One typed, tagged message.  Immutable by construction."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1)
    ts: float = Field(ge=0.0)
    src: Node
    dst: Node
    kind: Kind
    tag: GuardTag
    epoch: int = Field(ge=0)
    payload: Any
    provenance: Provenance

    @model_validator(mode="after")
    def _payload_matches_kind(self) -> "Envelope":
        # The payload field is `Any` only so that the registry, not a union of
        # every payload model, decides what is legal for this kind.  After this
        # validator the field always holds a validated payload model instance.
        parsed = payload_of_kind(self.kind, self.payload)
        object.__setattr__(self, "payload", parsed)
        return self


def envelope_dump(envelope: Envelope) -> dict[str, Any]:
    """A JSON-ready, deterministic view of an envelope (used for hashing)."""

    return {
        "id": envelope.id,
        "ts": envelope.ts,
        "src": envelope.src.value,
        "dst": envelope.dst.value,
        "kind": envelope.kind.value,
        "tag": envelope.tag.value,
        "epoch": envelope.epoch,
        "payload": envelope.payload.model_dump(mode="json"),
        "provenance": envelope.provenance.model_dump(mode="json"),
    }
