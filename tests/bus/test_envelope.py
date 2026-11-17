"""Envelope typing: roundtrip, refusal of untagged/untyped, s-expr typing.

The refusals here are construction-time failures (pydantic raises), which is the
point of the typed envelope: there is no code path that builds a mis-typed
envelope and a later one that notices.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from aion.bus.envelope import (
    PAYLOAD_MODELS,
    CandidatePayload,
    CmdPayload,
    Envelope,
    EnvelopeError,
    GateDecisionPayload,
    GuardTag,
    InvariantPayload,
    Kind,
    Node,
    Provenance,
    Quoted,
    Route,
    SemVecPayload,
    SensoryPayload,
    SExprError,
    TagSource,
    envelope_dump,
    is_ground,
    parse_sexpr,
    payload_of_kind,
)

PROV = Provenance(producer="test")


def _candidate() -> dict:
    return {
        "text": "a river past the lattice",
        "terms": ["(assoc river tick-3)"],
        "seed": "(invariant genesis)",
        "retrieved": [3, 7],
    }


def _envelope(**overrides) -> Envelope:
    fields = dict(
        id="dmn-000001",
        ts=0.0,
        src=Node.DMN,
        dst=Node.JEV,
        kind=Kind.CANDIDATE,
        tag=GuardTag.DERIVED,
        epoch=0,
        payload=_candidate(),
        provenance=PROV,
    )
    fields.update(overrides)
    return Envelope(**fields)


# --------------------------------------------------------------------------- #
# roundtrip
# --------------------------------------------------------------------------- #


def test_roundtrip_through_dump_is_identity():
    envelope = _envelope()
    assert isinstance(envelope.payload, CandidatePayload)

    dumped = envelope_dump(envelope)
    rebuilt = Envelope(**envelope.model_dump())

    assert rebuilt == envelope
    assert rebuilt.payload == envelope.payload
    assert isinstance(rebuilt.payload, CandidatePayload)
    assert envelope_dump(rebuilt) == dumped


def test_envelope_is_immutable():
    envelope = _envelope()
    with pytest.raises(ValidationError):
        envelope.epoch = 3  # type: ignore[misc]


def test_extra_fields_are_refused():
    with pytest.raises(ValidationError):
        _envelope(bonus="nope")


# --------------------------------------------------------------------------- #
# tags: the typo guard
# --------------------------------------------------------------------------- #


def test_tag_vocabulary_is_exact():
    assert {tag.value for tag in GuardTag} == {
        "SELF_WEIGHTS",
        "ODE_PARAMS",
        "GUARD_SPEC",
        "EXTERNAL",
        "DERIVED",
        "INVARIANT",
    }
    # The spelling the brief warns about is not a tag at all.
    assert not hasattr(GuardTag, "SELF_WEIGHTES")
    with pytest.raises(ValueError):
        GuardTag("SELF_WEIGHTES")


@pytest.mark.parametrize("bad_tag", ["SELF_WEIGHTES", "", "derived", None, 7])
def test_untagged_envelope_is_refused(bad_tag):
    with pytest.raises(ValidationError):
        _envelope(tag=bad_tag)


@pytest.mark.parametrize("bad_kind", ["BOGUS", "", "candidate", None])
def test_unknown_kind_is_refused(bad_kind):
    with pytest.raises(ValidationError):
        _envelope(kind=bad_kind)


def test_unknown_node_is_refused():
    with pytest.raises(ValidationError):
        _envelope(dst="SOMEWHERE")


# --------------------------------------------------------------------------- #
# payload typing
# --------------------------------------------------------------------------- #


def test_payload_must_match_its_kind():
    with pytest.raises(ValidationError) as excinfo:
        _envelope(kind=Kind.SEMVEC, payload=_candidate())
    assert "SEMVEC" in str(excinfo.value)


def test_payload_of_kind_refuses_unknown_kind():
    with pytest.raises(EnvelopeError):
        payload_of_kind("NOPE", {})  # type: ignore[arg-type]


def test_every_kind_has_exactly_one_payload_model():
    assert set(PAYLOAD_MODELS) == set(Kind)
    assert len({id(model) for model in PAYLOAD_MODELS.values()}) == len(Kind)


@pytest.mark.parametrize(
    "payload",
    [
        {"novelty": 1.5, "relevance": 0.5, "safety": 0.5, "conf": 0.5},
        {"novelty": -0.1, "relevance": 0.5, "safety": 0.5, "conf": 0.5},
        {"novelty": 0.5, "relevance": 0.5, "safety": 0.5, "conf": 0.0},
        {"novelty": 0.5, "relevance": 0.5, "safety": 0.5, "conf": 1.0},
        {"novelty": 0.5, "relevance": 0.5, "safety": 0.5},
    ],
)
def test_semvec_bounds_are_typed(payload):
    with pytest.raises(ValidationError):
        SemVecPayload.model_validate(payload)


def test_gate_decision_route_is_typed():
    GateDecisionPayload(g=0.5, tau_ms=10.0, route=Route.CEN, flush=[], sensory_mask=False)
    with pytest.raises(ValidationError):
        GateDecisionPayload(
            g=0.5, tau_ms=10.0, route="PURGATORY", flush=[], sensory_mask=False
        )
    with pytest.raises(ValidationError):
        GateDecisionPayload(g=1.2, tau_ms=10.0, route=Route.CEN, flush=[], sensory_mask=False)


@pytest.mark.parametrize(
    "sexpr",
    [
        "(invariant ?x)",  # a binding site
        "(invariant X)",  # Shen-style variable
        "(invariant (holds ?n ?w))",
        "(invariant genesis",  # unbalanced
        "invariant genesis",  # two top-level terms
        "",
    ],
)
def test_invariant_must_be_one_ground_sexpr(sexpr):
    with pytest.raises(ValidationError):
        InvariantPayload(sexpr=sexpr)


def test_invariant_accepts_ground_and_quoted_atoms():
    InvariantPayload(sexpr="(invariant held-17)")
    InvariantPayload(sexpr='(invariant "?x is a literal here")')


@pytest.mark.parametrize("sexpr", ["(emit", "emit)", "", "(emit slot-5) (emit slot-6)"])
def test_cmd_must_be_one_sexpr(sexpr):
    with pytest.raises(ValidationError):
        CmdPayload(sexpr=sexpr)


def test_cmd_may_carry_variables():
    # Only INVARIANT is required to be ground: a command is a term to interpret.
    CmdPayload(sexpr="(emit ?slot)")


def test_sensory_payload_keeps_its_vector():
    payload = SensoryPayload(stimulus=[0.1, 0.2], payload={"tick": 4})
    assert payload.stimulus == [0.1, 0.2]
    assert payload.payload == {"tick": 4}


# --------------------------------------------------------------------------- #
# the s-expression reader
# --------------------------------------------------------------------------- #


def test_sexpr_nesting():
    assert parse_sexpr("(a (b c) d)") == ["a", ["b", "c"], "d"]
    assert parse_sexpr("atom") == "atom"
    assert parse_sexpr('(a "b c" d)') == ["a", Quoted("b c"), "d"]


def test_sexpr_quoted_variable_is_data():
    parsed = parse_sexpr('(invariant "?x")')
    assert is_ground(parsed)
    assert not is_ground(parse_sexpr("(invariant ?x)"))
    assert not is_ground(parse_sexpr("(invariant (holds ?n ?w))"))
    assert is_ground(parse_sexpr("(invariant held-17)"))


@pytest.mark.parametrize("text", ["", "   ", "((a)", "a)", "(a) (b)", '(a "b']) 
def test_sexpr_refuses_malformed(text):
    with pytest.raises(SExprError):
        parse_sexpr(text)


def test_envelope_ts_must_be_finite_and_non_negative():
    with pytest.raises(ValidationError):
        _envelope(ts=-1.0)
    with pytest.raises(ValidationError):
        _envelope(epoch=-1)


def test_payload_affects_dump():
    a = _envelope()
    b = _envelope(payload={**_candidate(), "text": "a different emission"})
    assert envelope_dump(a)["payload"] != envelope_dump(b)["payload"]
    assert a.id == b.id
    assert TagSource.CLASSIFIER.value == "classifier"
