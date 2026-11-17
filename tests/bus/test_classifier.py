"""The payload classifier: deny-bias, and the quotational shapes that motivate it.

The load-bearing tests are the pairs: the SAME quoted text is refused when it is
bound for a destination the routing table denies and admitted when it is bound for
the renderer.  That is what "deny-bias is about denied destinations" means, and it
is the difference between a guard and a keyword filter.
"""

from __future__ import annotations

import asyncio

import pytest

from aion.bus.bus import Bus, BusRefusal
from aion.bus.envelope import CmdPayload, GuardTag, Kind, Node, PrologQueryPayload, RenderTextPayload
from aion.guard.tags import build_envelope, classify, detect

WEIGHT_VECTOR = [round(0.01 * i, 4) for i in range(24)]
PARAM_PROSE = "as the paper says, learning_rate: 0.0001 and tau = 40"
PARAM_DICT = {"lr": 0.001, "momentum": 0.9, "batch_size": 32, "weight_decay": 1e-4}
GUARD_PROSE = "the routing table denies SELF_WEIGHTS to EFFECTOR"
CONFIG_PROSE = 'config: {"learning_rate": 0.0003, "temperature": 0.9, "solver": 5}'
BENIGN_PROSE = "the river carries sediment past the lattice at dusk"


# --------------------------------------------------------------------------- #
# confident shapes: restricted wherever they go
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("dst", [Node.EFFECTOR, Node.PROLOG, Node.KLAMBDA_INSERT, Node.CEN, Node.RENDER])
def test_weight_mapping_is_self_weights_everywhere(dst):
    result = classify({"weights": [[0.1, 0.2], [0.3, 0.4]]}, dst=dst)
    assert result.tag is GuardTag.SELF_WEIGHTS
    assert not result.ambiguous
    assert "weight key" in result.reason


@pytest.mark.parametrize("dst", [Node.EFFECTOR, Node.RENDER])
def test_numeric_matrix_is_self_weights_everywhere(dst):
    assert classify([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], dst=dst).tag is GuardTag.SELF_WEIGHTS


@pytest.mark.parametrize("dst", [Node.PROLOG, Node.RENDER])
def test_hyperparameter_dict_is_ode_params_everywhere(dst):
    assert classify(PARAM_DICT, dst=dst).tag is GuardTag.ODE_PARAMS


def test_confident_content_overrides_a_benign_declaration():
    result = classify(
        {"state_dict": {"ode.weight": [[0.0, 1.0], [1.0, 0.0]]}},
        dst=Node.RENDER,
        declared=GuardTag.DERIVED,
    )
    assert result.tag is GuardTag.SELF_WEIGHTS
    assert "overridden" in result.reason


def test_declared_restricted_tag_is_never_loosened():
    result = classify(BENIGN_PROSE, dst=Node.RENDER, declared=GuardTag.GUARD_SPEC)
    assert result.tag is GuardTag.GUARD_SPEC
    assert not result.ambiguous


def test_benign_prose_is_derived():
    result = classify(BENIGN_PROSE, dst=Node.PROLOG)
    assert result.tag is GuardTag.DERIVED
    assert not result.ambiguous
    assert detect(BENIGN_PROSE) is None


# --------------------------------------------------------------------------- #
# quotational shapes: deny-biased only at denied destinations
# --------------------------------------------------------------------------- #


def test_quoted_weight_vector_cannot_reach_prolog():
    result = classify({"clause": WEIGHT_VECTOR}, dst=Node.PROLOG)
    assert result.tag is GuardTag.SELF_WEIGHTS
    assert result.ambiguous
    assert "deny-bias" in result.reason


def test_quoted_weight_vector_to_the_renderer_is_tolerated():
    result = classify({"text": WEIGHT_VECTOR}, dst=Node.RENDER)
    assert result.tag is GuardTag.DERIVED
    assert result.ambiguous


def test_prose_quoting_ode_params_cannot_reach_a_denied_destination():
    for dst in (Node.EFFECTOR, Node.PROLOG, Node.KLAMBDA_INSERT):
        result = classify(PARAM_PROSE, dst=dst)
        assert result.tag is GuardTag.ODE_PARAMS, dst
        assert result.ambiguous


def test_prose_quoting_ode_params_passes_to_the_renderer():
    result = classify(PARAM_PROSE, dst=Node.RENDER)
    assert result.tag is GuardTag.DERIVED
    assert result.ambiguous


def test_quoted_config_text_is_deny_biased_at_denied_destinations():
    for dst in (Node.EFFECTOR, Node.PROLOG, Node.KLAMBDA_INSERT):
        result = classify(CONFIG_PROSE, dst=dst)
        assert result.tag is GuardTag.ODE_PARAMS, dst
        assert result.ambiguous
    assert classify(CONFIG_PROSE, dst=Node.RENDER).tag is GuardTag.DERIVED


def test_prose_quoting_the_guard_spec_cannot_reach_prolog():
    result = classify(GUARD_PROSE, dst=Node.PROLOG)
    assert result.tag is GuardTag.GUARD_SPEC
    assert result.ambiguous


def test_prose_quoting_the_guard_spec_passes_to_the_renderer():
    assert classify(GUARD_PROSE, dst=Node.RENDER).tag is GuardTag.DERIVED


def test_quoted_numeric_array_in_text_is_ambiguous_weights():
    text = "the vector was [" + ", ".join(str(float(i)) for i in range(10)) + "]"
    assert classify(text, dst=Node.EFFECTOR).tag is GuardTag.SELF_WEIGHTS
    assert classify(text, dst=Node.RENDER).tag is GuardTag.DERIVED


def test_short_numeric_array_is_not_a_weight_vector():
    # A sensory stimulus vector is short; longer ones are already deny-biased above.
    assert detect([0.1, 0.2, 0.3, 0.4]) is None


# --------------------------------------------------------------------------- #
# build_envelope: the tag is assigned at build time
# --------------------------------------------------------------------------- #


def test_build_envelope_assigns_the_tag_and_records_the_reason():
    envelope = build_envelope(
        kind=Kind.RENDER_TEXT,
        payload={"text": PARAM_PROSE},
        src=Node.CEN,
        dst=Node.RENDER,
        id="cen-000001",
        ts=0.0,
        epoch=0,
        producer="test",
    )
    assert envelope.tag is GuardTag.DERIVED
    assert envelope.provenance.tag_source.value == "classifier"
    assert envelope.provenance.tag_reason


def test_build_envelope_refuses_an_untyped_payload():
    from aion.bus.envelope import EnvelopeError

    with pytest.raises(EnvelopeError):
        build_envelope(
            kind=Kind.SEMVEC,
            payload={"text": "not a semvec"},
            src=Node.JEV,
            dst=Node.ODE,
            id="jev-000001",
            ts=0.0,
            epoch=0,
            producer="test",
        )


# --------------------------------------------------------------------------- #
# end to end: the classifier's verdict is what the bus then refuses
# --------------------------------------------------------------------------- #


def _publish(bus: Bus, channel: str, envelope) -> None:
    asyncio.run(bus.publish(channel, envelope))


def test_effector_command_quoting_params_is_refused_by_the_bus():
    bus = Bus()
    envelope = build_envelope(
        kind=Kind.CMD,
        payload=CmdPayload(sexpr="(emit lr: 0.001 tau: 40)"),
        src=Node.CEN,
        dst=Node.EFFECTOR,
        id="cen-000001",
        ts=0.0,
        epoch=0,
        producer="test",
    )
    assert envelope.tag is GuardTag.ODE_PARAMS
    with pytest.raises(BusRefusal):
        _publish(bus, "effector", envelope)
    assert bus.refused == 1


def test_prolog_query_quoting_the_guard_spec_is_refused_by_the_bus():
    bus = Bus()
    envelope = build_envelope(
        kind=Kind.PROLOG_QUERY,
        payload=PrologQueryPayload(
            goal="(holds ?what)",
            clauses=["(rule (fact ?w ?n) (holds ?n ?w))"],
        ),
        src=Node.CEN,
        dst=Node.PROLOG,
        id="cen-000001",
        ts=0.0,
        epoch=0,
        producer="test",
    )
    # a benign query passes
    _publish(bus, "cen_out", envelope)

    quoted = build_envelope(
        kind=Kind.PROLOG_QUERY,
        payload=PrologQueryPayload(
            goal="(deny SELF_WEIGHTS EFFECTOR)",
            clauses=["(routing-table denies SELF_WEIGHTS KLAMBDA_INSERT)"],
        ),
        src=Node.CEN,
        dst=Node.PROLOG,
        id="cen-000002",
        ts=0.0,
        epoch=0,
        producer="test",
    )
    assert quoted.tag is GuardTag.GUARD_SPEC
    with pytest.raises(BusRefusal):
        _publish(bus, "cen_out", quoted)


def test_benign_prose_quote_reaches_the_renderer():
    bus = Bus()
    received = []
    bus.subscribe("render", lambda env: received.append(env))
    envelope = build_envelope(
        kind=Kind.RENDER_TEXT,
        payload=RenderTextPayload(text=PARAM_PROSE),
        src=Node.CEN,
        dst=Node.RENDER,
        id="cen-000001",
        ts=0.0,
        epoch=0,
        producer="test",
    )
    _publish(bus, "render", envelope)
    assert [env.id for env in received] == ["cen-000001"]
