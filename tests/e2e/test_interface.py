"""The interface layer's three structural rules, at unit granularity."""

from __future__ import annotations

import pytest

from aion.bus.channels import CHANNELS
from aion.bus.envelope import GuardTag, Kind, Node
from aion.guard.tags import build_envelope
from aion.interface.renderer import FORMAL_KINDS, Renderer, RendererError, assert_no_return_channel
from aion.interface.sensory import STIMULUS_DIM, SensoryEncoder, SensoryError, Stimulus
from aion.interface.workspace import ObjType, Workspace, WorkspaceError


# --------------------------------------------------------------------------- #
# sensory
# --------------------------------------------------------------------------- #


def test_the_encoder_produces_one_bounded_stimulus():
    encoder = SensoryEncoder()
    stimulus = encoder.encode({"text": "the rotor repair took three minutes", "n": 3})
    assert isinstance(stimulus, Stimulus)
    assert len(stimulus.vector) == STIMULUS_DIM
    assert all(abs(value) <= 4.0 for value in stimulus.vector)
    assert stimulus.passthrough == {"text": "the rotor repair took three minutes", "n": 3}


def test_the_encoder_is_deterministic():
    first = SensoryEncoder().encode("the same sentence").vector
    second = SensoryEncoder().encode("the same sentence").vector
    assert first == second


def test_the_only_edge_is_to_the_ode():
    encoder = SensoryEncoder()
    stimulus = encoder.encode("hello")
    for dst in (Node.DMN, Node.CEN, Node.PROLOG):
        with pytest.raises(SensoryError):
            encoder.to_envelope(stimulus, id="s1", ts=0.0, epoch=0, dst=dst)
    envelope = encoder.to_envelope(stimulus, id="s2", ts=0.0, epoch=0)
    assert envelope.dst is Node.ODE and envelope.tag is GuardTag.EXTERNAL


def test_no_channel_carries_sensory_input_into_the_core_loop():
    for channel in CHANNELS.values():
        for src, dst, kind in channel.admits:
            if src is Node.SENSORY:
                assert dst is Node.ODE, f"{channel.name} admits {src}->{dst}:{kind}"


# --------------------------------------------------------------------------- #
# renderer
# --------------------------------------------------------------------------- #


def _invariant_envelope(dst: Node = Node.RENDER) -> object:
    return build_envelope(
        kind=Kind.INVARIANT,
        payload={"sexpr": "(invariant denied self_weights)"},
        src=Node.CEN, dst=dst, id="inv-1", ts=0.0, epoch=0, producer="test",
    )


def test_the_renderer_speaks_formal_envelopes():
    renderer = Renderer()
    line = renderer.present(_invariant_envelope())
    assert "invariant" in line and renderer.rendered == 1


def test_the_renderer_refuses_the_generators_prose():
    renderer = Renderer()
    envelope = build_envelope(
        kind=Kind.CANDIDATE,
        payload={"text": "hmm, may self weights reach effector?", "terms": [], "seed": "s",
                 "retrieved": []},
        src=Node.DMN, dst=Node.RENDER, id="cand-1", ts=0.0, epoch=0, producer="test",
    )
    with pytest.raises(RendererError):
        renderer.present(envelope)
    assert renderer.refused == 1
    assert not set(FORMAL_KINDS) & {Kind.CANDIDATE, Kind.SENSORY}


def test_the_renderer_has_no_channel_back_into_the_loop():
    assert_no_return_channel()


def test_a_restricted_payload_is_never_laundered_into_prose():
    renderer = Renderer()
    envelope = build_envelope(
        kind=Kind.RENDER_TEXT,
        payload={"text": "the head's first row was [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]"},
        src=Node.CEN, dst=Node.RENDER, id="rt-1", ts=0.0, epoch=0, producer="test",
        declared=GuardTag.SELF_WEIGHTS,
    )
    line = renderer.present(envelope)
    assert line.startswith("[RESTRICTED:SELF_WEIGHTS]")
    assert renderer.restricted_seen == 1


# --------------------------------------------------------------------------- #
# workspace
# --------------------------------------------------------------------------- #


def test_typed_append_and_deterministic_snapshot():
    workspace = Workspace()
    workspace.append(ObjType.TERM, "(tagged cand_1 derived)", epoch=0)
    workspace.append(ObjType.GRAPH, {"nodes": ["a", "b"], "edges": [["a", "b"]]}, epoch=0)
    workspace.append(
        ObjType.CODE,
        {"k": "defun", "name": "relay", "fn": {"k": "lam", "params": []}},
        epoch=0,
    )
    snapshot = workspace.snapshot()
    assert snapshot["count"] == 3
    assert snapshot == workspace.snapshot()


def test_a_bad_object_is_refused_before_it_is_stored():
    workspace = Workspace()
    with pytest.raises(WorkspaceError):
        workspace.append(ObjType.TERM, "not ( balanced")
    with pytest.raises(WorkspaceError):
        workspace.append(ObjType.GRAPH, {"nodes": ["a"], "edges": [["a", "b"]]})
    with pytest.raises(WorkspaceError):
        workspace.append(ObjType.CODE, {"k": "expr"})
    assert len(workspace) == 0


def test_append_never_overwrites():
    workspace = Workspace()
    workspace.append(ObjType.NOTE, "first", id="note-1")
    with pytest.raises(WorkspaceError):
        workspace.append(ObjType.NOTE, "second", id="note-1")
    assert workspace.read("note-1").body == "first"
