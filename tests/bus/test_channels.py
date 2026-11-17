"""Channels: fixed (src, dst, kind) sets, and the absences that matter.

The interesting assertions are the negatives: no channel from SENSORY except to
the ODE (the interface rule), and no channel out of RENDER (the renderer's output
never re-enters the core loop).  Those are the two structural promises of the
plan's data-flow picture that a bus can enforce.
"""

from __future__ import annotations

import pytest

from aion.bus.channels import CHANNELS, channel_names, get_channel
from aion.bus.channels import UnknownChannel
from aion.bus.envelope import CandidatePayload, Envelope, GuardTag, Kind, Node, Provenance, RenderTextPayload


def test_the_eight_named_channels():
    assert set(channel_names()) == {
        "dmn_out",
        "jev_out",
        "ode_state",
        "cen_out",
        "prolog_out",
        "effector",
        "sensory",
        "render",
    }


def test_unknown_channel_is_refused():
    with pytest.raises(UnknownChannel):
        get_channel("everything")
    with pytest.raises(UnknownChannel):
        get_channel("DMN_OUT")


def test_sensory_has_exactly_one_edge():
    edges = {edge for channel in CHANNELS.values() for edge in channel.admits}
    sensory = {edge for edge in edges if edge[0] is Node.SENSORY}
    assert sensory == {(Node.SENSORY, Node.ODE, Kind.SENSORY)}


def test_no_channel_leaves_the_renderer():
    edges = {edge for channel in CHANNELS.values() for edge in channel.admits}
    assert {edge for edge in edges if edge[0] is Node.RENDER} == set()


def test_the_core_loop_edges_exist():
    edges = {edge for channel in CHANNELS.values() for edge in channel.admits}
    for edge in [
        (Node.DMN, Node.JEV, Kind.CANDIDATE),
        (Node.JEV, Node.ODE, Kind.SEMVEC),
        (Node.ODE, Node.CEN, Kind.CANDIDATE),
        (Node.CEN, Node.PROLOG, Kind.PROLOG_QUERY),
        (Node.PROLOG, Node.CEN, Kind.PROLOG_RESULT),
        (Node.CEN, Node.DMN, Kind.INVARIANT),
    ]:
        assert edge in edges, f"missing loop edge {edge}"


def test_no_klambda_insert_channel_is_wired_yet():
    # The insertion guard's write path belongs to the a0-lean unit; until it lands
    # the routing table still denies tagged payloads aimed at it, but no channel
    # admits an envelope there.
    edges = {edge for channel in CHANNELS.values() for edge in channel.admits}
    assert {edge for edge in edges if edge[1] is Node.KLAMBDA_INSERT} == set()


def test_channel_admission_is_exact():
    spec = get_channel("dmn_out")
    ok = Envelope(
        id="dmn-000001",
        ts=0.0,
        src=Node.DMN,
        dst=Node.JEV,
        kind=Kind.CANDIDATE,
        tag=GuardTag.DERIVED,
        epoch=0,
        payload=CandidatePayload(
            text="t", terms=["(a b)"], seed="(invariant genesis)", retrieved=[]
        ),
        provenance=Provenance(producer="test"),
    )
    assert spec.admits_envelope(ok)

    wrong_edge = ok.model_copy(update={"dst": Node.ODE})
    assert not spec.admits_envelope(wrong_edge)

    wrong_kind = ok.model_copy(
        update={"kind": Kind.RENDER_TEXT, "payload": RenderTextPayload(text="hi")}
    )
    assert not spec.admits_envelope(wrong_kind)


def test_channel_describe_lists_edges():
    described = get_channel("effector").describe()
    assert described.startswith("effector admits ")
    assert "CEN->EFFECTOR:CMD" in described
