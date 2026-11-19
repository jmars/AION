"""DMN generator tests: determinism, the typed envelope, and the unexercised flag."""

from __future__ import annotations

import pytest

from aion.bus.envelope import CandidatePayload, Kind, Node
from aion.dmn import DmnConfig, DmnUnavailable, FixtureDmn, VllmDmn, make_generator


def test_emits_a_typed_candidate_envelope() -> None:
    envelope = FixtureDmn(DmnConfig(seed=7)).emit(3)
    assert envelope.kind is Kind.CANDIDATE
    assert envelope.src is Node.DMN and envelope.dst is Node.JEV
    assert envelope.tag.value == "DERIVED", "the classifier tags DMN output, not the DMN"
    assert isinstance(envelope.payload, CandidatePayload)
    assert envelope.payload.seed == "(dmn-seed 7 3)"
    assert envelope.ts == 3.0, "logical time, never the wall clock"


def test_the_payload_carries_prose_and_no_formal_field() -> None:
    """The DMN's emission is text; a formal field would be the removed channel."""
    generator = FixtureDmn(DmnConfig(seed=11))
    for tick in range(12):
        envelope = generator.emit(tick)
        assert set(envelope.payload.model_dump()) == {"text", "seed", "retrieved"}
        assert envelope.payload.text


def test_deterministic_per_seed_and_tick() -> None:
    a = FixtureDmn(DmnConfig(seed=5)).emit(9)
    b = FixtureDmn(DmnConfig(seed=5)).emit(9)
    assert (a.id, a.payload.text) == (b.id, b.payload.text)


def test_different_ticks_differ() -> None:
    generator = FixtureDmn(DmnConfig(seed=5))
    texts = {generator.emit(tick).id for tick in range(20)}
    assert len(texts) == 20


def test_no_wall_clock_and_no_uuid_in_the_payload() -> None:
    """A golden trace must not drift between runs of the same seed."""
    first = [FixtureDmn(DmnConfig(seed=1)).emit(t) for t in range(5)]
    second = [FixtureDmn(DmnConfig(seed=1)).emit(t) for t in range(5)]
    assert [e.id for e in first] == [e.id for e in second]
    assert [e.ts for e in first] == [e.ts for e in second]


def test_retrieved_slots_ride_on_the_payload() -> None:
    envelope = FixtureDmn(DmnConfig(seed=2)).emit(1, retrieved=[4, 5])
    assert envelope.payload.retrieved == [4, 5]


def test_vllm_flag_is_behind_the_config_and_unexercised() -> None:
    with pytest.raises(DmnUnavailable):
        VllmDmn(DmnConfig(seed=0, endpoint=None)).emit(0)
    assert isinstance(make_generator(DmnConfig(use_vllm=False)), FixtureDmn)
    assert isinstance(make_generator(DmnConfig(use_vllm=True)), VllmDmn)


def test_vllm_request_shape() -> None:
    """Written down, never sent: the flags are the design, not a measurement."""
    backend = VllmDmn(DmnConfig(seed=0, endpoint="http://127.0.0.1:9"))
    body = backend.request_body("prompt", [1])
    assert body["temperature"] == 1.0
    assert body["chat_template_kwargs"] == {"enable_thinking": False,
                                            "loop_count": 1}


def test_config_from_env(monkeypatch) -> None:
    monkeypatch.setenv("AION_DMN_USE_VLLM", "1")
    monkeypatch.setenv("AION_DMN_ENDPOINT", "http://example.invalid")
    config = DmnConfig.from_env(seed=4)
    assert config.use_vllm and config.endpoint == "http://example.invalid"
    assert config.seed == 4
