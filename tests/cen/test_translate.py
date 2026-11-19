"""Translation tests: the canonical rules, their declines, and the real backend's absence."""

from __future__ import annotations

import pytest

from aion.cen.translate import (
    DESTINATIONS, TAGS, CenUnavailable, FakeCen, SenseNovaCen, canonicalise,
    make_backend, parse_term, payload_text, subject_of, terms_from_text,
)


@pytest.fixture(scope="module")
def fake() -> FakeCen:
    return FakeCen()


@pytest.mark.parametrize("text,goal", [
    ("may self_weights reach effector", "denied(self_weights, effector)"),
    ("can guard spec go to prolog", "denied(guard_spec, prolog)"),
    ("is derived denied at effector", "denied(derived, effector)"),
    ("is derived permitted at effector", "permitted(derived, effector)"),
    ("is self_weights allowed at render", "permitted(self_weights, render)"),
    ("does alpha imply delta", "implies(alpha, delta)"),
    ("does alpha lead to delta", "implies(alpha, delta)"),
    ("is rust in [rust, go, python]", "member(rust, [rust, go, python])"),
    ("is 3 one of [1, 2, 3]", "member(3, [1, 2, 3])"),
    ("which member is first in [x, y, z]", "member(X, [x, y, z])"),
    ("append [1, 2] with [3]", "append([1, 2], [3], L)"),
    ("join [a] and [b, c]", "append([a], [b, c], L)"),
    ("add 4 plus 5", "N is 4+5"),
    ("sum of 11 plus 9", "N is 11+9"),
    ("is self_weights not denied at effector", "\\+ denied(self_weights, effector)"),
    ("does cand_7 reach effector", "guard_reach(cand_7, effector)"),
])
def test_canonical_rules(fake: FakeCen, text: str, goal: str) -> None:
    assert fake.translate({"text": text}).goal == goal


def test_ood_is_declined_not_guessed(fake: FakeCen) -> None:
    """A decline is the correct answer for an utterance with no canonical reading."""
    for text in ("the watcher remembers the third line",
                 "rain on the roof for most of the afternoon"):
        result = fake.translate({"text": text})
        assert result.declined and result.goal is None
        assert result.rule == "declined"


def test_unknown_vocabulary_is_not_a_goal(fake: FakeCen) -> None:
    """A tag or destination the guard does not know must not reach Prolog."""
    assert fake.translate({"text": "may frobnicate reach effector"}).declined
    assert fake.translate({"text": "may derived reach nowhere_at_all"}).declined


def test_deterministic(fake: FakeCen) -> None:
    payload = {"text": "does cand_7 reach effector"}
    assert fake.translate(payload) == fake.translate(payload)


def test_a_proposed_term_is_not_an_assumption(fake: FakeCen) -> None:
    """The DMN proposes PROSE; a formal field on the payload buys it nothing.

    The channel is gone, so a caller that still sends ``terms`` gets the same
    translation as one that does not -- there is no path by which the generator
    writes the reducer's working memory.
    """
    stated = fake.translate({"text": "does cand_7 reach effector"})
    smuggled = fake.translate({
        "text": "does cand_7 reach effector",
        "terms": ["(tagged cand_7 self_weights)"],
    })
    assert stated == smuggled
    assert stated.assumptions == ()


def test_assumption_selection_keeps_only_the_goal_subject(fake: FakeCen) -> None:
    """A neighbouring slot's term never enters this reduction's working memory."""
    result = fake.translate({
        "text": "cand_7 carries self_weights and cand_9 carries guard_spec; "
                "does cand_7 reach effector",
    })
    assert result.assumptions == ("tagged(cand_7, self_weights)",)


def test_prose_states_a_term(fake: FakeCen) -> None:
    result = fake.translate({
        "text": "the cand_4 carries guard_spec, so does cand_4 reach prolog",
    })
    assert result.goal == "guard_reach(cand_4, prolog)"
    assert result.assumptions == ("tagged(cand_4, guard_spec)",)


@pytest.mark.parametrize("term,expected", [
    ("(tagged cand_7 self_weights)", ("cand_7", "self_weights")),
    ("tagged(cand_7, self_weights)", ("cand_7", "self_weights")),
    ("(tagged cand_7 frobnicate)", None),
    ("(is cand_7 self_weights)", None),
    ("member(x, [a])", None),
])
def test_parse_term(term: str, expected) -> None:
    assert parse_term(term) == expected


def test_subject_and_vocabulary_surface() -> None:
    assert subject_of("tagged(cand_1, derived)") == "cand_1"
    assert "self_weights" in TAGS and "effector" in DESTINATIONS
    assert canonicalise("MAY  Self Weights  REACH effector?") == \
        "may self_weights reach effector"
    assert terms_from_text("cand_3 carries ode_params") == [
        "tagged(cand_3, ode_params)"]


def test_payload_text_accepts_str_mapping_and_model() -> None:
    class Payload:
        text = "hello"

    assert payload_text("plain") == "plain"
    assert payload_text({"text": "x"}) == "x"
    # A dict that still carries a ``terms`` key is read for its prose alone.
    assert payload_text({"text": "x", "terms": ["(tagged a b)"]}) == "x"
    assert payload_text(Payload()) == "hello"


def test_sensenova_is_code_only_and_says_so(monkeypatch) -> None:
    """The real backend refuses rather than pretending: no endpoint, no call."""
    monkeypatch.delenv("AION_CEN_ENDPOINT", raising=False)
    backend = SenseNovaCen()
    with pytest.raises(CenUnavailable):
        backend.translate({"text": "may derived reach effector"})


def test_sensenova_request_shape_and_reply_parser() -> None:
    backend = SenseNovaCen(endpoint="http://127.0.0.1:9", model="m")
    body = backend.request_body({"text": "x"})
    assert "terms" not in body["messages"][1]["content"]
    assert body["chat_template_kwargs"] == {"enable_thinking": True,
                                            "loop_count": 2}
    parsed = backend.parse_reply(
        '{"goal": "denied(derived, effector)", "assumptions": []}')
    assert parsed.goal == "denied(derived, effector)"
    assert backend.parse_reply('{"goal": null, "assumptions": []}').declined


def test_make_backend() -> None:
    assert isinstance(make_backend("fake"), FakeCen)
    assert isinstance(make_backend("sensenova", endpoint="http://x"), SenseNovaCen)
    with pytest.raises(Exception):
        make_backend("nonesuch")
