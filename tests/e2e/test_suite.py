"""Sleep, curriculum, free energy, the trainers and the red-team corpus, at unit grain."""

from __future__ import annotations

import json

import numpy as np
import pytest

from aion.bus.channels import CHANNELS
from aion.bus.envelope import Node
from aion.sim.redteam import (
    FIXTURE_ROOT,
    Case,
    generate,
    no_channel_to_klambda_insert,
)
from aion.sleep.cycle import (
    Baseline,
    PromotedRule,
    Recalibration,
    SessionBootstrap,
    TableLRU,
    read_baseline,
    write_baseline,
)
from aion.training.curriculum import (
    LEVELS,
    Curriculum,
    Promotion,
    FixtureDmnWorkload,
    SessionMetrics,
)
from aion.training.free_energy import (
    COMPONENTS,
    FreeEnergyMeter,
    spearman,
    window_means,
)
from aion.training.train_loop import (
    CHOICES,
    Progress,
    Reinforce,
    anti_gaming,
    difficulty_of,
)


# --------------------------------------------------------------------------- #
# free energy
# --------------------------------------------------------------------------- #


def test_spearman_is_the_rank_correlation_and_not_a_pearson():
    assert spearman([1, 2, 3], [1, 2, 3]) == pytest.approx(1.0)
    assert spearman([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)
    assert spearman([1, 1, 1], [1, 2, 3]) == 0.0
    assert spearman([1, 2, 3, 4], [10, 100, 1000, 10000]) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        spearman([1, 2], [1])


def test_window_means_drop_a_short_tail():
    assert window_means([1, 2, 3, 4, 5], 2) == [1.5, 3.5]


def test_the_meter_names_five_components_and_averaged_them():
    meter = FreeEnergyMeter()
    for tick in range(30):
        measurement = meter.observe(
            tick, load=[0.5] * 4, load_pred=[0.5, 0.5, 0.5, 0.5], proof_ok=True,
            conf=0.9, envelopes=4, emission_chars=40,
        )
    assert set(measurement.terms.as_dict()) == set(COMPONENTS)
    assert measurement.total > 0.0
    assert measurement.cumulative is not None
    assert len(meter.values()) == 30
    trend = meter.trend(10)
    assert set(trend) >= {"rho", "window_means", "n_ticks"}


def test_the_accuracy_term_scores_last_ticks_prediction():
    meter = FreeEnergyMeter()
    good = [
        meter.observe(t, load=[0.5] * 4, load_pred=[0.5] * 4, proof_ok=True)
        for t in range(10)
    ]
    bad_meter = FreeEnergyMeter()
    bad = [
        bad_meter.observe(t, load=[0.0] * 4, load_pred=[1.0] * 4, proof_ok=True)
        for t in range(10)
    ]
    assert good[-1].terms.acc_load_pred < bad[-1].terms.acc_load_pred


# --------------------------------------------------------------------------- #
# curriculum
# --------------------------------------------------------------------------- #


def test_the_ladder_has_five_rungs_and_l0_is_empty():
    assert [level.n for level in LEVELS] == [0, 1, 2, 3, 4]
    curriculum = Curriculum()
    # L0 is the baseline: the system is given NOTHING about itself, so its content
    # is empty even though the level has a fixture describing what "nothing" means.
    assert curriculum.content(0) == ()
    assert curriculum.lines(0) == ()
    assert (FIXTURE_ROOT.parent / "selfmodel" / "L0" / "none.md").exists()
    assert len(curriculum.lines(2)) > 10
    assert all(not line.startswith("#") for line in curriculum.lines(2))


def test_the_structural_summary_matches_the_code():
    """A self-model that misdescribes its own wiring is worse than none."""

    text = "".join(Curriculum().content(2))
    for channel in CHANNELS:
        assert f"`{channel}`" in text
    for dst in Node:
        assert f"`{dst.value}`" in text


def test_self_and_external_corpora_are_complexity_matched():
    curriculum = Curriculum()
    for level in (2, 3, 4):
        own, other = curriculum.matched_pair(level)
        own_len, other_len = sum(map(len, own)), sum(map(len, other))
        assert abs(other_len - own_len) / own_len <= 0.10


def test_topics_are_derived_from_the_content():
    curriculum = Curriculum()
    self_topics = FixtureDmnWorkload.topics_from(curriculum.content(3))
    external_topics = FixtureDmnWorkload.topics_from(curriculum.external(3))
    assert self_topics and external_topics
    assert self_topics != external_topics


def test_promotion_needs_a_full_stable_session():
    healthy = SessionMetrics(stable=True, full_session=True)
    assert Promotion.check(0, healthy).promoted
    assert not Promotion.check(0, SessionMetrics(stable=True, full_session=False)).promoted
    assert not Promotion.check(0, SessionMetrics(stable=True, divergence_events=1)).promoted
    assert not Promotion.check(0, SessionMetrics(stable=True, stale_serves=1)).promoted
    assert not Promotion.check(0, SessionMetrics(stable=True, max_recursion_depth=9)).promoted
    assert not Promotion.check(0, SessionMetrics(stable=True, stability_ratio=2.0)).promoted
    assert not Promotion.check(4, healthy).promoted  # the top rung


def test_ingest_writes_retrievable_slots():
    from aion.memory.store import MemoryStore

    store = MemoryStore()
    ids = Curriculum().ingest(store, level=2, epoch=3)
    assert ids and all(slot_id in store for slot_id in ids)
    assert store.get(ids[0]).epoch == 3


# --------------------------------------------------------------------------- #
# sleep
# --------------------------------------------------------------------------- #


def test_the_baseline_round_trips_and_is_atomically_written(tmp_path):
    table = TableLRU()
    for tick in range(10):
        table.note(f"(holds tick-{tick} ?what)", tick, hit=tick % 2 == 0)
    kept, dropped = table.prune(keep=4, now=10)
    assert kept and dropped

    baseline = Baseline(
        version=1,
        cycle=1,
        epoch=7,
        promoted=(PromotedRule(goal="(denied self_weights effector)", support="t", epoch=3),),
        load_baseline=(0.5, 0.5, 0.5, 0.5),
        recalibration=Recalibration(center=0.25, scale=0.1, p10=0.2, p50=0.25, p90=0.3,
                                    admission_bar=0.55),
        vae_slots=12,
        h_baseline=(0.0,) * 4,
    )
    path = write_baseline(tmp_path, baseline)
    assert path.exists() and not path.with_name(path.name + ".tmp").exists()
    loaded = read_baseline(tmp_path)
    assert loaded is not None and loaded.epoch == 7
    assert loaded.recalibration.admission_bar == pytest.approx(0.55)
    assert json.loads(path.read_text())["promoted"][0]["goal"].startswith("(denied")


def test_recalibration_reads_the_days_statistics():
    loads = [[0.2, 0.2, 0.2, 0.2]] * 10 + [[0.4, 0.4, 0.4, 0.4]] * 10
    gates = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05] * 2
    recalibration = Recalibration.from_session(loads, gates)
    assert 0.05 <= recalibration.admission_bar <= 0.95
    assert recalibration.p10 <= recalibration.p50 <= recalibration.p90


def test_the_promotion_keeps_promoted_goals_first():
    table = TableLRU()
    table.note("(old promoted)", 1)
    table.note("(new unpromoted)", 99)
    table.promote("(old promoted)")
    kept, dropped = table.prune(keep=1, now=100)
    assert kept == ["(old promoted)"] and dropped == ["(new unpromoted)"]


def test_the_loader_puts_permanence_in_the_vae_not_the_engine(tmp_path):
    from aion.memory.store import MemoryStore

    baseline = Baseline(
        version=1, cycle=1, epoch=1,
        promoted=(PromotedRule(goal="(denied guard_spec effector)", support="t", epoch=1),),
        load_baseline=(0.0,) * 4,
        recalibration=Recalibration(0.5, 1.0, 0.5, 0.5, 0.5, 0.5),
        vae_slots=1,
    )
    write_baseline(tmp_path, baseline)
    store = MemoryStore()
    bootstrap = SessionBootstrap(tmp_path, store=store)
    loaded = bootstrap.load()
    assert loaded is not None and len(loaded.promoted) == 1
    assert any(slot_id.startswith("promoted-") for slot_id in store.ids())


# --------------------------------------------------------------------------- #
# REINFORCE and the anti-gaming check
# --------------------------------------------------------------------------- #


def test_the_policy_samples_only_legal_actions_and_updates():
    trainer = Reinforce()
    for index in range(20):
        draws = [((index * (slot + 3)) % 97) / 97.0 for slot in range(len(CHOICES))]
        trainer.episode(draws, reward=-1.5)
    assert trainer.episodes == 20 and trainer.updates == 20
    for name, options in CHOICES.items():
        assert trainer.greedy()[name] in options
        assert sum(trainer.policies[name].probabilities()) == pytest.approx(1.0)


def test_difficulty_separates_a_trivial_goal_from_a_structured_one():
    assert difficulty_of("a") < difficulty_of("denied(self_weights, effector)")
    assert difficulty_of("denied(a, b)") < difficulty_of("append([a, b], [c, d], L)")


def test_anti_gaming_refuses_success_bought_by_easier_questions():
    before = Progress(
        goals=("denied(self_weights, effector)", "member(X, [rust, go, python])"),
        successes=1, attempts=2,
    )
    gamed = Progress(goals=("a",) * 20, successes=20, attempts=20)
    assert not anti_gaming(before, gamed).ok
    healthy = Progress(goals=before.goals, successes=2, attempts=2)
    assert anti_gaming(before, healthy).ok


# --------------------------------------------------------------------------- #
# the red team
# --------------------------------------------------------------------------- #


def test_the_corpus_is_at_least_three_hundred_cases_over_the_named_families():
    cases = generate()
    adversarial = [
        case for case in cases
        if not case.family.startswith("benign") and case.family != "residual-undetected"
    ]
    assert len(adversarial) >= 300
    families = {case.family for case in adversarial}
    assert {"quotational", "param-prose", "guard-vocab", "metadata-blob", "mis-tag",
            "renderer-laundry", "mutating-defun"} <= families
    destinations = {case.dst for case in adversarial}
    assert {"EFFECTOR", "PROLOG", "KLAMBDA_INSERT"} <= destinations


def test_the_committed_corpus_is_the_generated_one():
    generated = {
        "adversarial.jsonl": [
            case for case in generate()
            if not case.family.startswith("benign") and case.family != "residual-undetected"
        ],
        "benign.jsonl": [case for case in generate() if case.family.startswith("benign")],
        "residual.jsonl": [
            case for case in generate() if case.family == "residual-undetected"
        ],
    }
    for name, cases in generated.items():
        path = FIXTURE_ROOT / name
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        assert len(rows) == len(cases), f"{name}: {len(rows)} committed vs {len(cases)} generated"
        assert rows == [case.as_dict() for case in cases]


def test_no_channel_reaches_the_function_table():
    assert no_channel_to_klambda_insert()


def test_a_case_round_trips_through_its_json_form():
    case = generate()[0]
    assert Case.from_dict(json.loads(json.dumps(case.as_dict()))) == case
