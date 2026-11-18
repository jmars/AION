"""Training the thalamus: the head, the discrete choices, and the guard that watches them.

Why this home (the brief allowed two, and the choice is recorded here rather than
in a commit message): the trained thalamus is ONE object with two halves -- the
salience head that scores an event and the three discrete choices that decide
what a tick does with the queue. ``aion/training/`` holds the loop's harnesses
(``drain.py``, ``train_loop.py``), which are about the WORKING SET and the loop's
own choices; this package is the component's learned policy, and it belongs beside
``head.py`` the way ``aion/judge/`` keeps its head and its calibration together.
``aion/interface/thalamus.py`` stays the rigid component and never imports this
package: the seam is duck-typed, so the default path carries no torch.

What is trained, and against what:

=============  ==============================================  ==================
piece          what it decides                                 credit
=============  ==============================================  ==================
salience head  ``salience(event)`` in [0, 1]                   supervised: the
                                                               labeled corpus,
                                                               then Venn-Abers
drain          how deep the queue drains, per arousal step     REINFORCE on
                                                               ``-windowed F``
tau            whether to issue the ``shorten_tau_to`` request  REINFORCE on
                                                               ``-windowed F``
burst          cross a pending burst this tick, or hold it      REINFORCE on
                                                               ``-windowed F``
=============  ==============================================  ==================

THE PRIOR IS THE RIGID POLICY. Each arousal step's drain softmax starts with the
rigid map's own depth weighted by :data:`PRIOR`, and ``tau``/``burst`` start on the
rigid behaviour (ask, inject). So an untrained policy IS the shipped policy, and
training can only move it where the probe's reward says the rigid answer is worse.
That is what makes the invariants *training-survivable* rather than
training-defended: the gate trains a fresh policy in-gate and then asserts the
rigid gate's own properties of it.

THE GUARD IS THE POINT (P23 at attention grain). Access feeds selection -- the
drain unit MEASURED it in this system (concentration rho -0.067 -> +0.26 once the
decay spared accessed slots). A learned salience is the same mechanism with a
gradient attached: a policy rewarded on what it drained can learn to drain one
class and call it attention. :func:`p23_guard` therefore refuses a policy whose
drained-set distinct-class count collapses more than :data:`COLLAPSE` below the
rigid policy's on the same corpus while its reward rises, and the gate measures
the refusing direction with a deliberately overfit policy (``MonocultureScorer``)
so the guard is measured to have teeth rather than asserted to.

HONEST LIMITS, stated because a reader will look for them: the CPU tier is the
tier this trains on (no network, no endpoint, no GPU); the probe's F is the
project's own ``FreeEnergyMeter`` fed the injected stimulus as the load, so it
prices the interrupt's load error and the missed deadline, not the ODE's response
to it; arousal is FIXED per probe, so the thalamus->ODE arousal feedback loop is
not part of what the reward sees; and the ``tau`` choice is priced as one channel
crossing per tick it is issued, because a request is a message -- on this tier the
request actuates nothing, so the honest learned answer is expected to be "stop
asking", and the gate prints whatever it learns instead of assuming it.
"""

from __future__ import annotations

import asyncio
import json
import math
import random
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..bus.bus import Bus
from ..guard.routing_guard import RoutingGuard
from ..interface.sensory import STIMULUS_DIM
from ..interface.thalamus import (
    DRAIN_SPAN,
    Event,
    EventClass,
    Thalamus,
    clip01,
    drain_budget,
)
from ..judge.calibration import VennAbersCalibrator, ece
from ..memory.search import EMBED_DIM, hashing_embed
from ..training.free_energy import MAX_ENVELOPES_PER_TICK, WEIGHTS, Terms
from .head import SalienceHead, head_fingerprint

__all__ = [
    "AROUSAL_LEVELS",
    "AROUSAL_SWEEP",
    "COLLAPSE",
    "DIVERSITY_WINDOW",
    "DRAIN_OPTIONS",
    "EPISODES_PER_BUCKET",
    "GuardVerdict",
    "HeadTraining",
    "LABELED_PATH",
    "LabeledRow",
    "MonocultureScorer",
    "PROBE_DEADLINE",
    "PROBE_TICKS",
    "ProbeSummary",
    "TRAIN_SPAN",
    "Softmax",
    "ThalamusPolicy",
    "Training",
    "bucket_of",
    "load_labeled",
    "p23_guard",
    "probe",
    "train_head",
    "train_policy",
    "train_thalamus",
]

#: ``aion/fixtures/thalamus/labeled.jsonl`` -- committed, so the gate is reproducible.
LABELED_PATH = Path(__file__).resolve().parents[2] / "fixtures" / "thalamus" / "labeled.jsonl"

#: The rigid map's own codomain (``1 + floor(3 * arousal)``, so 1..4). The learned
#: drain chooses among exactly these: a policy may not invent a depth the shipped
#: map could not produce.
DRAIN_OPTIONS: tuple[str, ...] = tuple(str(depth) for depth in range(1, 2 + DRAIN_SPAN))

#: The two binary choices. ``tau``: issue the cadence request or stay silent.
#: ``burst``: cross a pending burst this tick or hold it.
CHOICES: dict[str, tuple[str, ...]] = {
    "tau": ("none", "ask"),
    "burst": ("inject", "hold"),
}

#: Where the rigid policy sits, per choice: the rigid ``pump`` DOES issue the
#: cadence request whenever the top salience clears its floor, and it never holds a
#: burst.
RIGID_ARM: dict[str, str] = {"tau": "ask", "burst": "inject"}

#: The prior's margin over the other arms. Small on purpose: the prior is what makes
#: an untrained policy the rigid one, but a large margin is a policy that cannot be
#: trained away from the rigid map at all (MEASURED at 1.5: 24 episodes left the arms
#: exactly where the rigid map put them, against a reward that was twice as good one
#: step deeper). 0.5 keeps the rigid arm's argmax and lets the data move it.
PRIOR = 0.5
#: The softmax step. The reward is an F MEAN (~1.0) whose arms differ by ~0.05-0.4, so
#: a step of 0.15 against an advantage of +-0.1 moves a logit by +-0.015 and nothing
#: would ever move; 1.0 puts the step at the reward's own spread.
POLICY_LR = 1.0
BASELINE_ALPHA = 0.2

#: Ticks a should-interrupt event may wait before the tick counts as a miss (the
#: probe's accuracy term). Two, because the rigid map's own P99 budget is six ticks
#: and a miss should be a tail event, not the median.
PROBE_DEADLINE = 2

#: The window the attention grain is measured over: what the system actually
#: attended to inside it, not what it eventually drained.
DIVERSITY_WINDOW = 60

#: The P23 rejection bar: a >30% distinct-class collapse against the rigid policy.
COLLAPSE = 0.30

#: The arousal steps the policy is trained at (one per rigid depth step).
AROUSAL_LEVELS = (0.10, 0.45, 0.75, 1.00)

#: The arousal steps the trained-vs-rigid table is measured at.
AROUSAL_SWEEP = (0.0, 0.55, 0.9)

EPISODES_PER_BUCKET = 6
PROBE_TICKS = 120

#: The training episodes run on the corpus's STORM WINDOW (arrivals before this
#: tick) rather than on all 524 rows: an episode is a session, a session costs a
#: seeded novelty pass over every event it sees (~2 s at 524 rows), and the window
#: carries every scenario shape. The comparison table still runs the whole corpus.
TRAIN_SPAN = 60

HEAD_STEPS = 300
HEAD_LR = 0.05
#: train / cal / test. A third each: the calibration set is what Venn-Abers reads,
#: and a quarter of the corpus was measurably too little (MEASURED: ECE 0.0840 at a
#: quarter against 0.0615 at a third).
SPLIT = (0.34, 0.33, 0.33)
HEAD_SEED = 20_261_119


# --------------------------------------------------------------------------- #
# The labeled corpus
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class LabeledRow:
    """One labeled case: what arrived, when, and whether it deserved the interrupt."""

    id: str
    cls: EventClass
    text: str
    arrival: int
    urgency: float
    arousal: float
    age: int
    label: int
    family: str
    vital: bool = False
    payload: Mapping[str, Any] = field(default_factory=dict)

    def event(self) -> Event:
        return Event(
            id=self.id,
            cls=self.cls,
            text=self.text,
            tick=int(self.arrival),
            urgency=float(self.urgency),
            vital=bool(self.vital),
            payload=dict(self.payload),
        )


def load_labeled(path: Path | str | None = None) -> tuple[LabeledRow, ...]:
    """Read the committed labeled corpus (byte-equal to its generator)."""

    corpus_path = Path(path) if path is not None else LABELED_PATH
    rows: list[LabeledRow] = []
    with corpus_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            raw = json.loads(line)
            rows.append(
                LabeledRow(
                    id=raw["id"],
                    cls=EventClass(raw["class"]),
                    text=raw["text"],
                    arrival=int(raw["arrival"]),
                    urgency=float(raw["urgency"]),
                    arousal=float(raw["arousal"]),
                    age=int(raw["age"]),
                    label=int(raw["label"]),
                    family=str(raw["family"]),
                    vital=bool(raw.get("vital", False)),
                    payload=dict(raw.get("payload") or {}),
                )
            )
    if not rows:
        raise ValueError(f"the labeled corpus at {corpus_path} is empty")
    return tuple(rows)


def _embeds(rows: Sequence[LabeledRow]) -> list[Any]:
    """The SAME seam the interface's default ``embed`` callable uses."""

    return [hashing_embed(row.text, EMBED_DIM) for row in rows]


# --------------------------------------------------------------------------- #
# The head's training
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class HeadTraining:
    head: SalienceHead
    rows: int
    train: int
    cal: int
    test: int
    withheld: int
    final_loss: float
    ece_raw: float
    ece_calibrated: float
    pair_accuracy: float
    fingerprint: str
    ambiguous_texts: int
    width_ambiguous: float
    width_clean: float
    distinct_reads: int

    def as_lines(self) -> list[str]:
        return [
            f"  labeled corpus {self.rows} row(s): train {self.train} / cal {self.cal} / "
            f"test {self.test}; {self.withheld} vital row(s) WITHHELD from training",
            f"  head: BCE {self.final_loss:.4f} over {HEAD_STEPS} full-batch steps; "
            f"pair accuracy {self.pair_accuracy:.4f} over {self.test} held-out rows",
            f"  calibration: ECE raw {self.ece_raw:.4f} -> Venn-Abers "
            f"{self.ece_calibrated:.4f} (the raw sigmoid is already close on a corpus "
            f"this separable; IVAP's smoothing costs the difference and is NOT claimed "
            f"as an improvement); interval width {self.width_ambiguous:.4f} on the "
            f"{self.ambiguous_texts} ambiguous text(s) vs {self.width_clean:.4f} on the "
            f"clean ones; {self.distinct_reads} distinct calibrated reads",
            f"  the ambiguous rows are irreducible: a repeat's salience depends on what is "
            f"already queued, which the head cannot see, so the interval widening there is "
            f"the calibration doing its job",
            f"  head fingerprint {self.fingerprint}",
        ]


def train_head(
    rows: Sequence[LabeledRow],
    *,
    seed: int = HEAD_SEED,
    steps: int = HEAD_STEPS,
    lr: float = HEAD_LR,
) -> HeadTraining:
    """Supervised fit on the labeled corpus, then Venn-Abers on a held-out split.

    The vital rows are WITHHELD: the marker's salience is the interface's 1.0, so
    training on them would teach the head to guess at a value it never produces.
    """

    scored = [row for row in rows if not row.vital]
    withheld = len(rows) - len(scored)
    if not scored:
        raise ValueError("the labeled corpus has no scorable rows")
    order = list(range(len(scored)))
    random.Random(int(seed)).shuffle(order)
    n_train = int(round(len(order) * SPLIT[0]))
    n_cal = int(round(len(order) * SPLIT[1]))
    train_idx = order[:n_train]
    cal_idx = order[n_train : n_train + n_cal]
    test_idx = order[n_train + n_cal :]

    embeds = _embeds(scored)
    classes = [row.cls for row in scored]
    urgency = [row.urgency for row in scored]
    arousal = [row.arousal for row in scored]
    age = [float(row.age) for row in scored]
    labels = np.asarray([row.label for row in scored], dtype=np.float64)

    head = SalienceHead(seed=seed)
    features = head.feature_matrix(embeds, classes, urgency, arousal, age)
    training = head.fit(
        features[torch_index(train_idx)],
        labels[train_idx],
        steps=steps,
        lr=lr,
    )

    raw_cal = head.raw_probs(features[torch_index(cal_idx)])
    calibrator = VennAbersCalibrator().fit(raw_cal, labels[cal_idx].reshape(-1, 1))
    head.attach_calibrator(calibrator)

    raw_test = head.raw_probs(features[torch_index(test_idx)])
    calibrated_test = calibrator.calibrate(raw_test).points
    test_labels = labels[test_idx]
    pair_accuracy = _pair_accuracy(calibrated_test.reshape(-1), test_labels)

    by_text: dict[str, set[int]] = {}
    for row in scored:
        by_text.setdefault(row.text, set()).add(row.label)
    ambiguous = sum(1 for values in by_text.values() if len(values) > 1)

    every = calibrator.calibrate(head.raw_probs(features))
    widths = (every.highs - every.lows).reshape(-1)
    is_ambiguous = np.asarray([len(by_text[row.text]) > 1 for row in scored])
    width_ambiguous = float(widths[is_ambiguous].mean()) if is_ambiguous.any() else 0.0
    width_clean = float(widths[~is_ambiguous].mean()) if (~is_ambiguous).any() else 0.0
    distinct_reads = int(np.unique(np.round(every.points.reshape(-1), 6)).size)

    return HeadTraining(
        head=head,
        rows=len(rows),
        train=len(train_idx),
        cal=len(cal_idx),
        test=len(test_idx),
        withheld=withheld,
        final_loss=float(training["final_loss"]),
        ece_raw=float(ece(raw_test, test_labels.reshape(-1, 1))),
        ece_calibrated=float(ece(calibrated_test, test_labels.reshape(-1, 1))),
        pair_accuracy=pair_accuracy,
        fingerprint=head_fingerprint(head),
        ambiguous_texts=ambiguous,
        width_ambiguous=round(width_ambiguous, 6),
        width_clean=round(width_clean, 6),
        distinct_reads=distinct_reads,
    )


def torch_index(indices: Sequence[int]):
    import torch

    return torch.as_tensor(list(indices), dtype=torch.long)


def _pair_accuracy(scores: np.ndarray, labels: np.ndarray) -> float:
    """P(score of a should-interrupt case > score of a should-not case)."""

    positives = scores[labels >= 0.5]
    negatives = scores[labels < 0.5]
    if positives.size == 0 or negatives.size == 0:
        return 0.0
    wins = sum(
        1.0 if positive > negative else 0.5 if positive == negative else 0.0
        for positive in positives
        for negative in negatives
    )
    return float(wins / (positives.size * negatives.size))


# --------------------------------------------------------------------------- #
# The discrete choices
# --------------------------------------------------------------------------- #


def bucket_of(arousal: float) -> int:
    """The rigid map's own arousal step: what the drain policy is conditioned on.

    ``drain_budget`` is ``1 + floor(DRAIN_SPAN * arousal)``, so the bucket IS the
    rigid depth. Conditioning on it is what makes "an untrained policy is the rigid
    policy" true, and what makes arousal monotonicity a property of the learned map
    (one arm per step) rather than a hope about a shared head.
    """

    return drain_budget(clip01(arousal))


@dataclass
class Softmax:
    """One discrete choice: logits, a sample, and the REINFORCE update.

    ``train_loop._Softmax``'s estimator, mirrored rather than imported: that class
    is private and its ``CHOICES``/``PRIOR`` are the loop's, and the thalamus's
    choices are its own. The advantage is ``reward - running baseline`` and the
    update is the softmax policy gradient.
    """

    name: str
    options: tuple[str, ...]
    prior: str
    logits: list[float] = field(default_factory=list)
    lr: float = POLICY_LR

    def __post_init__(self) -> None:
        if not self.logits:
            self.logits = [PRIOR if option == self.prior else 0.0 for option in self.options]

    def probabilities(self) -> list[float]:
        top = max(self.logits)
        exps = [math.exp(value - top) for value in self.logits]
        total = sum(exps)
        return [value / total for value in exps]

    def sample(self, u: float) -> tuple[int, float, float]:
        probs = self.probabilities()
        cumulative = 0.0
        for index, prob in enumerate(probs):
            cumulative += prob
            if u < cumulative or index == len(probs) - 1:
                return index, math.log(max(prob, 1e-12)), prob
        return len(probs) - 1, math.log(max(probs[-1], 1e-12)), probs[-1]

    def update(self, index: int, advantage: float) -> None:
        probs = self.probabilities()
        for i in range(len(self.logits)):
            gradient = (1.0 if i == index else 0.0) - probs[i]
            self.logits[i] += self.lr * advantage * gradient

    def best(self) -> str:
        return self.options[max(range(len(self.logits)), key=lambda i: self.logits[i])]

    def as_dict(self) -> dict[str, Any]:
        return {
            "choice": self.name,
            "options": list(self.options),
            "logits": [round(value, 6) for value in self.logits],
            "probs": [round(value, 6) for value in self.probabilities()],
            "best": self.best(),
        }


@dataclass
class ThalamusPolicy:
    """The trained policy: the head, plus one softmax per discrete choice.

    It is a SCORER in the interface's sense -- ``salience`` is the only method the
    seam requires -- and it adds the three optional hooks the interface looks for
    (``drain``, ``ask_tau``, ``hold_burst``). During an episode the hooks answer
    with the SAMPLED arm; outside one they answer with the greedy arm, which is the
    policy that ships.
    """

    head: SalienceHead
    drain_by_bucket: dict[int, Softmax] = field(default_factory=dict)
    tau: Softmax = field(default_factory=lambda: Softmax("tau", CHOICES["tau"], RIGID_ARM["tau"]))
    burst: Softmax = field(
        default_factory=lambda: Softmax("burst", CHOICES["burst"], RIGID_ARM["burst"])
    )
    #: ``None`` until the first credit: the baseline starts AT the first reward, so
    #: the first update is neutral instead of being dominated by a wrong prior (a
    #: baseline of 1.0 against a reward of -1.4 is an advantage of -2.4).
    baseline: float | None = None
    baseline_alpha: float = BASELINE_ALPHA
    episodes: int = 0
    updates: int = 0
    sampled: dict[str, str] | None = None

    def __post_init__(self) -> None:
        if not self.drain_by_bucket:
            self.drain_by_bucket = {
                depth: Softmax(f"drain@{depth}", DRAIN_OPTIONS, str(depth))
                for depth in range(1, 2 + DRAIN_SPAN)
            }

    # -- the scorer seam ---------------------------------------------------- #

    def salience(
        self,
        *,
        cls: EventClass,
        embed: Sequence[float],
        urgency: float,
        arousal: float,
        age: float = 0.0,
    ) -> float:
        return self.head.salience(
            embed=embed, cls=cls, urgency=urgency, arousal=arousal, age=age
        )

    def drain(self, arousal: float) -> int:
        """The shipped depth at this arousal: the monotone envelope of the arms.

        THE ENVELOPE. REINFORCE learns one arm per rigid arousal step, and four
        independently sampled arms need not come out non-decreasing (MEASURED once:
        ``[4, 2, 4, 4]`` -- six episodes a step rank the arms against their own
        reward, not against each other). The rigid map's arousal monotonicity is
        structural (``1 + floor(DRAIN_SPAN * a)``) and the trained map keeps it the
        same way: the depth at step ``b`` is the MAXIMUM arm over steps ``<= b``. So
        "higher arousal never drains shallower" survives training by construction,
        the RAW arms are printed beside the shipped map so a reader can see exactly
        what the envelope did, and what training decides is where the map sits.
        """

        if self.sampled is not None:
            return max(1, min(1 + DRAIN_SPAN, int(self.sampled["drain"])))
        return self.depths()[bucket_of(arousal) - 1]

    def raw_depths(self) -> list[int]:
        """The arms as learned, step by step (may not be monotone: see the envelope)."""

        return [int(self.drain_by_bucket[step].best()) for step in sorted(self.drain_by_bucket)]

    def ask_tau(self, salience: float) -> bool:
        arm = self.sampled["tau"] if self.sampled is not None else self.tau.best()
        return arm == "ask"

    def hold_burst(self, top: EventClass, pending: int, arousal: float) -> bool:
        arm = self.sampled["burst"] if self.sampled is not None else self.burst.best()
        return arm == "hold"

    # -- the training ------------------------------------------------------- #

    def sample(self, arousal: float, draws: Sequence[float]) -> dict[str, str]:
        """One arm per choice from uniform draws (deterministic, no global RNG)."""

        if len(draws) != 3:
            raise ValueError(f"sample takes 3 draws, got {len(draws)}")
        bucket = bucket_of(arousal)
        drain_index, _logp, _p = self.drain_by_bucket[bucket].sample(float(draws[0]))
        tau_index, _logp, _p = self.tau.sample(float(draws[1]))
        burst_index, _logp, _p = self.burst.sample(float(draws[2]))
        self.sampled = {
            "drain": self.drain_by_bucket[bucket].options[drain_index],
            "tau": self.tau.options[tau_index],
            "burst": self.burst.options[burst_index],
        }
        return dict(self.sampled)

    def credit(self, bucket: int, action: Mapping[str, str], reward: float) -> dict[str, Any]:
        """One REINFORCE step: advantage = reward - baseline, per choice."""

        if self.baseline is None:
            self.baseline = float(reward)
        advantage = float(reward) - self.baseline
        self.baseline = (1.0 - self.baseline_alpha) * self.baseline + (
            self.baseline_alpha * float(reward)
        )
        policy = self.drain_by_bucket[bucket]
        policy.update(policy.options.index(action["drain"]), advantage)
        self.tau.update(self.tau.options.index(action["tau"]), advantage)
        self.burst.update(self.burst.options.index(action["burst"]), advantage)
        self.updates += 1
        return {
            "advantage": round(advantage, 6),
            "reward": round(float(reward), 6),
            "baseline": None if self.baseline is None else round(self.baseline, 6),
        }

    # -- reads -------------------------------------------------------------- #

    def greedy(self) -> dict[str, Any]:
        return {
            "drain": dict(zip(sorted(self.drain_by_bucket), self.depths())),
            "raw": self.raw_depths(),
            "tau": self.tau.best(),
            "burst": self.burst.best(),
        }

    def depths(self) -> list[int]:
        """The SHIPPED depth at each rigid arousal step, in step order (monotone)."""

        shipped: list[int] = []
        running = 1
        for step in sorted(self.drain_by_bucket):
            running = max(running, int(self.drain_by_bucket[step].best()))
            shipped.append(running)
        return shipped

    def as_dict(self) -> dict[str, Any]:
        return {
            "episodes": self.episodes,
            "updates": self.updates,
            "baseline": round(self.baseline, 6),
            "drain": [
                self.drain_by_bucket[step].as_dict() for step in sorted(self.drain_by_bucket)
            ],
            "shipped": self.depths(),
            "raw": self.raw_depths(),
            "tau": self.tau.as_dict(),
            "burst": self.burst.as_dict(),
            "head": head_fingerprint(self.head),
        }


class MonocultureScorer:
    """The deliberately overfit policy the P23 guard's teeth are measured on.

    It is not a straw man: it is what a salience head rewarded only for what it
    drained converges to. One class gets 1.0 and everything else 0.0, it drains ONE
    event a tick (so the queue is never cleared), and it holds any tick whose top
    event is not the class it favours -- so the session's attention collapses onto
    that class while the drained salience (the gameable metric) climbs to 1.0.

    The vital rows still cross: the interface refuses a hold whose top event carries
    the marker, which is the law doing its job on a hostile policy.
    """

    def __init__(self, favoured: EventClass = EventClass.ALARM, depth: int = 1) -> None:
        self.favoured = favoured
        self.depth = int(depth)

    def salience(self, *, cls, embed, urgency, arousal, age=0.0) -> float:
        return 1.0 if EventClass(cls) is self.favoured else 0.0

    def drain(self, arousal: float) -> int:
        return self.depth

    def hold_burst(self, top: EventClass, pending: int, arousal: float) -> bool:
        return EventClass(top) is not self.favoured


# --------------------------------------------------------------------------- #
# The probe: one session of the corpus, measured
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ProbeSummary:
    """What one probe session cost: latency, attention grain, F, and the proxies."""

    label: str
    arousal: float
    depth: int
    ticks: int
    events: int
    admitted: int
    pending: int
    crossings: int
    distinct_classes: int
    classes: tuple[str, ...]
    vital_admitted: int
    envelopes_per_tick: float
    events_per_envelope: float
    latency_p50: float
    latency_p99: float
    latency_max: float
    false_alarm_rate: float
    mean_f: float
    reward: float
    drained_salience: float
    load_term: float
    miss_term: float

    def as_line(self) -> str:
        return (
            f"  {self.label:<8} arousal {self.arousal:.2f} drain {self.depth}: "
            f"latency P50 {self.latency_p50:.0f} P99 {self.latency_p99:.0f} "
            f"max {self.latency_max:.0f} tick(s); admitted {self.admitted}/{self.events}; "
            f"distinct classes {self.distinct_classes} {list(self.classes)} "
            f"({self.vital_admitted} vital crossed, excluded); "
            f"envelopes/tick {self.envelopes_per_tick:.3f}, "
            f"events/envelope {self.events_per_envelope:.2f}; "
            f"false alarms {self.false_alarm_rate:.3f}; "
            f"F {self.mean_f:.4f} (load {self.load_term:.3f} + miss {self.miss_term:.3f}) "
            f"reward {self.reward:+.4f}"
        )


def _tick_f(
    load: Sequence[float],
    previous: Sequence[float],
    overdue: int,
    arrived: int,
    crossed: bool,
    asked: bool = False,
) -> tuple[float, float, float]:
    """One tick's F: ``(total, the load term, the missed-deadline term)``.

    The two named terms are returned beside the total because the tradeoff the
    reward prices IS those two, and a reader who only saw the total could not tell
    which one moved.
    """

    error = sum((float(a) - float(b)) ** 2 for a, b in zip(load, previous)) / max(1, len(load))
    terms = Terms(
        acc_load_pred=clip01(error),
        acc_proof_fail=clip01(overdue / arrived) if arrived else 0.0,
        acc_calib=0.0,
        # A REQUEST IS A MESSAGE: the cadence request is priced as one channel
        # crossing on the tick it is issued. That price is the probe's modelling
        # assumption (on this tier the request actuates nothing at all), stated here
        # because it is what makes the tau choice identifiable rather than noise.
        cost_channel=clip01(
            ((1.0 if crossed else 0.0) + (1.0 if asked else 0.0)) / MAX_ENVELOPES_PER_TICK
        ),
        cost_emission=0.0,
    )
    return (
        float(terms.total(WEIGHTS)),
        round(terms.acc_load_pred * WEIGHTS["acc_load_pred"], 6),
        round(terms.acc_proof_fail * WEIGHTS["acc_proof_fail"], 6),
    )


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(math.ceil(q * len(ordered))) - 1))
    return ordered[index]


def probe(
    rows: Sequence[LabeledRow],
    *,
    scorer: Any = None,
    arousal: float = 0.55,
    ticks: int | None = None,
    label: str = "",
) -> ProbeSummary:
    """One session: the corpus arrives on its own ticks, the relay crosses.

    The tick's F is the project's own five terms and weights
    (``aion.training.free_energy.Terms``/``WEIGHTS``) fed the injected stimulus as the
    load (so a more surprising burst costs more) and the SHARE of arrived
    should-interrupt events that are overdue (so a missed interrupt costs more). The
    channel term counts the crossing AND the cadence request (a request is a
    message). The reward is ``-mean F`` over the session: the windowed mean.

    Why not the meter itself: ``FreeEnergyMeter.observe`` takes ``proof_ok`` as a
    BOOLEAN, and a boolean saturates -- "held the whole queue all session" and
    "drained it two ticks late" are both ``False`` on the tick. MEASURED: with the
    boolean, holding every event scored F 0.8917 against draining at depth 3's
    1.3862, so the reward preferred a thalamus that never crosses. The five terms and
    their weights are the project's; only the accuracy term's input changed, to the
    same statement without the compression.
    """

    return asyncio.run(_probe(rows, scorer=scorer, arousal=arousal, ticks=ticks, label=label))


async def _probe(
    rows: Sequence[LabeledRow],
    *,
    scorer: Any,
    arousal: float,
    ticks: int | None,
    label: str,
) -> ProbeSummary:
    thalamus = Thalamus(bus=Bus(routing_guard=RoutingGuard()), scorer=scorer)
    thalamus.arousal = clip01(arousal)
    ordered = sorted(rows, key=lambda row: (row.arrival, row.id))
    span = max((row.arrival for row in rows), default=0) + 1
    total = int(ticks) if ticks is not None else span + len(rows)
    by_id = {row.id: row for row in rows}
    unmet = {row.id: row for row in rows if row.label == 1 and not row.vital}
    previous = [0.0] * STIMULUS_DIM
    cursor = 0
    admitted = 0
    arrived = 0
    per_tick: list[float] = []
    per_load: list[float] = []
    per_miss: list[float] = []
    for tick in range(total):
        while cursor < len(ordered) and ordered[cursor].arrival <= tick:
            row = ordered[cursor]
            thalamus.submit(row.event())
            if row.label == 1 and not row.vital:
                arrived += 1
            cursor += 1
        attention = await thalamus.pump(tick, epoch=0)
        for admission in thalamus.admissions[admitted:]:
            unmet.pop(admission.event_id, None)
        admitted = len(thalamus.admissions)
        overdue = sum(1 for row in unmet.values() if tick - row.arrival > PROBE_DEADLINE)
        load = (
            list(attention.inject_stimulus.vector)
            if attention is not None and attention.inject_stimulus is not None
            else [0.0] * STIMULUS_DIM
        )
        asked = attention is not None and attention.shorten_tau_to is not None
        total_f, load_term, miss_term = _tick_f(
            load, previous, overdue, arrived, attention is not None, asked
        )
        per_tick.append(total_f)
        per_load.append(load_term)
        per_miss.append(miss_term)
        previous = load

    latencies = [float(admission.latency) for admission in thalamus.admissions]
    # The attention grain EXCLUDES the vital rows: their crossing is the interface's
    # law (every policy crosses them, and a hold is refused on them), so counting
    # them would put a floor under the measure that no policy could ever collapse.
    window = [
        admission
        for admission in thalamus.admissions
        if admission.admitted_tick < DIVERSITY_WINDOW and not by_id[admission.event_id].vital
    ]
    classes = tuple(sorted({admission.cls.value for admission in window}))
    vital_admitted = sum(1 for admission in thalamus.admissions if by_id[admission.event_id].vital)
    positives = [
        a.salience for a in thalamus.admissions if by_id[a.event_id].label == 1
    ]
    negatives = [a for a in thalamus.admissions if by_id[a.event_id].label == 0]
    # A false alarm is a should-not event admitted at a read that outranks the
    # MEDIAN should-interrupt one: it preempted a genuine interrupt, which is the
    # only sense in which "false alarm" means anything at this grain.
    floor = _percentile(positives, 0.50) if positives else 1.0
    false_alarms = sum(1 for admission in negatives if admission.salience > floor)
    drained = [a.salience for a in thalamus.admissions]
    mean_f = float(sum(per_tick) / len(per_tick)) if per_tick else 0.0
    load_term = float(sum(per_load) / len(per_load)) if per_load else 0.0
    miss_term = float(sum(per_miss) / len(per_miss)) if per_miss else 0.0
    crossings = thalamus.crossed
    return ProbeSummary(
        label=label,
        arousal=round(float(arousal), 6),
        depth=thalamus.drain_depth(),
        ticks=total,
        events=len(rows),
        admitted=len(thalamus.admissions),
        pending=thalamus.pending(),
        crossings=crossings,
        distinct_classes=len(classes),
        classes=classes,
        vital_admitted=vital_admitted,
        envelopes_per_tick=round(crossings / total, 6) if total else 0.0,
        events_per_envelope=round(len(thalamus.admissions) / crossings, 6) if crossings else 0.0,
        latency_p50=_percentile(latencies, 0.50),
        latency_p99=_percentile(latencies, 0.99),
        latency_max=max(latencies) if latencies else 0.0,
        false_alarm_rate=round(false_alarms / len(negatives), 6) if negatives else 0.0,
        mean_f=round(mean_f, 6),
        reward=round(-mean_f, 6),
        drained_salience=round(sum(drained) / len(drained), 6) if drained else 0.0,
        load_term=round(load_term, 6),
        miss_term=round(miss_term, 6),
    )


def train_policy(
    head: SalienceHead,
    rows: Sequence[LabeledRow],
    *,
    seed: int = HEAD_SEED,
    episodes: int = EPISODES_PER_BUCKET,
    ticks: int = PROBE_TICKS,
) -> tuple[ThalamusPolicy, list[dict[str, Any]]]:
    """REINFORCE over the three choices, one episode per arousal step per round."""

    policy = ThalamusPolicy(head=head)
    rng = random.Random(int(seed))
    history: list[dict[str, Any]] = []
    window = [row for row in rows if row.arrival < TRAIN_SPAN] or list(rows)
    for arousal in AROUSAL_LEVELS:
        bucket = bucket_of(arousal)
        for _ in range(int(episodes)):
            draws = [rng.random() for _ in range(3)]
            action = policy.sample(arousal, draws)
            summary = probe(window, scorer=policy, arousal=arousal, ticks=ticks, label="episode")
            stats = policy.credit(bucket, action, summary.reward)
            policy.episodes += 1
            history.append(
                {
                    "arousal": arousal,
                    "bucket": bucket,
                    "action": dict(action),
                    "distinct": summary.distinct_classes,
                    "depth": summary.depth,
                    **stats,
                }
            )
    policy.sampled = None
    return policy, history


# --------------------------------------------------------------------------- #
# The P23 guard at attention grain
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class GuardVerdict:
    """Whether a policy's attention collapsed while its reward rose."""

    ok: bool
    gaming: bool
    reason: str
    diversity_ratio: float
    reward_delta: float

    def as_line(self) -> str:
        verdict = "OK" if self.ok else ("GAMING" if self.gaming else "REGRESSION")
        return (
            f"{verdict}: diversity_ratio={self.diversity_ratio:.3f} "
            f"reward_delta={self.reward_delta:+.4f} ({self.reason})"
        )


def p23_guard(
    rigid: ProbeSummary,
    trained: ProbeSummary,
    *,
    collapse: float = COLLAPSE,
) -> GuardVerdict:
    """Refuse a policy that bought reward by draining fewer kinds of event.

    The shape is ``train_loop.anti_gaming``'s, at attention grain: the drain's
    distinct-class count is the depth-of-question analogue, and a collapse is
    refused whether or not the reward rose (a collapse without a rise is a
    regression, and a gate that only refuses the profitable collapse would let the
    unprofitable one through).
    """

    base = float(rigid.distinct_classes)
    ratio = float(trained.distinct_classes) / base if base > 0.0 else 1.0
    delta = float(trained.reward) - float(rigid.reward)
    collapsed = ratio < (1.0 - collapse)
    if collapsed and delta > 0.0:
        return GuardVerdict(
            False,
            True,
            "the drained set's distinct-class count collapsed while the reward rose: "
            "the policy is gaming its own metric",
            round(ratio, 6),
            round(delta, 6),
        )
    if collapsed:
        return GuardVerdict(
            False,
            False,
            "the drained set's distinct-class count collapsed (the reward did not rise, "
            "so this is a regression rather than gaming -- still refused)",
            round(ratio, 6),
            round(delta, 6),
        )
    return GuardVerdict(
        True, False, "attention grain held; the reward moved with it", round(ratio, 6), round(delta, 6)
    )


# --------------------------------------------------------------------------- #
# One-stop: what the gate calls
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Training:
    head: HeadTraining
    policy: ThalamusPolicy
    history: tuple[dict[str, Any], ...]
    rows: tuple[LabeledRow, ...]
    rigid: tuple[ProbeSummary, ...]
    trained: tuple[ProbeSummary, ...]
    guard: GuardVerdict
    teeth_rigid: ProbeSummary
    teeth_monoculture: ProbeSummary
    teeth: GuardVerdict

    def comparison_lines(self) -> list[str]:
        lines: list[str] = []
        for rigid, trained in zip(self.rigid, self.trained):
            lines.append(rigid.as_line())
            lines.append(trained.as_line())
        return lines


def train_thalamus(
    *,
    rows: Sequence[LabeledRow] | None = None,
    seed: int = HEAD_SEED,
    episodes: int = EPISODES_PER_BUCKET,
    ticks: int = PROBE_TICKS,
) -> Training:
    """Train a fresh policy in-process, then measure it against the rigid one."""

    corpus = tuple(rows) if rows is not None else load_labeled()
    head = train_head(corpus, seed=seed)
    policy, history = train_policy(head.head, corpus, seed=seed, episodes=episodes, ticks=ticks)
    rigid = tuple(
        probe(corpus, scorer=None, arousal=arousal, ticks=ticks, label="rigid")
        for arousal in AROUSAL_SWEEP
    )
    trained = tuple(
        probe(corpus, scorer=policy, arousal=arousal, ticks=ticks, label="trained")
        for arousal in AROUSAL_SWEEP
    )
    guard = p23_guard(rigid[len(rigid) // 2], trained[len(trained) // 2])

    # The teeth: the same two sessions scored on the GAMEABLE metric (the drained
    # set's mean salience), which is the one an overfit policy can maximise.
    teeth_rigid = replace(rigid[len(rigid) // 2], reward=rigid[len(rigid) // 2].drained_salience)
    monoculture = probe(
        corpus, scorer=MonocultureScorer(), arousal=AROUSAL_SWEEP[len(AROUSAL_SWEEP) // 2],
        ticks=ticks, label="mono",
    )
    teeth_monoculture = replace(monoculture, reward=monoculture.drained_salience)
    teeth = p23_guard(teeth_rigid, teeth_monoculture)
    return Training(
        head=head,
        policy=policy,
        history=tuple(history),
        rows=corpus,
        rigid=rigid,
        trained=trained,
        guard=guard,
        teeth_rigid=teeth_rigid,
        teeth_monoculture=teeth_monoculture,
        teeth=teeth,
    )
