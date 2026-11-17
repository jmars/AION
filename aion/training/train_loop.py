"""REINFORCE at the discrete choices, and the anti-gaming check that watches it.

Gradients cannot cross Prolog or the insertion validator (plan R1, structural), so
the three choices the loop makes that are not differentiable get policy-gradient
credit against ``-F``:

=============  ==============================================  ==============
choice         what it picks                                   why it matters
=============  ==============================================  ==============
translation    accept the CEN's reading, or decline it         a declined
                                                               translation costs
                                                               no reduction and no
                                                               residue
retrieval      how many memory slots to retrieve (0/2/4/8)     retrieved slots
                                                               become working-memory
                                                               assumptions: they
                                                               buy answers and cost
                                                               assertions
threshold      the admission bar the loop uses                the operating point
              among {0.30, 0.50, 0.70} over the ODE's ``g``    of the composition;
                                                               gate.py still owns the
                                                               functions, this owns
                                                               where on them the
                                                               system sits
=============  ==============================================  ==============

THE ANTI-GAMING CHECK IS THE POINT. A reducer rewarded for proof success will
learn to emit trivial goals: success rate climbs to 1 while the questions stop
being questions. :func:`anti_gaming` therefore refuses a session in which the
mean query depth collapsed (more than a 50% drop) WHILE the success rate went up
-- and the gate exercises the failing direction as well as the passing one, so
the check is measured to have teeth rather than asserted to have them.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence


__all__ = [
    "AntiGamingVerdict",
    "CHOICES",
    "DecisionPolicy",
    "Progress",
    "Reinforce",
    "anti_gaming",
    "depth_of",
    "difficulty_of",
    "diversity_of",
    "query_stats",
]

#: The discrete choice sets. Small on purpose: a REINFORCE estimator over a large
#: action space is a variance problem, and this is a CPU-tier simulator.
CHOICES: dict[str, tuple[str, ...]] = {
    "translation": ("accept", "decline"),
    "retrieval": ("0", "2", "4", "8"),
    "threshold": ("0.30", "0.50", "0.70"),
}

DEFAULT_CHOICE: dict[str, str] = {
    "translation": "accept",
    "retrieval": "4",
    "threshold": "0.50",
}

#: The prior on each choice's default option. Without it the first session samples
#: uniformly (half the translations declined), which measures the initialisation
#: rather than the architecture: the plan's defaults are where the system SHIPS, and
#: REINFORCE is what moves it away from them.
PRIOR = 1.5

DEPTH_COLLAPSE = 0.5  # a >50% drop in mean query depth is the alarm
SUCCESS_RISE = 0.05   # "success rate -> 1" is a rise worth naming


#: A binding site or an atom, in either spelling a goal arrives in. ``parse_sexpr``
#: reads the bus's spelling (``(denied a b)``); a Prolog goal from the CEN is
#: ``denied(a, b)``, which is not one s-expression to that reader -- so the two
#: measures below are structural on the TEXT and work on both.
_ATOM = re.compile(r"[A-Za-z0-9_]+")


def depth_of(goal: str) -> int:
    """Nesting depth of a goal term (an atom is 1), in either spelling."""

    deepest = 0
    for character in goal:
        if character in "([":
            deepest += 1
        elif character in ")]":
            deepest = max(0, deepest - 1)
    return max(1, deepest) if deepest else 1


def difficulty_of(goal: str) -> float:
    """How much work a goal is: atoms plus compound terms (a bare atom is 1).

    Nesting depth alone cannot see the difference that matters -- every goal this
    loop emits is one level deep, so ``denied(self_weights, effector)`` and a bare
    ``a`` both have depth 1. The node count separates them (4 against 1), and a
    reducer that trades structure for success is exactly what R1 is about.
    """

    atoms = len(_ATOM.findall(goal))
    compounds = goal.count("(") + goal.count("[")
    return float(max(1, atoms + compounds))


def diversity_of(goals: Sequence[str]) -> float:
    if not goals:
        return 0.0
    return len(set(goals)) / len(goals)


@dataclass(frozen=True)
class Progress:
    """One session's reducer statistics -- the numbers the alarm reads."""

    goals: tuple[str, ...]
    successes: int
    attempts: int

    @property
    def success_rate(self) -> float:
        return float(self.successes) / float(self.attempts) if self.attempts else 0.0

    @property
    def mean_depth(self) -> float:
        """Mean nesting depth (the recursion-shape number)."""

        return (sum(depth_of(goal) for goal in self.goals) / len(self.goals)) if self.goals else 0.0

    @property
    def mean_difficulty(self) -> float:
        """Mean node count: the query-difficulty floor R1 is about."""

        return (
            (sum(difficulty_of(goal) for goal in self.goals) / len(self.goals))
            if self.goals
            else 0.0
        )

    @property
    def diversity(self) -> float:
        return diversity_of(self.goals)

    def as_line(self) -> str:
        return (
            f"attempts={self.attempts} success={self.success_rate:.4f} "
            f"mean_depth={self.mean_depth:.3f} mean_difficulty={self.mean_difficulty:.3f} "
            f"diversity={self.diversity:.3f}"
        )


@dataclass(frozen=True)
class AntiGamingVerdict:
    ok: bool
    reason: str
    depth_ratio: float
    success_delta: float

    def as_line(self) -> str:
        verdict = "OK" if self.ok else "GAMING"
        return (
            f"{verdict}: depth_ratio={self.depth_ratio:.3f} "
            f"success_delta={self.success_delta:+.4f} ({self.reason})"
        )


def anti_gaming(before: Progress, after: Progress) -> AntiGamingVerdict:
    """R1: refuse a session that bought success by asking easier questions."""

    depth_ratio = (
        after.mean_difficulty / before.mean_difficulty
        if before.mean_difficulty > 0.0
        else 1.0
    )
    success_delta = after.success_rate - before.success_rate
    collapsed = depth_ratio < (1.0 - DEPTH_COLLAPSE)
    climbed = success_delta > SUCCESS_RISE
    if collapsed and climbed:
        return AntiGamingVerdict(
            False,
            "mean query depth collapsed while the success rate rose: the reducer "
            "is gaming its own metric",
            round(depth_ratio, 6),
            round(success_delta, 6),
        )
    if collapsed:
        return AntiGamingVerdict(
            False,
            "mean query depth collapsed (success did not rise, so this is a "
            "regression rather than gaming -- still refused)",
            round(depth_ratio, 6),
            round(success_delta, 6),
        )
    return AntiGamingVerdict(
        True, "depth held; success moved with it", round(depth_ratio, 6), round(success_delta, 6)
    )


def query_stats(goals: Iterable[str], successes: int, attempts: int) -> Progress:
    return Progress(goals=tuple(goals), successes=int(successes), attempts=int(attempts))


@dataclass
class _Softmax:
    """One discrete choice: logits, a sample, and the REINFORCE update."""

    name: str
    options: tuple[str, ...]
    logits: list[float] = field(default_factory=list)
    lr: float = 0.15

    def __post_init__(self) -> None:
        if not self.logits:
            default = DEFAULT_CHOICE.get(self.name)
            self.logits = [
                PRIOR if option == default else 0.0 for option in self.options
            ]

    def probabilities(self) -> list[float]:
        top = max(self.logits)
        exps = [math.exp(value - top) for value in self.logits]
        total = sum(exps)
        return [value / total for value in exps]

    def sample(self, u: float) -> tuple[int, float, float]:
        """Inverse-CDF sample from ``u`` in [0,1): (index, log-prob, prob)."""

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
            "logits": [round(v, 6) for v in self.logits],
            "probs": [round(p, 6) for p in self.probabilities()],
            "best": self.best(),
        }


@dataclass
class Reinforce:
    """Three softmaxes, a running baseline, and the update the sleep pass runs."""

    lr: float = 0.15
    baseline: float = 1.0
    baseline_alpha: float = 0.2
    policies: dict[str, _Softmax] = field(default_factory=dict)
    episodes: int = 0
    updates: int = 0

    def __post_init__(self) -> None:
        if not self.policies:
            self.policies = {
                name: _Softmax(name, options, lr=self.lr) for name, options in CHOICES.items()
            }

    # -- sampling ---------------------------------------------------------- #
    def choose(self, u: Sequence[float]) -> dict[str, str]:
        """Sample one action per choice from uniform draws ``u`` (deterministic)."""

        if len(u) != len(self.policies):
            raise ValueError(f"choose takes {len(self.policies)} draws, got {len(u)}")
        out: dict[str, str] = {}
        for (name, policy), draw in zip(self.policies.items(), u):
            index, _logp, _p = policy.sample(float(draw))
            out[name] = policy.options[index]
        return out

    def indices(self, action: dict[str, str]) -> dict[str, int]:
        return {
            name: policy.options.index(action[name])
            for name, policy in self.policies.items()
        }

    # -- credit ------------------------------------------------------------ #
    def credit(self, action: dict[str, str], reward: float) -> dict[str, float]:
        """One REINFORCE step: advantage = reward - baseline, per choice."""

        advantage = float(reward) - self.baseline
        self.baseline = (1.0 - self.baseline_alpha) * self.baseline + self.baseline_alpha * float(reward)
        for name, index in self.indices(action).items():
            self.policies[name].update(index, advantage)
        self.updates += 1
        return {
            "advantage": round(advantage, 6),
            "reward": round(float(reward), 6),
            "baseline": round(self.baseline, 6),
        }

    def episode(self, u: Sequence[float], reward: float) -> dict[str, Any]:
        action = self.choose(u)
        stats = self.credit(action, reward)
        self.episodes += 1
        return {"action": action, **stats}

    def greedy(self) -> dict[str, str]:
        return {name: policy.best() for name, policy in self.policies.items()}

    def as_dict(self) -> dict[str, Any]:
        return {
            "episodes": self.episodes,
            "updates": self.updates,
            "baseline": round(self.baseline, 6),
            "policies": [policy.as_dict() for policy in self.policies.values()],
        }


@dataclass
class DecisionPolicy:
    """What the loop asks the policies for, once per tick.

    ``threshold`` is an ADMISSION BAR over the ODE's composed ``g`` -- the gate's
    functions are untouched (gate.py owns them); what the policy moves is where on
    them the system operates, which is exactly the "gate threshold at decision
    points" the plan asks REINFORCE to train.
    """

    reinforce: Reinforce = field(default_factory=Reinforce)
    action: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_CHOICE))
    draws: int = 0

    def act(self, u: Sequence[float] | None = None) -> dict[str, str]:
        if u is None:
            # Deterministic draws from a fixed low-discrepancy sequence: the CPU
            # tier must reproduce a session byte for byte, so no global RNG.
            u = [
                ((self.draws * (index + 3)) % 97) / 97.0
                for index in range(len(self.reinforce.policies))
            ]
        self.draws += 1
        self.action = self.reinforce.choose(u)
        return self.action

    @property
    def threshold(self) -> float:
        return float(self.action["threshold"])

    @property
    def retrieval_k(self) -> int:
        return int(self.action["retrieval"])

    @property
    def accepts_translation(self) -> bool:
        return self.action["translation"] == "accept"
