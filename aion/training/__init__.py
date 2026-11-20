"""Training: the free-energy objective, the unsupervised loops, and the curriculum.

Four modules and the seam between them:

* :mod:`aion.training.free_energy` -- ``F`` per tick and its five components, the
  Spearman trend, and the telemetry table the numbers are logged to. It measures;
  it never trains.
* :mod:`aion.training.train_judge` -- the corpus fit, the Venn-Abers calibrator,
  and the SLEEP-side exposure pass whose calibration shift M3 measures.
* :mod:`aion.training.train_ode` -- the regulator's accuracy term through the
  adjoint (field) and ridge least squares (head), which is what makes the accuracy
  term fall DURING a session rather than only between them.
* :mod:`aion.training.train_loop` -- REINFORCE over the three discrete choices
  (translation, retrieval, admission threshold) with ``-F`` as reward, and the R1
  anti-gaming check that refuses success bought with easier questions.
* :mod:`aion.training.curriculum` -- the L0..L4 onboarding ladder, its fixtures,
  the two ways content enters the loop, and the promotion rule.
"""

from .curriculum import (
    LEVELS,
    Curriculum,
    CurriculumError,
    Level,
    Promotion,
    PromotionDecision,
    FixtureDmnWorkload,
    SessionMetrics,
)
from .free_energy import (
    COMPONENTS,
    FreeEnergy,
    FreeEnergyLog,
    FreeEnergyMeter,
    Terms,
    spearman,
    window_means,
)
from .train_loop import (
    CHOICES,
    AntiGamingVerdict,
    DecisionPolicy,
    Progress,
    Reinforce,
    anti_gaming,
    difficulty_of,
    query_stats,
)
from .train_ode import fit as fit_ode
from .train_ode import refit_head, sequences_from_ticks

__all__ = [
    "CHOICES",
    "COMPONENTS",
    "AntiGamingVerdict",
    "Curriculum",
    "CurriculumError",
    "DecisionPolicy",
    "FreeEnergy",
    "FreeEnergyLog",
    "FreeEnergyMeter",
    "LEVELS",
    "Level",
    "Progress",
    "Promotion",
    "PromotionDecision",
    "Reinforce",
    "FixtureDmnWorkload",
    "SessionMetrics",
    "Terms",
    "anti_gaming",
    "difficulty_of",
    "fit_ode",
    "query_stats",
    "refit_head",
    "sequences_from_ticks",
    "spearman",
    "window_means",
]
