"""The DMN package: a fixture-seeded candidate generator, vLLM behind a flag, and
the dreamer seam the sleeping twin plugs into."""

from .dream import (
    DREAM_MODEL, DreamConfig, DreamDmn, DreamMaterial, DreamReport,
    LiveDreamDmn, make_dreamer, replay_corpus,
)
from .generator import (
    DmnConfig, DmnError, DmnUnavailable, FixtureDmn, VllmDmn, make_generator,
)

__all__ = ["DREAM_MODEL", "DmnConfig", "DmnError", "DmnUnavailable", "DreamConfig",
           "DreamDmn", "DreamMaterial", "DreamReport", "FixtureDmn",
           "LiveDreamDmn", "VllmDmn", "make_dreamer", "make_generator", "replay_corpus"]
