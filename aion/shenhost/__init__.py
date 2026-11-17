"""The shenhost package: the seam between the Shen host and the agent namespace.

``klambda_subset.md`` is THE one spec of the restricted klambda subset and of the
Care contracts; ``bridge.py`` speaks the Lean validator's line protocol;
``fork_notes.md`` is the patch-series spec against shen-scheme (UNPINNED, not
applied in this unit).
"""

from .bridge import (
    DEFAULT_BINARY,
    GuardBinaryMissing,
    GuardBridge,
    GuardProtocolError,
    compress_unit,
)

__all__ = [
    "DEFAULT_BINARY",
    "GuardBinaryMissing",
    "GuardBridge",
    "GuardProtocolError",
    "compress_unit",
]
