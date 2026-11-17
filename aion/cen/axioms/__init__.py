"""The immutable axiomatic core: ``axiom_core.pl`` and its conformance test.

The core is data this package OWNS but never imports -- it is consulted by
:class:`aion.cen.wm.WorkingMemory`. The checker is a module you run:
``python3 -m aion.cen.axioms.conformance_test``.
"""

from pathlib import Path

CORE_FILENAME = "axiom_core.pl"


def axiom_core_path() -> Path:
    """Where the immutable core lives (resolved from this package, not cwd)."""
    return Path(__file__).resolve().parent / CORE_FILENAME
