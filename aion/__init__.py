"""Aion Tier-2 simulator (CPU tier).

Phase 0 of the plan owns this package: the typed envelope bus, the routing guard
and its payload classifier, a deterministic stub world that proves the loop
topology, and the SQLite telemetry sink.  The heavier subsystems (memory codecs,
Prolog server, Judge, ODE regulator, CEN, interface, sleep, training) are other
units' files and are imported from here as they land.
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
