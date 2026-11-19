"""Fixtures for the Judge's offline (CPU-tier) tests.

Nothing here needs a GPU, the seat weights, or an endpoint: the real embedder's
offline behaviour is exercised against a loopback HTTP server built in the test
itself, so this directory is safe to collect on any box.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]      # aion/
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
