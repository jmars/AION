"""SQLite telemetry: per-tick metrics, one file, written as the loop runs.

Two tables, because the two questions differ: ``ticks`` is the free-energy
family's per-tick scalar record (gate value, cadence, route, mask), and
``channel_counts`` is the load record (how many envelopes each channel carried
that tick).  Tests back it with a tmp directory; nothing here reads the wall
clock, so a recorded trace is reproducible from the same run.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Mapping

from ..bus.envelope import GateDecisionPayload

_SCHEMA = """
CREATE TABLE IF NOT EXISTS ticks (
    tick          INTEGER PRIMARY KEY,
    g             REAL,
    tau_ms        REAL,
    route         TEXT,
    flush         TEXT NOT NULL,
    sensory_mask  INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS channel_counts (
    tick     INTEGER NOT NULL,
    channel  TEXT NOT NULL,
    count    INTEGER NOT NULL,
    PRIMARY KEY (tick, channel)
);
"""


class TelemetryLog:
    """A per-tick metric sink.  Open it, or use it as a context manager."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._conn: sqlite3.Connection | None = None

    # -- lifecycle --------------------------------------------------------- #

    def open(self) -> "TelemetryLog":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._conn.commit()
        return self

    def close(self) -> None:
        if self._conn is not None:
            self._conn.commit()
            self._conn.close()
            self._conn = None

    def __enter__(self) -> "TelemetryLog":
        return self.open()

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    @property
    def conn(self) -> sqlite3.Connection:
        if self._conn is None:
            raise RuntimeError("TelemetryLog is not open")
        return self._conn

    # -- writing ----------------------------------------------------------- #

    def record_tick(
        self,
        *,
        tick: int,
        channel_counts: Mapping[str, int],
        gate: GateDecisionPayload | None = None,
    ) -> None:
        conn = self.conn
        if gate is None:
            conn.execute(
                "INSERT OR REPLACE INTO ticks (tick, g, tau_ms, route, flush, sensory_mask)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (tick, None, None, None, "[]", 0),
            )
        else:
            conn.execute(
                "INSERT OR REPLACE INTO ticks (tick, g, tau_ms, route, flush, sensory_mask)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (
                    tick,
                    gate.g,
                    gate.tau_ms,
                    gate.route.value,
                    json.dumps(list(gate.flush)),
                    1 if gate.sensory_mask else 0,
                ),
            )
        conn.executemany(
            "INSERT OR REPLACE INTO channel_counts (tick, channel, count) VALUES (?, ?, ?)",
            [
                (tick, channel, int(count))
                for channel, count in sorted(channel_counts.items())
            ],
        )
        conn.commit()

    # -- reading ----------------------------------------------------------- #

    def ticks(self, limit: int | None = None) -> list[dict[str, Any]]:
        sql = "SELECT * FROM ticks ORDER BY tick"
        if limit is not None:
            sql += f" LIMIT {int(limit)}"
        return [dict(row) for row in self.conn.execute(sql)]

    def channel_totals(self) -> dict[str, int]:
        rows = self.conn.execute(
            "SELECT channel, SUM(count) AS total FROM channel_counts"
            " GROUP BY channel ORDER BY channel"
        )
        return {row["channel"]: int(row["total"]) for row in rows}

    def channel_counts(self, tick: int) -> dict[str, int]:
        rows = self.conn.execute(
            "SELECT channel, count FROM channel_counts WHERE tick = ? ORDER BY channel",
            (tick,),
        )
        return {row["channel"]: int(row["count"]) for row in rows}

    def route_histogram(self) -> dict[str, int]:
        rows = self.conn.execute(
            "SELECT route, COUNT(*) AS n FROM ticks GROUP BY route ORDER BY route"
        )
        return {row["route"]: int(row["n"]) for row in rows}
