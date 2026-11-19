"""SQLite telemetry: per-tick metrics, one file, written as the loop runs.

Two tables, because the two questions differ: ``ticks`` is the free-energy
family's per-tick scalar record (gate value, cadence, route, mask), and
``channel_counts`` is the load record (how many envelopes each channel carried
that tick).  Tests back it with a tmp directory; nothing here reads the wall
clock, so a recorded trace is reproducible from the same run.

The tick number is SESSION-LOCAL -- ``World.wake`` restarts it at 0 -- so both
tables are keyed on ``(session, tick)``: with ``tick`` alone as the primary key,
cycle N+1's rows REPLACED cycle N's and a multi-session run kept only its last
session in the log.  ``session`` is the EPOCH the session began at (the
``EpochClock`` the baseline persists), which is monotone across sessions and
survives a process restart; a caller that never passes one (a single-session
trace, the stub world) writes session 0.  This is a clean schema change and not
a migration: a telemetry file is a throwaway run artifact (the tests write one
into a tmp directory), so an old file simply does not have the column and must
be discarded.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Mapping

from ..bus.envelope import GateDecisionPayload

_SCHEMA = """
CREATE TABLE IF NOT EXISTS ticks (
    session       INTEGER NOT NULL DEFAULT 0,
    tick          INTEGER NOT NULL,
    g             REAL,
    tau_ms        REAL,
    route         TEXT,
    flush         TEXT NOT NULL,
    sensory_mask  INTEGER NOT NULL,
    PRIMARY KEY (session, tick)
);
CREATE TABLE IF NOT EXISTS channel_counts (
    session  INTEGER NOT NULL DEFAULT 0,
    tick     INTEGER NOT NULL,
    channel  TEXT NOT NULL,
    count    INTEGER NOT NULL,
    PRIMARY KEY (session, tick, channel)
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
        session: int = 0,
    ) -> None:
        conn = self.conn
        if gate is None:
            conn.execute(
                "INSERT OR REPLACE INTO ticks"
                " (session, tick, g, tau_ms, route, flush, sensory_mask)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (int(session), tick, None, None, None, "[]", 0),
            )
        else:
            conn.execute(
                "INSERT OR REPLACE INTO ticks"
                " (session, tick, g, tau_ms, route, flush, sensory_mask)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    int(session),
                    tick,
                    gate.g,
                    gate.tau_ms,
                    gate.route.value,
                    json.dumps(list(gate.flush)),
                    1 if gate.sensory_mask else 0,
                ),
            )
        conn.executemany(
            "INSERT OR REPLACE INTO channel_counts (session, tick, channel, count)"
            " VALUES (?, ?, ?, ?)",
            [
                (int(session), tick, channel, int(count))
                for channel, count in sorted(channel_counts.items())
            ],
        )
        conn.commit()

    # -- reading ----------------------------------------------------------- #

    def ticks(self, limit: int | None = None, *,
              session: int | None = None) -> list[dict[str, Any]]:
        """Every recorded tick, oldest session first; one session's rows if named."""

        sql = "SELECT * FROM ticks"
        params: tuple[Any, ...] = ()
        if session is not None:
            sql += " WHERE session = ?"
            params = (int(session),)
        sql += " ORDER BY session, tick"
        if limit is not None:
            sql += f" LIMIT {int(limit)}"
        return [dict(row) for row in self.conn.execute(sql, params)]

    def sessions(self) -> list[int]:
        """The session ids the log holds, oldest first (the tick tables' keys)."""

        rows = self.conn.execute(
            "SELECT DISTINCT session FROM ticks ORDER BY session"
        )
        return [int(row[0]) for row in rows]

    def channel_totals(self) -> dict[str, int]:
        """Every channel's count summed over the WHOLE log, every session."""

        rows = self.conn.execute(
            "SELECT channel, SUM(count) AS total FROM channel_counts"
            " GROUP BY channel ORDER BY channel"
        )
        return {row["channel"]: int(row["total"]) for row in rows}

    def channel_counts(self, tick: int, *, session: int = 0) -> dict[str, int]:
        rows = self.conn.execute(
            "SELECT channel, count FROM channel_counts"
            " WHERE session = ? AND tick = ? ORDER BY channel",
            (int(session), tick),
        )
        return {row["channel"]: int(row["count"]) for row in rows}

    def route_histogram(self) -> dict[str, int]:
        rows = self.conn.execute(
            "SELECT route, COUNT(*) AS n FROM ticks GROUP BY route ORDER BY route"
        )
        return {row["route"]: int(row["n"]) for row in rows}
