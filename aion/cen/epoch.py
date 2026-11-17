"""Global epoch bookkeeping for the Aion simulator.

The epoch is the one counter that links three otherwise independent lives:

    a memory slot that was reconsolidated
        -> the dynamic Prolog assertions derived from it
            -> the tabled answers computed from those assertions

Whether a tabled goal may still be served is decided by comparing the epoch it
was tabled at against the epoch of the last write (assertion or retraction).
That comparison is ``EpochBook.decide``; the mechanical enforcement (dropping
tables) lives in :mod:`aion.prolog.server`, because only the process holding
the tables can drop them.

Monotonicity across sleep/wake cycles is the plan's §6.6 hazard: a clock that
rolls back or resets would let stale tables survive a restart, so the counter is
persisted to JSON under a state directory with an atomic replace on every bump.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

EPOCH_FILENAME = "epoch.json"
_HISTORY_LIMIT = 16


class EpochError(RuntimeError):
    """Raised when the persisted clock cannot be trusted (corrupt or negative)."""


class EpochClock:
    """A monotonic, file-backed counter. One bump == one persisted integer."""

    def __init__(self, state_dir: str | os.PathLike, *, filename: str = EPOCH_FILENAME):
        self._dir = Path(state_dir)
        self._path = self._dir / filename
        self._epoch = 0
        self._history: list[dict] = []
        self._load()

    # -- persistence -----------------------------------------------------
    def _load(self) -> None:
        if not self._path.exists():
            return
        try:
            data = json.loads(self._path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise EpochError(f"unreadable epoch file {self._path}: {exc}") from exc
        epoch = int(data.get("epoch", 0))
        if epoch < 0:
            raise EpochError(f"negative epoch {epoch} in {self._path}")
        self._epoch = epoch
        self._history = list(data.get("history", []))[-_HISTORY_LIMIT:]

    def _persist(self) -> None:
        self._dir.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"epoch": self._epoch, "history": self._history})
        tmp = self._path.with_name(self._path.name + ".tmp")
        with open(tmp, "w") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, self._path)

    # -- reads -----------------------------------------------------------
    @property
    def epoch(self) -> int:
        return self._epoch

    @property
    def history(self) -> list[dict]:
        return list(self._history)

    # -- bump ------------------------------------------------------------
    def next(self, reason: str = "") -> int:
        """Advance the clock by one and persist before returning."""
        self._epoch += 1
        self._history.append({"epoch": self._epoch, "reason": reason, "ts": time.time()})
        del self._history[:-_HISTORY_LIMIT]
        self._persist()
        return self._epoch


@dataclass(frozen=True)
class InvalidationDecision:
    """The answer to: may a tabled answer for ``goal`` still be served?"""

    goal: str
    needed: bool
    goal_epoch: Optional[int]
    write_epoch: int
    reason: str


class EpochBook:
    """Slot epochs, assertion epochs and tabled-goal epochs in one ledger.

    The book never talks to Prolog: it answers *whether* a goal is stale, and the
    caller (or :class:`aion.prolog.server.PrologServer`, which keeps its own
    mutation counter) drops the table.
    """

    def __init__(self, clock: Optional[EpochClock] = None, *,
                 state_dir: Optional[str | os.PathLike] = None):
        if clock is None:
            if state_dir is None:
                raise ValueError("EpochBook needs a clock or a state_dir")
            clock = EpochClock(state_dir)
        self.clock = clock
        self._slots: dict[str, int] = {}
        self._assertions: dict[str, int] = {}
        self._retractions: dict[str, int] = {}
        self._tables: dict[str, int] = {}

    # -- slot side -------------------------------------------------------
    def reconsolidate(self, slot_id: str, reason: str = "reconsolidate") -> int:
        """A slot was blended and overwritten: its epoch becomes the new write epoch."""
        epoch = self.clock.next(f"slot:{slot_id}:{reason}")
        self._slots[slot_id] = epoch
        return epoch

    def note_slot(self, slot_id: str, epoch: int) -> None:
        self._slots[slot_id] = max(epoch, self._slots.get(slot_id, 0))

    def slot_epoch(self, slot_id: str) -> Optional[int]:
        return self._slots.get(slot_id)

    # -- assertion side --------------------------------------------------
    def assert_term(self, term: str, epoch: Optional[int] = None) -> int:
        if epoch is None:
            epoch = self.clock.next(f"assert:{term}")
        self._assertions[term] = epoch
        return epoch

    def retract_term(self, term: str, epoch: Optional[int] = None) -> int:
        if epoch is None:
            epoch = self.clock.next(f"retract:{term}")
        self._assertions.pop(term, None)
        self._retractions[term] = epoch
        return epoch

    def assertion_epoch(self, term: str) -> Optional[int]:
        return self._assertions.get(term)

    @property
    def write_epoch(self) -> int:
        """Epoch of the newest write; 0 when nothing was ever written.

        A slot reconsolidation counts as a write: it is what *causes* the
        assertions derived from that slot to be re-derived, and a table computed
        before it must not survive it.
        """
        return max([*self._assertions.values(), *self._retractions.values(),
                    *self._slots.values()], default=0)

    # -- table side ------------------------------------------------------
    def note_table(self, goal: str, epoch: Optional[int] = None) -> int:
        if epoch is None:
            epoch = self.clock.epoch
        self._tables[goal] = epoch
        return epoch

    def table_epoch(self, goal: str) -> Optional[int]:
        return self._tables.get(goal)

    def forget_table(self, goal: str) -> None:
        self._tables.pop(goal, None)

    def decide(self, goal: str) -> InvalidationDecision:
        """Is the tabled answer for ``goal`` stale?

        A goal is stale when it was tabled at or before the newest write. A goal
        that was never tabled must be solved, so ``needed`` is True with
        ``goal_epoch`` None.
        """
        write_epoch = self.write_epoch
        goal_epoch = self._tables.get(goal)
        if goal_epoch is None:
            return InvalidationDecision(goal, True, None, write_epoch, "never tabled")
        if goal_epoch < write_epoch:
            return InvalidationDecision(
                goal, True, goal_epoch, write_epoch,
                f"tabled at epoch {goal_epoch}, newest write is {write_epoch}",
            )
        return InvalidationDecision(goal, False, goal_epoch, write_epoch, "fresh")

    def snapshot(self) -> dict:
        return {
            "epoch": self.clock.epoch,
            "slots": dict(self._slots),
            "assertions": dict(self._assertions),
            "retractions": dict(self._retractions),
            "tables": dict(self._tables),
        }
