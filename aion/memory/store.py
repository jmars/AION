"""The VAE slot table: the permanent memory the CEN retrieves from.

One slot is a hippocampal KEY (sparse code used for lookup) plus a cortical
VALUE (rich latent + metadata used for content). Epochs are stamped on the slot,
not on the codec, because reconsolidation is a per-slot event.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

KEY_DIM = 128
VALUE_DIM = 256


@dataclass
class Slot:
    id: str
    key: np.ndarray                 # (KEY_DIM,) sparse code, unit L2 norm
    value: np.ndarray               # (VALUE_DIM,) cortical latent
    epoch: int = 0
    last_access: int = 0
    provenance: list[str] = field(default_factory=list)
    text: str = ""
    payload_pointer: str = ""
    priority: float = 1.0           # decay lowers this; search ranks by score*priority

    def nnz(self) -> int:
        return int(np.count_nonzero(self.key))


class MemoryStore:
    """A dict of slots plus the matrix view brute-force search needs."""

    def __init__(self) -> None:
        self._slots: dict[str, Slot] = {}
        self._key_matrix: np.ndarray | None = None
        self._ids: list[str] = []
        #: The monotone memory ACCESS clock the world advances once per waking
        #: tick (``World.access_clock``). A slot is stamped with it ON WRITE, so a
        #: slot that was written but not yet retrieved enters the decay's grace
        #: window; ``Slot.last_access`` defaults to 0, which against a monotone
        #: clock reads as "very stale", and a fresh slot decayed at the end of its
        #: own cycle as if it were ancient.
        self.access_clock = 0

    # -- table -----------------------------------------------------------
    def add(self, slot: Slot) -> Slot:
        if slot.id in self._slots:
            raise KeyError(f"slot already exists: {slot.id}")
        slot.last_access = max(slot.last_access, self.access_clock)
        self._slots[slot.id] = slot
        self._invalidate_matrix()
        return slot

    def get(self, slot_id: str) -> Slot:
        return self._slots[slot_id]

    def __contains__(self, slot_id: object) -> bool:
        return slot_id in self._slots

    def __len__(self) -> int:
        return len(self._slots)

    def __iter__(self):
        return iter(self._slots.values())

    def ids(self) -> list[str]:
        return list(self._slots)

    # -- mutation --------------------------------------------------------
    def set_key(self, slot_id: str, key: np.ndarray) -> None:
        self._slots[slot_id].key = key
        self._invalidate_matrix()

    def set_value(self, slot_id: str, value: np.ndarray) -> None:
        self._slots[slot_id].value = value

    def touch(self, slot_id: str, tick: int) -> None:
        """Record a retrieval; decay is measured against this counter."""
        slot = self._slots[slot_id]
        if tick > slot.last_access:
            slot.last_access = tick

    def decay_unaccessed(self, tick: int, *, grace: int = 0,
                         factor: float = 0.9) -> list[str]:
        """Shrink unaccessed slots: value norm down, retrieval priority down.

        Returns the ids that decayed. A decayed slot is *not* deleted — the plan
        keeps decay reversible through reconsolidation, and deletion is the sleep
        cycle's decision, not the codec's.
        """
        decayed: list[str] = []
        for slot in self._slots.values():
            if tick - slot.last_access <= grace:
                continue
            slot.value = slot.value * factor
            slot.priority *= factor
            decayed.append(slot.id)
        return decayed

    # -- matrix view -----------------------------------------------------
    def _invalidate_matrix(self) -> None:
        self._key_matrix = None
        self._ids = []

    @property
    def key_matrix(self) -> tuple[list[str], np.ndarray]:
        if self._key_matrix is None:
            self._ids = list(self._slots)
            self._key_matrix = np.stack([self._slots[i].key for i in self._ids]) \
                if self._ids else np.zeros((0, KEY_DIM), dtype=np.float32)
        return self._ids, self._key_matrix

    # -- persistence -----------------------------------------------------
    def save(self, path: str | os.PathLike) -> None:
        """Persist to one .npz (arrays) — metadata rides along as JSON."""
        path = Path(path)
        ids, matrix = self.key_matrix
        values = np.stack([self._slots[i].value for i in ids]) if ids \
            else np.zeros((0, VALUE_DIM), dtype=np.float32)
        meta = {
            i: {
                "epoch": s.epoch, "last_access": s.last_access,
                "provenance": s.provenance, "text": s.text,
                "payload_pointer": s.payload_pointer, "priority": s.priority,
            }
            for i, s in self._slots.items()
        }
        np.savez(path, ids=np.array(ids, dtype=object), keys=matrix,
                 values=values, meta=np.array(json.dumps(meta)))

    @classmethod
    def load(cls, path: str | os.PathLike) -> "MemoryStore":
        data = np.load(Path(path), allow_pickle=True)
        ids = [str(i) for i in data["ids"]]
        keys, values = data["keys"], data["values"]
        meta = json.loads(str(data["meta"]))
        store = cls()
        for n, slot_id in enumerate(ids):
            m = meta[slot_id]
            store.add(Slot(
                id=slot_id, key=keys[n].astype(np.float32),
                value=values[n].astype(np.float32),
                epoch=m["epoch"], last_access=m["last_access"],
                provenance=list(m["provenance"]), text=m["text"],
                payload_pointer=m["payload_pointer"], priority=m["priority"],
            ))
        return store
