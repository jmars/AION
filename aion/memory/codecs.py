"""The two codecs of the memory subsystem, and reconsolidation's controls.

HIPPOCAMPAL KEY CODEC — 384-d input (text-embedding-like) -> 128-d code with at
most 8 non-zeros. Sparsification is straight-through top-k rather than VQ, and
the reason is R4's: a VQ codebook needs commitment losses, EMA updates and
codebook-restart heuristics, and when it does collapse the failure is silent
(codes cluster, recall quietly decays). Straight-through top-k has exactly one
hyper-parameter that can hurt (k), gives a *measurable* sparsity guarantee
(``nnz <= k`` is structural, not hoped for), and keeps gradients flowing through
the coordinates that survive the mask, so the support itself is trained.

CORTICAL VALUE CODEC — a 384 <-> 256 autoencoder: the slot's value is a rich
latent that can be decoded back to embedding space (reconsolidation needs the
decode step to blend against new context) and to which metadata {text,
payload_pointer} is attached on the slot.

RECONSOLIDATION (plan R4 controls, both enforced here):
  * rate limit — at most ``max_blends`` blends per slot per ``window`` ticks,
    so a burst of correlated context cannot overwrite one slot repeatedly;
  * blend SNR — the decoded slot and the incoming context must agree above
    ``snr_threshold`` cosine, otherwise the blend is REJECTED and the slot is
    left untouched. A rejected blend is the guard against poisoning by
    unrelated context.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .store import KEY_DIM, VALUE_DIM, MemoryStore, Slot

IN_DIM = 384
MAX_TOP_K = 8


class KeyCodec(nn.Module):
    """384-d -> 128-d, at most k non-zeros, unit L2 norm."""

    def __init__(self, in_dim: int = IN_DIM, code_dim: int = KEY_DIM, k: int = MAX_TOP_K,
                 hidden: int = 256):
        super().__init__()
        self.in_dim, self.code_dim = in_dim, code_dim
        self.k = min(k, MAX_TOP_K, code_dim)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, code_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = F.normalize(self.net(x), dim=-1)
        if self.k < self.code_dim:
            thresh = z.topk(self.k, dim=-1).values[..., -1:]
            mask = (z >= thresh).to(z.dtype)      # constant: straight-through
            z = z * mask
            z = F.normalize(z, dim=-1)
        return z

    @torch.no_grad()
    def encode(self, x: np.ndarray) -> np.ndarray:
        self.eval()
        t = torch.as_tensor(np.atleast_2d(np.asarray(x, dtype=np.float32)))
        return self(t).numpy()


class ValueCodec(nn.Module):
    """384 <-> 256 autoencoder; the 256 side is the slot's cortical latent."""

    def __init__(self, in_dim: int = IN_DIM, value_dim: int = VALUE_DIM, hidden: int = 512):
        super().__init__()
        self.in_dim, self.value_dim = in_dim, value_dim
        self.enc = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(),
                                 nn.Linear(hidden, value_dim))
        self.dec = nn.Sequential(nn.Linear(value_dim, hidden), nn.GELU(),
                                 nn.Linear(hidden, in_dim))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.enc(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.dec(z)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.enc(x)
        return z, self.dec(z)

    @torch.no_grad()
    def encode_np(self, x: np.ndarray) -> np.ndarray:
        self.eval()
        return self.enc(torch.as_tensor(np.atleast_2d(np.asarray(x, np.float32)))).numpy()

    @torch.no_grad()
    def decode_np(self, z: np.ndarray) -> np.ndarray:
        self.eval()
        return self.dec(torch.as_tensor(np.atleast_2d(np.asarray(z, np.float32)))).numpy()


# -- training (small, seeded, seconds) -----------------------------------

def train_key_codec(embeddings: np.ndarray, pairs: np.ndarray, *,
                    query_embeddings: Optional[np.ndarray] = None,
                    steps: int = 400, batch: int = 128, lr: float = 3e-3,
                    seed: int = 0, code_dim: int = KEY_DIM, k: int = MAX_TOP_K,
                    pair_weight: float = 0.5, pair_margin: float = 0.9,
                    weight_decay: float = 1e-4,
                    ) -> tuple[KeyCodec, list[float]]:
    """Train the key codec to preserve the embedding metric under sparsification.

    The objective is a *similarity-matching* loss — the cosine matrix of the
    sparse codes is regressed onto the cosine matrix of the embeddings — plus a
    margin term that pushes each paraphrase onto its source. Matching the whole
    matrix (rather than only pulling pairs together) is what stops the collapse
    the pure contrastive version fell into in measurement: with only positive
    pressure every code drifts to one shared direction (cos 0.96 between
    unrelated items) and recall@10 fell to 0.30.

    ``pairs`` is (n, 2); column 0 indexes ``embeddings`` and column 1 indexes
    ``query_embeddings`` when given, else ``embeddings``.
    """
    torch.manual_seed(seed)
    codec = KeyCodec(in_dim=embeddings.shape[1], code_dim=code_dim, k=k)
    opt = torch.optim.AdamW(codec.parameters(), lr=lr, weight_decay=weight_decay)
    X = torch.as_tensor(np.asarray(embeddings, dtype=np.float32))
    Xn = F.normalize(X, dim=-1)
    QX = X if query_embeddings is None else \
        torch.as_tensor(np.asarray(query_embeddings, dtype=np.float32))
    P = torch.as_tensor(np.asarray(pairs, dtype=np.int64))
    gen = torch.Generator().manual_seed(seed)
    losses: list[float] = []
    codec.train()
    for _ in range(steps):
        idx = torch.randint(0, P.shape[0], (min(batch, P.shape[0]),), generator=gen)
        rows = P[idx]
        z = codec(X[rows[:, 0]])
        loss = F.mse_loss(z @ z.T, Xn[rows[:, 0]] @ Xn[rows[:, 0]].T)
        if pair_weight:
            zq = codec(QX[rows[:, 1]])
            loss = loss + pair_weight * F.relu(pair_margin - (z * zq).sum(dim=-1)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.detach().item())
    codec.eval()
    return codec, losses


def train_value_codec(embeddings: np.ndarray, *, steps: int = 300,
                      batch: int = 64, lr: float = 3e-3, seed: int = 0,
                      value_dim: int = VALUE_DIM,
                      ) -> tuple[ValueCodec, list[float]]:
    torch.manual_seed(seed)
    codec = ValueCodec(in_dim=embeddings.shape[1], value_dim=value_dim)
    opt = torch.optim.Adam(codec.parameters(), lr=lr)
    X = torch.as_tensor(np.asarray(embeddings, dtype=np.float32))
    gen = torch.Generator().manual_seed(seed)
    losses: list[float] = []
    codec.train()
    for _ in range(steps):
        idx = torch.randint(0, X.shape[0], (min(batch, X.shape[0]),), generator=gen)
        x = X[idx]
        z, recon = codec(x)
        loss = F.mse_loss(recon, x) + (1.0 - F.cosine_similarity(recon, x)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.detach().item())
    codec.eval()
    return codec, losses


# -- reconsolidation -----------------------------------------------------

@dataclass(frozen=True)
class ReconsolidationPolicy:
    """The two R4 controls, as numbers a test can push against."""

    max_blends: int = 3          # per slot, per window
    window: int = 1000           # ticks
    snr_threshold: float = 0.25  # cosine(decoded slot, context) below which we refuse
    blend_alpha: float = 0.35    # how much of the context enters the slot


@dataclass
class ReconsolidationResult:
    slot_id: str
    accepted: bool
    reason: str
    epoch: Optional[int] = None
    snr: float = 0.0


@dataclass
class SessionLimiter:
    """Per-slot blend counters over a sliding tick window."""

    policy: ReconsolidationPolicy
    _blends: dict[str, list[int]] = field(default_factory=dict)

    def note(self, slot_id: str, tick: int) -> None:
        self._blends.setdefault(slot_id, []).append(tick)

    def count(self, slot_id: str, tick: int) -> int:
        lo = tick - self.policy.window
        return sum(1 for t in self._blends.get(slot_id, []) if t > lo)

    def allowed(self, slot_id: str, tick: int) -> bool:
        return self.count(slot_id, tick) < self.policy.max_blends


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v if n == 0.0 else v / n


def reconsolidate(store: MemoryStore, slot_id: str, context: np.ndarray, *,
                  key_codec: KeyCodec, value_codec: ValueCodec,
                  limiter: SessionLimiter, tick: int,
                  book=None, clock=None,
                  policy: Optional[ReconsolidationPolicy] = None,
                  reason: str = "context") -> ReconsolidationResult:
    """decode -> blend -> re-encode -> overwrite -> epoch++ (or reject)."""
    policy = policy or limiter.policy
    slot = store.get(slot_id)

    if not limiter.allowed(slot_id, tick):
        return ReconsolidationResult(slot_id, False, "rate_limit",
                                     slot.epoch, 0.0)

    decoded = value_codec.decode_np(slot.value)[0]
    ctx = np.asarray(context, dtype=np.float32).reshape(-1)
    snr = float(np.dot(_unit(decoded), _unit(ctx)))
    if snr < policy.snr_threshold:
        return ReconsolidationResult(slot_id, False, "snr_below_threshold",
                                     slot.epoch, snr)

    blended = _unit((1.0 - policy.blend_alpha) * _unit(decoded)
                    + policy.blend_alpha * _unit(ctx))
    slot.value = value_codec.encode_np(blended)[0]
    slot.key = key_codec.encode(blended)[0]
    store.set_key(slot_id, slot.key)
    store.set_value(slot_id, slot.value)
    limiter.note(slot_id, tick)

    if book is not None:
        epoch = book.reconsolidate(slot_id, reason)
        book.note_slot(slot_id, epoch)
    elif clock is not None:
        epoch = clock.next(f"slot:{slot_id}:{reason}")
    else:
        epoch = slot.epoch + 1
    slot.epoch = epoch
    slot.provenance.append(f"reconsolidated@{tick}:{reason}")
    slot.last_access = max(slot.last_access, tick)
    return ReconsolidationResult(slot_id, True, "blended", epoch, snr)


def decay_unaccessed(store: MemoryStore, tick: int, *, grace: int = 0,
                     factor: float = 0.9) -> list[str]:
    """Shrink unaccessed slots (norm + retrieval priority). Delegates to the store."""
    return store.decay_unaccessed(tick, grace=grace, factor=factor)


def make_slot(slot_id: str, text: str, context: np.ndarray, *,
              key_codec: KeyCodec, value_codec: ValueCodec,
              payload_pointer: str = "", epoch: int = 0,
              provenance: Optional[list[str]] = None) -> Slot:
    """Build a slot the way the store expects: key from the code, value latent."""
    ctx = np.asarray(context, dtype=np.float32).reshape(-1)
    return Slot(
        id=slot_id,
        key=key_codec.encode(ctx)[0],
        value=value_codec.encode_np(ctx)[0],
        epoch=epoch,
        text=text,
        payload_pointer=payload_pointer,
        provenance=list(provenance or ["ingest"]),
    )
