"""The real embedder seam: the DMN's own features behind :class:`Embedder`.

:class:`aion.judge.head.HashEmbedder` is the CPU tier's stand-in -- 32 hashed
symbol slots, deterministic, and *not* what the spec asks for: the Judge is
supposed to read the DMN's last hidden state.  This module is the "later": a thin
client for llama-server's embeddings endpoint that returns exactly that vector.

WHY A CLIENT AND NOT A TENSOR.  The DMN's weights are the live seat
(Qwen3-VL-8B, Q4_K_M on Vulkan); this package must not carry a 5 GB checkpoint and
the CPU tier must not load a GPU model to score one candidate.  So the real
features arrive over the wire, and this class is the client: one HTTP POST per
batch, stdlib only -- the machinery that measures must not be an install, the same
rule ``real/llamacpp/openai_probe.py`` follows.

WHAT WAS MEASURED AT BRING-UP (this box, 2026-11-19; the serve line is §2.1 of
``real/llamacpp/seat-configs.md``):

* ``POST /v1/embeddings`` with ``{"input": [...]}`` answers the OpenAI shape --
  ``data[i].embedding`` -- at **dim 4096**, L2 norm 1.0 (the server's
  ``--embd-normalize 2`` default).  The native ``/embedding`` path answers a
  nested ``[[[4096]]]`` and is NOT the endpoint used here.
* The GGUF declares no pooling type (server log: ``model default pooling_type is
  [-1], but [3] was specified``), so ``--pooling last`` on the serve line is what
  makes "last hidden state" the thing that comes back rather than an error.
* Batching is real and worth using, MEASURED over the same 30-token texts:
  **46.1 ms/text at batch 1, 37.0 at 32, 30.2 at 64, 29.4 at 128**.  ``DEFAULT_BATCH
  = 64`` is that curve's knee, not a taste.
* Feature determinism, MEASURED: the same text across repeat requests returns
  byte-identical vectors, and a text duplicated inside one request embeds
  identically.  So a hash-vs-real ECE comparison is a difference between feature
  *functions*, not between runs of one.
* An empty input is REFUSED by the server (HTTP 400, ``Input content cannot be
  empty``), so this client refuses it first, naming the row index.

FAIL-CLOSED IS THE POINT.  The Judge's calibration is a claim about a feature
function; quietly serving hash features when the endpoint is down would make that
claim about something nobody chose, and a silent *blend* would be worse -- it
would produce features that exist in no run and can be reproduced by no one.  So
every failure is a typed :class:`EmbedderError` raised to the caller: never a
fallback, never a zero vector, never a retry that turns a dead seat into a slow
one.  The timeout is bounded (``DEFAULT_TIMEOUT_S``), so a hung server is an error
in bounded time rather than a hanging gate.

NOT THE JUDGE'S DEFAULT, AND NOT ITS WIDTH.  ``Judge(embedder=None)`` still builds
:class:`HashEmbedder`; nothing in ``aion.judge.head`` imports this module, so no
CPU-tier number moves because it exists.  The real dim (4096) is not
``FEATURE_DIM`` (32) either, and there is no projection anywhere in here: a Judge
over real features is a Judge built with ``feature_dim=4096`` whose head is FIT on
those features.  The two classes meet at the ``embedder.dim == feature_dim`` check
the Judge already makes, which is exactly the place a silent projection would have
had to be written to get past.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Iterable, Sequence

import torch

#: The dedicated embeddings serve line's port (§2.1 of real/llamacpp/seat-configs.md).
DEFAULT_URL = "http://127.0.0.1:8084"

#: Sent in the request body because the OpenAI shape has the field; llama-server
#: ignores it (it serves the one model it was started with).
DEFAULT_MODEL = "dmn"

#: Qwen3-VL-8B-Instruct's hidden size, MEASURED from the live endpoint (4096 floats
#: per text). Pinned rather than discovered so a wrong serve line is an error at the
#: first call instead of a silently different feature space.
DEFAULT_DIM = 4096

#: Per-request wall-clock bound.  64 texts measured at 1.93 s, so 30 s is ~15x the
#: measured cost: it fires on a wedged server, not on a slow one.
DEFAULT_TIMEOUT_S = 30.0

#: Rows per request (see the batching curve in the module docstring).
DEFAULT_BATCH = 64

#: The endpoint that exists and answers in the OpenAI shape (MEASURED).
EMBEDDINGS_PATH = "/v1/embeddings"


# --------------------------------------------------------------------------- #
# Errors -- typed, so a caller cannot catch "an embedder problem" as a ValueError
# and carry on as if it had features.
# --------------------------------------------------------------------------- #


class EmbedderError(RuntimeError):
    """Base class: no features were produced.  Never caught inside this module."""


class EmbedderUnavailable(EmbedderError):
    """The endpoint is down, unreachable, slow, or answered with an error."""


class EmbedderContractError(EmbedderError):
    """The request or the answer broke the seam's contract (dim, count, payload)."""


# --------------------------------------------------------------------------- #
# The embedder
# --------------------------------------------------------------------------- #


class LlamaEmbedder:
    """The DMN's last hidden state, over llama-server's ``/v1/embeddings``.

    ``__call__`` follows the protocol's two shapes with one deviation from
    :class:`~aion.judge.head.HashEmbedder` that is worth stating where it bites:
    a ``str`` returns ``(dim,)`` and a ``Sequence[str]`` returns ``(n, dim)`` --
    one row per text.  The hash stub joins a sequence into a single bag, and that
    is exactly the thing a real embedder cannot do: the embedding of two documents
    concatenated is not a reading of either.  A caller that wants one vector for a
    payload passes a ``str``.

    Every feature vector is ``float64``, matching the stub, so the Judge's MLP
    never sees a dtype the CPU tier does not.
    """

    def __init__(
        self,
        url: str | None = None,
        *,
        model: str | None = None,
        dim: int | None = None,
        timeout_s: float | None = None,
        batch: int | None = None,
    ) -> None:
        self.url = (url or os.environ.get("AION_EMBEDDER_URL") or DEFAULT_URL).rstrip("/")
        self.model = model or os.environ.get("AION_EMBEDDER_MODEL") or DEFAULT_MODEL
        self.dim = int(dim if dim is not None else os.environ.get("AION_EMBEDDER_DIM", DEFAULT_DIM))
        self.timeout_s = float(
            timeout_s if timeout_s is not None else os.environ.get("AION_EMBEDDER_TIMEOUT", DEFAULT_TIMEOUT_S)
        )
        self.batch = int(batch if batch is not None else os.environ.get("AION_EMBEDDER_BATCH", DEFAULT_BATCH))
        if self.dim <= 0:
            raise ValueError(f"dim must be positive, got {self.dim}")
        if self.timeout_s <= 0.0:
            raise ValueError(f"timeout_s must be positive, got {self.timeout_s}")
        if self.batch <= 0:
            raise ValueError(f"batch must be positive, got {self.batch}")

    # -- the interface ----------------------------------------------------- #

    @property
    def endpoint(self) -> str:
        return f"{self.url}{EMBEDDINGS_PATH}"

    def __call__(self, payload: str | Sequence[str]) -> torch.Tensor:
        if isinstance(payload, str):
            return self.many([payload])[0]
        return self.many(payload)

    def many(self, payloads: Iterable[str]) -> torch.Tensor:
        """``(n, dim)`` features for ``n`` texts, batched, fail-closed."""

        texts = list(payloads)
        if not texts:
            return torch.zeros(0, self.dim, dtype=torch.float64)
        rows: list[torch.Tensor] = []
        for start in range(0, len(texts), self.batch):
            rows.extend(self._embed_chunk(texts[start : start + self.batch], start))
        return torch.stack(rows)

    def __repr__(self) -> str:
        return (
            f"LlamaEmbedder(url={self.url!r}, model={self.model!r}, dim={self.dim}, "
            f"batch={self.batch}, timeout_s={self.timeout_s})"
        )

    # -- internals --------------------------------------------------------- #

    def _embed_chunk(self, chunk: Sequence[str], offset: int) -> list[torch.Tensor]:
        for index, text in enumerate(chunk):
            if not isinstance(text, str):
                raise EmbedderContractError(
                    f"payload[{offset + index}] is {type(text).__name__}, not str: the endpoint "
                    f"takes text, and coercing it here would embed something nobody wrote"
                )
            if not text.strip():
                raise EmbedderContractError(
                    f"payload[{offset + index}] is empty/whitespace: llama-server refuses an "
                    f"empty input (MEASURED HTTP 400 'Input content cannot be empty'), so no "
                    f"vector exists for it and a zero vector would be a fabricated feature"
                )
        answer = self._post({"input": list(chunk), "model": self.model}, len(chunk), offset)
        return [self._vector(row, offset + index) for index, row in enumerate(answer)]

    def _post(self, body: dict, rows: int, offset: int) -> list[dict]:
        request = urllib.request.Request(
            self.endpoint,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                raw = response.read()
        except urllib.error.HTTPError as exc:
            # HTTPError is a URLError, so it must be caught first.
            detail = exc.read()[:400].decode("utf-8", "replace")
            raise EmbedderUnavailable(
                f"{self.endpoint} answered HTTP {exc.code} for payload[{offset}:{offset + rows}]: "
                f"{detail} -- is that server started with --embeddings? (see real/llamacpp/"
                f"seat-configs.md §2.1)"
            ) from exc
        except (TimeoutError, OSError) as exc:
            raise EmbedderUnavailable(
                f"{self.endpoint} failed for payload[{offset}:{offset + rows}] within "
                f"{self.timeout_s}s: {type(exc).__name__}: {exc} -- the endpoint is down or "
                f"wedged; there is no hash fallback here by design"
            ) from exc

        try:
            answer = json.loads(raw)
        except ValueError as exc:
            raise EmbedderUnavailable(
                f"{self.endpoint} returned {len(raw)} bytes that are not JSON: {raw[:200]!r}"
            ) from exc

        data = answer.get("data") if isinstance(answer, dict) else None
        if not isinstance(data, list):
            keys = sorted(answer) if isinstance(answer, dict) else type(answer).__name__
            raise EmbedderUnavailable(
                f"{self.endpoint} answered no 'data' list (got {keys}) -- expected the OpenAI "
                f"embeddings shape {{'data': [{{'embedding': [...]}}]}}"
            )
        if len(data) != rows:
            raise EmbedderContractError(
                f"{self.endpoint} returned {len(data)} vectors for {rows} texts "
                f"(payload[{offset}:{offset + rows}]): rows would be silently misaligned"
            )
        return self._ordered(data, rows, offset)

    def _ordered(self, data: list[dict], rows: int, offset: int) -> list[dict]:
        """Honour ``index`` when the server sends it, so order is never assumed."""

        indexed = [row.get("index") if isinstance(row, dict) else None for row in data]
        if not all(isinstance(index, int) for index in indexed):
            return data
        order = sorted(range(rows), key=lambda k: indexed[k])
        if [indexed[k] for k in order] != list(range(rows)):
            raise EmbedderContractError(
                f"{self.endpoint} returned indexes {indexed} for {rows} texts: not a permutation "
                f"of 0..{rows - 1}, so the features cannot be attributed to the payloads"
            )
        return [data[k] for k in order]

    def _vector(self, row: dict, position: int) -> torch.Tensor:
        values = row.get("embedding") if isinstance(row, dict) else None
        if not isinstance(values, list):
            raise EmbedderUnavailable(
                f"{self.endpoint} row for payload[{position}] has no 'embedding' list "
                f"(keys: {sorted(row) if isinstance(row, dict) else type(row).__name__})"
            )
        if len(values) != self.dim:
            raise EmbedderContractError(
                f"{self.endpoint} returned a {len(values)}-dim vector for payload[{position}], "
                f"but this client is pinned to dim={self.dim}: a different width is a different "
                f"feature space, and the head must not be handed one (if the serve line really "
                f"changed, set AION_EMBEDDER_DIM and re-measure)"
            )
        vector = torch.as_tensor(values, dtype=torch.float64)
        if not bool(torch.isfinite(vector).all()):
            raise EmbedderUnavailable(
                f"{self.endpoint} returned a non-finite vector for payload[{position}]"
            )
        return vector


__all__ = [
    "DEFAULT_BATCH",
    "DEFAULT_DIM",
    "DEFAULT_MODEL",
    "DEFAULT_TIMEOUT_S",
    "DEFAULT_URL",
    "EMBEDDINGS_PATH",
    "EmbedderContractError",
    "EmbedderError",
    "EmbedderUnavailable",
    "LlamaEmbedder",
]
