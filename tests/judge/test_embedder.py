"""The real embedder seam, OFFLINE: construction, protocol, and the fail-closed shape.

What this suite can prove without a GPU and without the seat weights is exactly the
part the seam's contract lives in: the width it pins, the two payload shapes it
answers, and that every way the endpoint can fail produces a LOUD typed error
rather than features.  The features themselves are the real-tier gate's business
(``aion/scripts/check-real-embedder.sh``) -- a fake server can prove the wire, not
the numbers.

The loopback server here is a plain ``http.server`` on ``127.0.0.1:0``: no network
egress, no container, no model.
"""

from __future__ import annotations

import json
import socket
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import torch

from aion.judge import embedder as emb
from aion.judge.head import FEATURE_DIM, OUTPUTS, HashEmbedder, Judge


# --------------------------------------------------------------------------- #
# A loopback embeddings server whose every failure mode is a switch
# --------------------------------------------------------------------------- #


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:  # noqa: N802 - the stdlib's name
        config = self.server.config                      # type: ignore[attr-defined]
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        self.server.requests.append(body)                # type: ignore[attr-defined]
        if config["delay"]:
            time.sleep(config["delay"])
        if config["status"] != 200:
            self._reply(config["status"], json.dumps({"error": {"message": config["error"]}}).encode())
            return
        texts = body.get("input") or []
        rows = config["rows"] if config["rows"] is not None else len(texts)
        data = []
        for index in range(rows):
            values = [0.001 * (index + 1)] * config["dim"]
            if config["nan"] and index == 0:
                values[0] = float("nan")
            data.append({"index": index, "embedding": values})
        if config["reverse"]:
            data.reverse()
        self._reply(200, json.dumps({"object": "list", "data": data, "model": "fake"}).encode())

    def _reply(self, status: int, payload: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args) -> None:                 # keep the test output clean
        return


@contextmanager
def fake_endpoint(**overrides):
    """Yield ``(url, state)``; ``state.requests`` is every request body received."""

    config = {"dim": emb.DEFAULT_DIM, "delay": 0.0, "status": 200, "error": "boom",
              "rows": None, "nan": False, "reverse": False}
    config.update(overrides)
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    server.config = config          # type: ignore[attr-defined]
    server.requests = []            # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def closed_port_url() -> str:
    """A loopback URL nothing listens on: bind, learn the port, close."""

    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    return f"http://127.0.0.1:{port}"


# --------------------------------------------------------------------------- #
# Construction: the width is pinned, the real dim is not the hash dim
# --------------------------------------------------------------------------- #


def test_real_dim_is_not_the_hash_feature_dim():
    """Invariant 3, named where it would be broken: no silent projection."""

    embedder = emb.LlamaEmbedder()
    assert embedder.dim == emb.DEFAULT_DIM == 4096
    assert embedder.dim != FEATURE_DIM
    assert embedder.endpoint.endswith(emb.EMBEDDINGS_PATH)
    assert embedder.url == emb.DEFAULT_URL


def test_environment_configures_the_client(monkeypatch):
    monkeypatch.setenv("AION_EMBEDDER_URL", "http://127.0.0.1:9999/")
    monkeypatch.setenv("AION_EMBEDDER_DIM", "8")
    monkeypatch.setenv("AION_EMBEDDER_TIMEOUT", "1.5")
    monkeypatch.setenv("AION_EMBEDDER_BATCH", "3")
    embedder = emb.LlamaEmbedder()
    assert embedder.url == "http://127.0.0.1:9999"          # trailing slash trimmed
    assert embedder.dim == 8 and embedder.timeout_s == 1.5 and embedder.batch == 3
    # An explicit argument beats the environment, so a gate can pin one field.
    assert emb.LlamaEmbedder(dim=16).dim == 16


@pytest.mark.parametrize(
    "kwargs",
    ({"dim": 0}, {"dim": -3}, {"timeout_s": 0.0}, {"timeout_s": -1.0}, {"batch": 0}),
)
def test_impossible_settings_are_refused_at_construction(kwargs):
    with pytest.raises(ValueError):
        emb.LlamaEmbedder(**kwargs)


def test_it_is_callable_with_the_protocols_attributes():
    """``dim`` plus ``__call__(payload) -> tensor`` is the whole protocol."""

    embedder = emb.LlamaEmbedder()
    assert isinstance(embedder.dim, int)
    assert callable(embedder)
    assert callable(embedder.many)


def test_the_judge_refuses_a_width_mismatch_in_both_directions():
    """The seam meets the head only where both agree on the width."""

    with pytest.raises(ValueError, match="embedder dim 4096 != feature_dim 32"):
        Judge(FEATURE_DIM, embedder=emb.LlamaEmbedder())
    # ...and a head at the real width accepts it and fits at that width.
    judge = Judge(emb.DEFAULT_DIM, embedder=emb.LlamaEmbedder())
    assert judge.feature_dim == judge.embedder.dim == emb.DEFAULT_DIM


def test_the_cpu_tier_head_does_not_import_the_real_embedder():
    """Hash stays the default by construction, not by convention."""

    from aion.judge import head

    assert not hasattr(head, "LlamaEmbedder")
    assert isinstance(Judge().embedder, HashEmbedder)


# --------------------------------------------------------------------------- #
# The wire: two payload shapes, batching, order, dtype
# --------------------------------------------------------------------------- #


def test_str_returns_one_vector_and_a_sequence_returns_one_row_each():
    with fake_endpoint(dim=6) as (url, _state):
        # batch 3 so all three texts ride ONE request: the fake endpoint numbers
        # rows within a request, which is what makes row order checkable.
        embedder = emb.LlamaEmbedder(url, dim=6, batch=3)
        single = embedder("hello world")
        assert single.shape == (6,) and single.dtype == torch.float64
        matrix = embedder(["a", "b", "c"])
        assert matrix.shape == (3, 6) and matrix.dtype == torch.float64
        # The fake endpoint answers 0.001*(index+1) per slot, so the rows are
        # attributable: one row per text, in payload order, nothing joined.
        assert [float(row[0]) for row in matrix] == pytest.approx([0.001, 0.002, 0.003])
        assert float(single[0]) == pytest.approx(0.001)


def test_empty_payload_list_asks_the_server_nothing():
    with fake_endpoint(dim=4) as (url, state):
        embedder = emb.LlamaEmbedder(url, dim=4)
        assert embedder.many([]).shape == (0, 4)
        assert state.requests == []


def test_long_inputs_are_batched_and_the_server_sees_every_text_once():
    with fake_endpoint(dim=4) as (url, state):
        embedder = emb.LlamaEmbedder(url, dim=4, batch=3)
        texts = [f"text {index}" for index in range(7)]
        matrix = embedder(texts)
        assert matrix.shape == (7, 4)
        seen = [text for request in state.requests for text in request["input"]]
        assert seen == texts
        assert [len(request["input"]) for request in state.requests] == [3, 3, 1]


def test_the_index_field_is_honoured_not_assumed():
    """A reversed answer still lands on the payloads it belongs to."""

    with fake_endpoint(dim=2, reverse=True) as (url, _state):
        embedder = emb.LlamaEmbedder(url, dim=2, batch=3)
        matrix = embedder(["first", "second", "third"])
        # Index i's vector is 0.001*(i+1) in every slot: row order must be 1,2,3.
        assert [float(row[0]) for row in matrix] == pytest.approx([0.001, 0.002, 0.003])


# --------------------------------------------------------------------------- #
# Fail-closed: every failure is typed, loud, and never features
# --------------------------------------------------------------------------- #


def test_unreachable_endpoint_raises_and_never_falls_back():
    embedder = emb.LlamaEmbedder(closed_port_url(), dim=8, timeout_s=2.0)
    with pytest.raises(emb.EmbedderUnavailable) as caught:
        embedder("anything")
    message = str(caught.value)
    assert "no hash fallback" in message and "down or wedged" in message
    assert caught.value.__class__.__mro__[1] is emb.EmbedderError


def test_a_slow_endpoint_is_bounded_not_a_hang():
    with fake_endpoint(dim=4, delay=3.0) as (url, _state):
        embedder = emb.LlamaEmbedder(url, dim=4, timeout_s=0.3)
        began = time.time()
        with pytest.raises(emb.EmbedderUnavailable):
            embedder("too slow")
        assert time.time() - began < 2.0, "the timeout did not bound the call"


def test_an_http_error_names_the_status_and_the_likely_cause():
    with fake_endpoint(status=400, error="Input content cannot be empty") as (url, _state):
        embedder = emb.LlamaEmbedder(url, dim=4)
        with pytest.raises(emb.EmbedderUnavailable) as caught:
            embedder("x")
        assert "HTTP 400" in str(caught.value) and "--embeddings" in str(caught.value)


def test_a_width_mismatch_is_a_contract_error_naming_both_widths():
    with fake_endpoint(dim=7) as (url, _state):
        embedder = emb.LlamaEmbedder(url, dim=4096)
        with pytest.raises(emb.EmbedderContractError) as caught:
            embedder("x")
        assert "7-dim" in str(caught.value) and "dim=4096" in str(caught.value)


def test_a_row_count_mismatch_is_a_contract_error():
    with fake_endpoint(dim=4, rows=1) as (url, _state):
        embedder = emb.LlamaEmbedder(url, dim=4)
        with pytest.raises(emb.EmbedderContractError, match="1 vectors for 3 texts"):
            embedder(["a", "b", "c"])


def test_a_non_finite_vector_is_refused():
    with fake_endpoint(dim=4, nan=True) as (url, _state):
        embedder = emb.LlamaEmbedder(url, dim=4)
        with pytest.raises(emb.EmbedderUnavailable, match="non-finite"):
            embedder("x")


def test_an_empty_payload_is_refused_before_the_request():
    with fake_endpoint(dim=4) as (url, state):
        embedder = emb.LlamaEmbedder(url, dim=4)
        with pytest.raises(emb.EmbedderContractError, match="payload\\[1\\]"):
            embedder(["good", "   "])
        assert state.requests == [], "an empty payload must not reach the server"


def test_a_non_string_payload_is_refused():
    with fake_endpoint(dim=4) as (url, _state):
        embedder = emb.LlamaEmbedder(url, dim=4)
        with pytest.raises(emb.EmbedderContractError, match="not str"):
            embedder([b"bytes"])                             # type: ignore[list-item]


def test_the_error_hierarchy_is_typed_for_callers():
    assert issubclass(emb.EmbedderUnavailable, emb.EmbedderError)
    assert issubclass(emb.EmbedderContractError, emb.EmbedderError)
    assert issubclass(emb.EmbedderError, RuntimeError)
    assert set(emb.__all__) >= {"LlamaEmbedder", "EmbedderError", "EmbedderUnavailable",
                                "EmbedderContractError"}
    # And the semantic Judge's outputs are untouched by any of this.
    assert OUTPUTS == ("novelty", "relevance", "safety")
