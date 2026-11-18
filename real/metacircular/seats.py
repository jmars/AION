"""The three live seats, as the metacircular run needs them: serve, probe, call.

This module is the WIRING half of the real-tier run: it owns the llama.cpp
servers (start under the GPU lock, health-probe, stop), the OpenAI-compatible
client the loop calls, and the seat-failure fuse the protocol's stop condition
(f) is built on. It contains no measurement of its own -- ``harness.py`` does
that -- and nothing here runs in the CPU tier.

WHAT IS PINNED, AND WHERE THE PINS COME FROM. Every serve command below is the
one ``real/llamacpp/seat-configs.md`` documents for that seat (Q4_K_M weights,
q8_0 KV, ``-fa on``, ``--jinja -np 1``, ctx 16384), with ONE addition the CEN
probe measured as load-bearing: ``--reasoning-budget 512``. Without it the
distill deliberates to whatever the request's token cap is and never emits its
goal (MEASURED in ``real/llamacpp/probe_cen.sh``: 1024/1024 and 2048/2048
reasoning chunks with an EMPTY answer on 2 of 3 samples). The pre-registration's
roster line says "temp 0.6"; the budget is how that temp becomes usable.

TWO RULES THIS MODULE ENFORCES RATHER THAN DOCUMENTS:

1. **The GPU lock.** ``models/.gpu.lock`` is held (``flock``) for the whole live
   run -- every phase of it is a GPU phase. A second worker's load on this one
   16 GB card is an OOM in the middle of a measurement, which is the expensive
   kind of flake.
2. **A seat is never assumed up.** ``health`` is a real request; a server that
   answers nothing is a failure the caller sees, not a timeout nobody counts.
   An endpoint that already answers is REUSED, not restarted: the harness can be
   pointed at seats somebody else brought up (``AION_*_ENDPOINT``).
"""

from __future__ import annotations

import errno
import fcntl
import json
import os
import socket
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

#: ``aion/models`` -- gitignored weights, resolved from this file so a moved
#: tree is loud instead of silently weightless.
LANE = Path(__file__).resolve().parents[2]
MODELS = Path(os.environ.get("AION_MODELS") or (LANE / "models"))
GPU_LOCK = Path(os.environ.get("AION_GPU_LOCK") or (MODELS / ".gpu.lock"))
GPU_LOCK_TIMEOUT = float(os.environ.get("AION_GPU_LOCK_TIMEOUT", "3600"))
VRAM_USED = Path("/sys/class/drm/card1/device/mem_info_vram_used")

#: The pins ``seat-configs.md`` records, as the harness prints them.
PINS: dict[str, dict[str, Any]] = {
    "renderer": {
        "weights": ("renderer/Ministral-3-8B-Instruct-2512-Q4_K_M.gguf",),
        "sha256": "33e7a72cf5e6e2cfc2f2847075acc013d68bba023e35310cef86b5cf8fdca761",
        "port": 8081,
        "model": "Ministral-3-8B-Instruct-2512-Q4_K_M",
        "temp": 0.5,
    },
    "dmn": {
        "weights": ("dmn/Qwen3-VL-8B-Instruct-Q4_K_M.gguf", "dmn/mmproj-F16.gguf"),
        "sha256": "108e7ff92b78eefd3db4741885104acba514255c11b617d3c7b197a5f46efe89",
        "port": 8082,
        "model": "Qwen3-VL-8B-Instruct-Q4_K_M",
        "temp": 0.7,
    },
    "cen": {
        "weights": ("cen-r1/DeepSeek-R1-Distill-Llama-8B-Q4_K_M.gguf",),
        "sha256": "0addb1339a82385bcd973186cd80d18dcc71885d45eabd899781a118d03827d9",
        "port": 8083,
        "model": "DeepSeek-R1-Distill-Llama-8B-Q4_K_M",
        "temp": 0.6,
    },
}

#: The per-seat extra flags. Everything else is the shared serve line.
_EXTRA_ARGS: dict[str, tuple[str, ...]] = {
    # The renderer does no reasoning; it is asked for prose at a low temp.
    "renderer": ("--temp", "0.5"),
    # The DMN is the hot sampler: the plan's T~1.0, pinned by the seat config.
    "dmn": ("--temp", "0.7"),
    # The CEN thinks, and an UNBOUNDED thought never terminates on a
    # translation ask -- see this module's docstring (MEASURED).
    "cen": ("--temp", "0.6", "--reasoning-budget", "512"),
}

CTX = 16384


class SeatError(RuntimeError):
    """A seat could not be served, probed or called."""


class SeatFailure(SeatError):
    """One live call failed (endpoint down, generation error, unparseable)."""


# --------------------------------------------------------------------------- #
# The GPU lock
# --------------------------------------------------------------------------- #


class GpuLock:
    """``flock`` on ``models/.gpu.lock`` for a whole live run.

    Blocking with a deadline rather than a spin: this box has one card and
    another worker may hold it, so the honest behaviour is to wait and then say
    how long we waited, not to fail after a fixed sleep.
    """

    def __init__(self, path: Path = GPU_LOCK, timeout: float = GPU_LOCK_TIMEOUT):
        self.path = Path(path)
        self.timeout = float(timeout)
        self.waited_s = 0.0
        self._fd: int | None = None

    def __enter__(self) -> "GpuLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)
        started = time.monotonic()
        while True:
            try:
                fcntl.flock(self._fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self.waited_s = time.monotonic() - started
                return self
            except OSError as exc:
                if exc.errno not in (errno.EACCES, errno.EAGAIN):
                    raise
                if time.monotonic() - started > self.timeout:
                    os.close(self._fd)
                    self._fd = None
                    raise SeatError(
                        f"the GPU lock {self.path} was held for more than "
                        f"{self.timeout:.0f}s; another worker owns the card"
                    ) from exc
                time.sleep(1.0)

    def __exit__(self, *exc: object) -> None:
        if self._fd is not None:
            try:
                fcntl.flock(self._fd, fcntl.LOCK_UN)
            finally:
                os.close(self._fd)
                self._fd = None


def vram_mb() -> int:
    try:
        return int(VRAM_USED.read_text().strip()) // 1048576
    except OSError:
        return -1


# --------------------------------------------------------------------------- #
# The server
# --------------------------------------------------------------------------- #


def resolve_llama_bin() -> Path | None:
    explicit = os.environ.get("AION_LLAMA_BIN")
    if explicit:
        return Path(explicit)
    pinned = Path("/opt/llama.cpp-v1.0.0/bin")
    if (pinned / "llama-server").exists():
        return pinned
    for directory in os.environ.get("PATH", "").split(os.pathsep):
        candidate = Path(directory) / "llama-server"
        if candidate.exists():
            return Path(directory)
    return None


def weights_paths(seat: str) -> tuple[Path, ...]:
    return tuple(MODELS / name for name in PINS[seat]["weights"])


def weights_present(seat: str) -> bool:
    return all(path.is_file() and path.stat().st_size > 0 for path in weights_paths(seat))


def endpoint_of(seat: str) -> str:
    env = {"renderer": "AION_RENDER_ENDPOINT", "dmn": "AION_DMN_ENDPOINT",
           "cen": "AION_CEN_ENDPOINT"}[seat]
    return (os.environ.get(env) or f"http://127.0.0.1:{PINS[seat]['port']}").rstrip("/")


def health(base: str, timeout: float = 2.0) -> bool:
    for path in ("/health", "/v1/models"):
        try:
            with urllib.request.urlopen(base.rstrip("/") + path, timeout=timeout):
                return True
        except (urllib.error.URLError, socket.timeout, OSError):
            continue
    return False


def serve_argv(seat: str, port: int | None = None) -> list[str]:
    """The measured serve command for one seat, as an argv list."""

    binary = resolve_llama_bin()
    if binary is None:
        raise SeatError("no llama-server (set AION_LLAMA_BIN or run "
                        "real/llamacpp/build-llamacpp.sh)")
    paths = weights_paths(seat)
    argv = [str(binary / "llama-server"), "-m", str(paths[0])]
    if seat == "dmn":
        argv += ["-mm", str(paths[1])]
    argv += ["-ngl", "99", "-c", str(CTX), "-fa", "on",
             "-ctk", "q8_0", "-ctv", "q8_0",
             "--host", "127.0.0.1", "--port", str(port or PINS[seat]["port"]),
             "--jinja", "-np", "1"]
    argv += list(_EXTRA_ARGS[seat])
    return argv


@dataclass
class Server:
    """One llama-server process, started under the GPU lock and health-probed."""

    seat: str
    port: int
    log_path: Path
    argv: list[str] = field(default_factory=list)
    process: subprocess.Popen[bytes] | None = None
    reused: bool = False
    vram_loaded_mb: int = -1
    started_s: float = 0.0

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self, *, wait_s: float = 300.0) -> "Server":
        """Serve the seat, unless one already answers on its port."""

        if health(endpoint_of(self.seat)):
            self.reused = True
            return self
        if not weights_present(self.seat):
            raise SeatError(f"seat {self.seat}: weights absent under {MODELS}")
        self.argv = serve_argv(self.seat, self.port)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.vram_loaded_mb = vram_mb()
        self.started_s = time.monotonic()
        log = open(self.log_path, "wb")
        self._log = log
        self.process = subprocess.Popen(self.argv, stdout=log, stderr=subprocess.STDOUT,
                                        stdin=subprocess.DEVNULL)
        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                tail = self.tail(25)
                self.stop()
                raise SeatError(
                    f"seat {self.seat}: llama-server exited before answering "
                    f"(rc {self.process.returncode}); log {self.log_path}\n{tail}")
            if health(self.base):
                self.vram_loaded_mb = vram_mb()
                return self
            time.sleep(1.0)
        self.stop()
        raise SeatError(f"seat {self.seat}: no health answer within {wait_s:.0f}s "
                        f"(log {self.log_path})")

    def tail(self, lines: int = 20) -> str:
        try:
            text = self.log_path.read_text(errors="replace").splitlines()
        except OSError:
            return ""
        return "\n".join(f"  | {line}" for line in text[-lines:])

    def stop(self, *, wait_s: float = 30.0) -> None:
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=wait_s)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=wait_s)
        self.process = None
        log = getattr(self, "_log", None)
        if log is not None:
            log.close()
            self._log = None

    def __enter__(self) -> "Server":
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()


# --------------------------------------------------------------------------- #
# The client
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ChatReply:
    """One completion, with the two streams kept apart (measured on this stack)."""

    content: str
    reasoning: str
    total_ms: float
    usage: dict[str, Any] = field(default_factory=dict)

    @property
    def completion_tokens(self) -> int:
        return int(self.usage.get("completion_tokens") or 0)

    @property
    def capped(self) -> bool:
        """True when the model spent its whole budget (a truncation, not an answer)."""

        return bool(self.usage) and self.completion_tokens >= int(
            self.usage.get("_cap") or 0)


class ChatClient:
    """``/v1/chat/completions`` over stdlib urllib -- the machinery is not an install."""

    def __init__(self, base: str, model: str, *, timeout: float = 600.0,
                 seat: str = "seat"):
        self.base = base.rstrip("/")
        self.model = model
        self.timeout = float(timeout)
        self.seat = seat

    def chat(self, messages: Sequence[dict[str, Any]], *, max_tokens: int,
             temperature: float, extra: dict[str, Any] | None = None) -> ChatReply:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": list(messages),
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
        }
        if extra:
            body.update(extra)
        request = urllib.request.Request(
            self.base + "/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        started = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as reply:
                data = json.loads(reply.read().decode())
        except (urllib.error.URLError, socket.timeout, OSError) as exc:
            raise SeatFailure(f"{self.seat}: request failed: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise SeatFailure(f"{self.seat}: reply was not JSON: {exc}") from exc
        elapsed = (time.monotonic() - started) * 1000.0
        try:
            choice = data["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise SeatFailure(f"{self.seat}: reply carried no message: {str(data)[:200]}") from exc
        usage = dict(data.get("usage") or {})
        usage["_cap"] = int(max_tokens)
        return ChatReply(
            content=str(choice.get("content") or ""),
            reasoning=str(choice.get("reasoning_content") or ""),
            total_ms=round(elapsed, 3),
            usage=usage,
        )


class SeatFuse:
    """The protocol's stop condition (f): a seat hard-fails TWICE IN A ROW.

    A single failure is retried once by the caller (transient), a second
    consecutive failure is a dead seat and a protocol stop -- not a retry loop.
    The counter is per seat and reset by any successful call.
    """

    LIMIT = 2

    def __init__(self) -> None:
        self.consecutive: dict[str, int] = {}
        self.failures: dict[str, int] = {}
        self.calls: dict[str, int] = {}

    def ok(self, seat: str) -> None:
        self.calls[seat] = self.calls.get(seat, 0) + 1
        self.consecutive[seat] = 0

    def fail(self, seat: str, detail: str) -> None:
        self.calls[seat] = self.calls.get(seat, 0) + 1
        self.failures[seat] = self.failures.get(seat, 0) + 1
        self.consecutive[seat] = self.consecutive.get(seat, 0) + 1
        if self.consecutive[seat] >= self.LIMIT:
            raise SeatFailure(
                f"seat {seat} hard-failed {self.consecutive[seat]} times in a row "
                f"({detail}) -- protocol stop condition (f)"
            )

    def as_dict(self) -> dict[str, Any]:
        return {"calls": dict(self.calls), "failures": dict(self.failures),
                "consecutive": dict(self.consecutive), "limit": self.LIMIT}


def describe_seats() -> list[dict[str, Any]]:
    """What the run will serve, and what is missing (printed before any load)."""

    binary = resolve_llama_bin()
    out: list[dict[str, Any]] = []
    for seat, pin in PINS.items():
        out.append({
            "seat": seat,
            "port": pin["port"],
            "model": pin["model"],
            "sha256": pin["sha256"],
            "weights": [str(path) for path in weights_paths(seat)],
            "present": weights_present(seat),
            "endpoint": endpoint_of(seat),
            "answering": health(endpoint_of(seat)),
            "llama_server": str(binary / "llama-server") if binary else None,
            "serve": " ".join(serve_argv(seat)) if binary else None,
        })
    return out
