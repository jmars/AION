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

THE PLACEMENT. :data:`DEVICES` is ``seat-configs.md`` §4's table as data: the two
seats whose footprint does not fit beside DMN + CEN on the 9070 (renderer 5953,
embedder 4936 MiB) are served on the A770, the rest on the 9070, and EVERY serve
line names its card -- so the placement is in the argv the run logs rather than in
an assumption about what llama.cpp enumerates first. Run 3 arms the embedder seat
too (:data:`EMBEDDER`, the DMN's GGUF in embeddings mode); it is served only when
the scope asks for it, so an unarmed run is still runs 1 and 2's three serves.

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
import urllib.parse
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
#: Where the AMD card's VRAM counter lives. Resolved by DRIVER, never by index: the
#: container rebuild re-enumerated the cards (MEASURED, ledger #1073) -- card1 is the
#: i915 A770 now and exposes no ``mem_info_vram_used``, so a hardcoded index answers
#: -1 and every "VRAM N MiB" line this run prints would be a lie.
DRM_ROOT = Path("/sys/class/drm")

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

#: THE SLEEPING TWIN (run 3's dream arm, ``dmn/dream.py``). Deliberately NOT in
#: :data:`PINS`: ``PINS`` is the WAKING roster -- ``describe_seats`` prints it and
#: ``bring_up`` requires every entry present -- and the twin's weights are a
#: pre-run download (the plan's 4.68 GiB). A fourth pin there would make every run
#: refuse until that download lands, including the runs that never dream.
#:
#: It shares the waking DMN's port on purpose: the swap is a SWAP (one seat out, the
#: twin in), not a fourth resident seat -- dmn+cen already measure ~13.2 GiB of the
#: card's 15.9, so a second 5 GB checkpoint beside them is an OOM, not a run.
DREAM: dict[str, Any] = {
    "weights": ("dmn/Qwen3-VL-8B-Thinking-Q4_K_M.gguf",
                "dmn/mmproj-Thinking-F16.gguf"),
    "port": 8082,
    "model": "Qwen3-VL-8B-Thinking-Q4_K_M",
    "temp": 0.9,
}

#: THE EMBEDDER SEAT (run 3's ``AION_MC_EMBEDDER`` arm, ``seat-configs.md`` §2.1).
#: The DMN's OWN GGUF served in llama.cpp's embeddings mode: same file, same sha256,
#: a second serve line (``--embeddings --pooling last``) and NO ``-mm`` -- the
#: projector is ~1.2 GiB of VRAM the text tower does not need. Its own port because
#: ``--embeddings`` is a serving MODE: a chat seat left in it cannot talk.
#:
#: Deliberately NOT in :data:`PINS`, for the twin's reason: ``PINS`` is the WAKING
#: roster every run requires, and this seat is served only when the arm is armed.
EMBEDDER: dict[str, Any] = {
    "weights": ("dmn/Qwen3-VL-8B-Instruct-Q4_K_M.gguf",),
    "sha256": "108e7ff92b78eefd3db4741885104acba514255c11b617d3c7b197a5f46efe89",
    "port": 8084,
    "model": "Qwen3-VL-8B-Instruct-Q4_K_M",
    # §2.1's line is ctx 4096, and the MEASURED 4936-5014 MiB footprint is at that
    # context: the chat seats' 16384 would buy nothing an embedding request uses.
    "ctx": 4096,
}

#: THE PLACEMENT (``seat-configs.md`` §4, MEASURED and landed 7c187ca): which Vulkan
#: device each seat is served on. The split is VRAM-justified, not speed-justified --
#: dmn 7437 + cen 5704 = 13141 MiB of the 9070's 16304, so the renderer (5953) and
#: the embedder (4936) cannot fit beside them and move to the A770's 16288 MiB.
#: The twin swaps WITH the waking dmn, so it stays on the dmn's card by construction.
#: Every serve line NAMES its device even where the device is the one llama.cpp would
#: enumerate first: placement is then in the argv the run logs, not in an assumption.
DEVICES: dict[str, str] = {
    "renderer": "Vulkan1",
    "embedder": "Vulkan1",
    "dmn": "Vulkan0",
    "cen": "Vulkan0",
    "dream": "Vulkan0",
}

#: What the helpers below resolve a seat name against: the waking roster PLUS the
#: twin and the embedder. ``describe_seats``/``bring_up`` keep reading ``PINS``, so
#: nothing that checks the waking roster learns about a seat it does not serve.
_PINS: dict[str, dict[str, Any]] = {**PINS, "dream": DREAM, "embedder": EMBEDDER}

#: The per-seat extra flags. Everything else is the shared serve line.
_EXTRA_ARGS: dict[str, tuple[str, ...]] = {
    # The twin dreams at the dream's own temperature (``DreamConfig.temperature``);
    # thinking ON is a REQUEST field (``chat_template_kwargs``), not a serve flag, so
    # the serve line stays the shared one.
    "dream": ("--temp", "0.9"),
    # The renderer does no reasoning; it is asked for prose at a low temp.
    "renderer": ("--temp", "0.5"),
    # The DMN is the hot sampler: the plan's T~1.0, pinned by the seat config.
    "dmn": ("--temp", "0.7"),
    # The CEN thinks, and an UNBOUNDED thought never terminates on a
    # translation ask -- see this module's docstring (MEASURED).
    "cen": ("--temp", "0.6", "--reasoning-budget", "512"),
    # The embeddings mode IS the flag pair (MEASURED as a refusal without the first:
    # HTTP 501, "This server does not support embeddings"), and ``last`` is REQUIRED
    # because this GGUF declares no pooling type. No --temp: an embedding is not
    # sampled.
    "embedder": ("--embeddings", "--pooling", "last"),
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


def vram_path() -> Path | None:
    """The amdgpu card's ``mem_info_vram_used``, or None when no amdgpu card is bound.

    The driver is the only stable name here: the index moved under the rebuild
    (MEASURED, ledger #1073), the driver did not.
    """

    for uevent in sorted(DRM_ROOT.glob("card*/device/uevent")):
        try:
            lines = uevent.read_text().splitlines()
        except OSError:
            continue
        if "DRIVER=amdgpu" in lines:
            return uevent.parent / "mem_info_vram_used"
    return None


def vram_mb() -> int:
    path = vram_path()
    if path is None:
        return -1
    try:
        return int(path.read_text().strip()) // 1048576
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
    return tuple(MODELS / name for name in _PINS[seat]["weights"])


def weights_present(seat: str) -> bool:
    return all(path.is_file() and path.stat().st_size > 0 for path in weights_paths(seat))


def endpoint_of(seat: str) -> str:
    env = {"renderer": "AION_RENDER_ENDPOINT", "dmn": "AION_DMN_ENDPOINT",
           "cen": "AION_CEN_ENDPOINT", "dream": "AION_DREAM_ENDPOINT"}.get(seat)
    # The embedder has no endpoint variable of its own: run 3's scope names its URL
    # (AION_MC_EMBEDDER), and that URL is what the serve is bound to.
    return ((env and os.environ.get(env)) or
            f"http://127.0.0.1:{_PINS[seat]['port']}").rstrip("/")


def health(base: str, timeout: float = 2.0) -> bool:
    for path in ("/health", "/v1/models"):
        try:
            with urllib.request.urlopen(base.rstrip("/") + path, timeout=timeout):
                return True
        except (urllib.error.URLError, socket.timeout, OSError):
            continue
    return False


def serve_argv(seat: str, port: int | None = None) -> list[str]:
    """The measured serve command for one seat, as an argv list.

    The placement flag is part of it for every seat: ``--device`` names the card
    ``seat-configs.md`` §4 puts that seat on, so the serve line the run logs is the
    placement rather than an assumption about what llama.cpp enumerates first.
    """

    binary = resolve_llama_bin()
    if binary is None:
        raise SeatError("no llama-server (set AION_LLAMA_BIN or run "
                        "real/llamacpp/build-llamacpp.sh)")
    pin = _PINS[seat]
    paths = weights_paths(seat)
    argv = [str(binary / "llama-server"), "-m", str(paths[0])]
    if seat in ("dmn", "dream"):
        # Both vision seats need their projector: the twin replays the day's IMAGES
        # (``DreamMaterial.image``), so a twin served without ``-mm`` would be a
        # text-only dream wearing the multimodal model's name. The embedder is the
        # one seat that serves this GGUF WITHOUT it (§2.1).
        argv += ["-mm", str(paths[1])]
    argv += ["-ngl", "99", "-c", str(pin.get("ctx", CTX)), "-fa", "on",
             "-ctk", "q8_0", "-ctv", "q8_0",
             "--host", "127.0.0.1", "--port", str(port or pin["port"])]
    if seat != "embedder":
        # ``--jinja`` is the chat template's door; an embeddings serve has no template.
        argv += ["--jinja"]
    argv += ["-np", "1", "--device", DEVICES[seat]]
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
    #: Where this serve should answer. ``None`` -- the waking seats -- means
    #: ``endpoint_of(seat)``; the sleep swap names its own endpoint so the seat it
    #: serves and the seat the dreamer CALLS are the same URL by construction.
    endpoint: str | None = None

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def _where(self) -> str:
        return (self.endpoint or endpoint_of(self.seat)).rstrip("/")

    def start(self, *, wait_s: float = 300.0) -> "Server":
        """Serve the seat, unless one already answers on its port."""

        if health(self._where()):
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
# The sleep swap
# --------------------------------------------------------------------------- #


def dream_port(endpoint: str) -> int:
    """The port a twin endpoint names, refusing one this box cannot serve.

    Split out of :class:`SeatSwap` so the SCOPE's preflight can apply the same rule
    before a run starts, rather than discovering it at the first sleep boundary.
    """

    parts = urllib.parse.urlsplit(endpoint.rstrip("/"))
    if parts.hostname not in ("127.0.0.1", "localhost", "::1"):
        raise SeatError(
            f"the dream arm's endpoint {endpoint} is not this box, so the sleep swap "
            f"cannot serve the twin there: name a local serve "
            f"(http://127.0.0.1:<port>), or run the twin yourself and point "
            f"AION_MC_DREAM at it")
    try:
        return int(parts.port or 80)
    except ValueError as exc:
        raise SeatError(f"the dream arm's endpoint {endpoint} has no usable port: "
                        f"{exc}") from exc


def embedder_port(endpoint: str) -> int:
    """The port an embedder endpoint names, refusing one this box cannot serve.

    The dream arm's own rule, one arm over: the run may serve the embedder only at a
    URL on this box. A URL elsewhere is somebody else's serve -- then the preflight's
    health check is the whole law -- and this box cannot start a process there.
    """

    parts = urllib.parse.urlsplit(endpoint.rstrip("/"))
    if parts.hostname not in ("127.0.0.1", "localhost", "::1"):
        raise SeatError(
            f"the embedder arm's endpoint {endpoint} is not this box, so the run "
            f"cannot serve the embedder there: name a local URL "
            f"(http://127.0.0.1:8084) and let the run bring the seat up, or run the "
            f"embedding serve yourself and point AION_MC_EMBEDDER at it")
    try:
        return int(parts.port or 80)
    except ValueError as exc:
        raise SeatError(f"the embedder arm's endpoint {endpoint} has no usable "
                        f"port: {exc}") from exc


class SeatSwap:
    """The sleep boundary's swap: the waking seat OUT, the dreaming twin IN, and back.

    WHY IT IS A BRACKET, NOT A PHASE. The harness's seat model is "the seats are
    brought up once and stopped once"; the swap adds no state to it, it brackets ONE
    ``World.sleep()``. So a dream happens with the twin resident and the waking DMN
    gone, and every other line of the run is what it was.

    WHY THE WAKING SEAT GOES. MEASURED: dmn+cen are ~13.2 GiB of this card's 15.9,
    and the twin is another ~5 GB checkpoint. Serving it beside them is an OOM in the
    middle of a measurement, which is the expensive kind of flake.

    FAIL-CLOSED, twice:
      * a waking seat that was REUSED (somebody else's serve) cannot be taken off the
        port, so the swap refuses instead of dreaming beside a model it cannot stop;
      * a twin endpoint that is not a local URL cannot be served by this box, so the
        swap refuses rather than dreaming at a seat it did not bring up.
    """

    def __init__(self, waking: Server | None, *, endpoint: str, log_path: Path) -> None:
        self.waking = waking
        self.endpoint = endpoint.rstrip("/")
        self.log_path = Path(log_path)
        self.twin: Server | None = None
        self.swaps = 0

    def __enter__(self) -> Server:
        port = dream_port(self.endpoint)
        if self.waking is not None:
            if self.waking.reused:
                raise SeatError(
                    f"the waking DMN was REUSED from {self.waking._where()} -- a "
                    f"serve this run did not start -- so the sleep swap cannot stop "
                    f"it to make room for the twin; start the run's own DMN serve "
                    f"(unset AION_DMN_ENDPOINT) and re-run")
            self.waking.stop()
        self.twin = Server("dream", port, self.log_path, endpoint=self.endpoint)
        self.twin.start()
        self.swaps += 1
        return self.twin

    def __exit__(self, *exc: object) -> None:
        if self.twin is not None:
            self.twin.stop()
            self.twin = None
        if self.waking is not None:
            self.waking.start()

    def as_dict(self) -> dict[str, Any]:
        return {"endpoint": self.endpoint, "swaps": self.swaps,
                "waking_reused": bool(self.waking.reused) if self.waking else None,
                "weights_present": weights_present("dream"),
                "weights": [str(path) for path in weights_paths("dream")]}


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
