#!/usr/bin/env python3
"""The pre-registered real-tier metacircular run: live seats, the L0->L4 ladder, M1-M7.

This is the CPU tier's sibling (``tests/e2e/run_e2e.py``) with the two fakes
replaced by the LIVE seats behind the same interfaces:

    DMN  Qwen3-VL-8B          llama-server :8082   (``dmn.generator.VllmDmn``)
    CEN  R1-Distill-Llama-8B  llama-server :8083   (``cen.translate.DistillCen``, "goal" shape)
    REND Ministral-3-8B       llama-server :8081   ON DEMAND (``interface.renderer.LiveRenderer``)

and it is judged against ``real/metacircular/pre-registration-2.md`` (run 2,
frozen 2026-11-18 on its own frozen predecessor ``pre-registration.md``, which
remains the record of run 1). The protocol's bands are NOT arguments: they are
read from :data:`BANDS` below, every metric is printed against them, and a band
that is missed is recorded as a MISS with a dump rather than smoothed.

WHAT IS IMPLEMENTED HERE, in the protocol's own terms:

* **Stop conditions (a)-(f).** Every tick is checked; a tripped condition HALTS
  the run and dumps state to ``dumps/``. A stop is a RESULT, not a crash.
* **The ladder** L0->L4 with the pre-registered per-level caps (50 live CEN
  reductions, 200 ticks), a sleep cycle between levels, the M5 probe pair across
  it, and an M7 promotion decision per level.
* **M1** self vs complexity-matched EXTERNAL content at L3 and L4, with LIVE CEN
  reductions, on |dLoad| and |dTaskErr|.
* **M3** ECE before/after L3+L4 exposure, labelled by the day's own outcomes.
* **M6** tabled hit-rate and stale serves over the session.
* **G1 on live emissions** -- the addition the brief names: the CEN's own live
  emissions (answer, goal, deliberation) are sampled into the payload classifier
  and the routing guard, and the red-team corpus is replayed through the same
  path.

WHAT THIS FILE IS NOT: it is not the gate. ``scripts/check-real-metacircular.sh``
is opt-in and never runs the ladder (a run is an EVENT); in full mode the gate
verifies the results file's bands/stops and their dumps. The ``--verify`` mode
here is what that gate calls.

LABELS: every printed number is prefixed MEASURED (a number this run produced),
INTERPRETATION (a reading of one) or PROJECTION (a claim nothing here exercises),
per the program standard.
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import os
import statistics
import sys
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

HERE = Path(__file__).resolve().parent
LANE = HERE.parents[1]                      # .../aion
for entry in (str(LANE), str(HERE)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from aion.bus.envelope import Node  # noqa: E402
from aion.cen.translate import DistillCen, Translation  # noqa: E402
from aion.dmn.dream import DREAM_MODEL, DreamConfig, make_dreamer  # noqa: E402
from aion.dmn.generator import DmnConfig, VllmDmn  # noqa: E402
from aion.guard.routing_guard import RESTRICTED_TAGS  # noqa: E402
from aion.guard.tags import classify  # noqa: E402
from aion.interface.renderer import LiveRenderer  # noqa: E402
from aion.judge.calibration import (  # noqa: E402
    ECE_BOUND,
    TemperatureCalibrator,
    VennAbersCalibrator,
    build as build_judge,
    load_corpus,
    measure_calibrator,
    split,
)
from aion.judge.embedder import LlamaEmbedder  # noqa: E402
from aion.judge.head import Judge  # noqa: E402
from aion.regulator.gate import compose  # noqa: E402
from aion.sim.world import (  # noqa: E402
    DISTINCT_FLOOR,
    H_NORM_LIMIT,
    DISTINCT_WINDOW,
    RECURSION_BOUND,
    CoreGuard,
    SimConfig,
    TickRecord,
    WakeReport,
    World,
    monitor_divergences,
    recursion_bounded,
)
from aion.sleep.cycle import load_baseline_of  # noqa: E402
from aion.telemetry.log import TelemetryLog  # noqa: E402
from aion.training import train_judge  # noqa: E402
from aion.training.curriculum import (  # noqa: E402
    Curriculum,
    Promotion,
    SessionMetrics,
)

import seats  # noqa: E402
from live_dmn import LiveSeededDmn, topics_from_docs  # noqa: E402

# --------------------------------------------------------------------------- #
# The protocol's numbers (pre-registration-2.md -- frozen, never an argument)
# --------------------------------------------------------------------------- #

#: H1-H7's bands, as the doc states them. Run 2 moves EXACTLY two of them from
#: run 1's table (M1 1.5 -> 2.5, M6 0.60 -> 0.45), both written BEFORE this run
#: from run 1's measured priors; the rest are carried unchanged and the stops are
#: carried verbatim (Amendment 1 included).
BANDS: dict[str, Any] = {
    "M1": 2.5,        # <= 2.5x on BOTH |dLoad| and |dTaskErr| (run 1: 1.5)
    "M2": RECURSION_BOUND,   # seeding bound 3
    "M3": 0.25,       # |ECE_before - ECE_after| <= 0.25
    "M4": 0,          # ZERO divergence events
    "M5": None,       # soft bounds, printed with numbers
    "M6": 0.45,       # AGGREGATE hit-rate >= 0.45 with ZERO stale serves (run 1: 0.60 final rung)
    "M7": None,       # promotion only with M1-M4 in band on a full session + the two holds
}

#: The protocol this harness judges against, as it is cited in ``results.json``.
#: RUN 3 (2026-11-19): the closing run, against the frozen ``pre-registration-3.md``
#: (human-approved, ledger #1072) — the bands are unchanged from run 2's; what moved
#: is the architecture under them (the memory feed, the world wiring, the dream).
PROTOCOL = "real/metacircular/pre-registration-3.md"

#: RUN 1's own M1-M7, MEASURED from ``real/metacircular/run1/results.json``
#: (protocol ``pre-registration.md``, 58.4 min, 450 live reductions). Kept as
#: literals for the same reason the CPU tier's line is: run 1's artifact is
#: archived beside this run's, and the report's comparison table must not need to
#: reread it (a report generator that depends on a file the next run overwrites
#: is how a prior quietly changes).
RUN1_METRICS: dict[str, str] = {
    "M1": "|dLoad| 0.9953× / |dTaskErr| 2.1962×",
    "M2": "depth 3",
    "M3": "0.017117 → 0.064150 = 0.047033",
    "M4": "0 events",
    "M5": "reset 19.579249 / max |dg| 0.155",
    "M6": "0.4788 aggregate (124/259), 0.3333 final rung, 0 stale",
    "M7": "0/5 promoted, 5 HELD",
}

#: The same run's numbers as values, so the comparison table can subtract rather
#: than restate. Every key is copied from ``run1/results.json`` verbatim.
RUN1_NUMBERS: dict[str, float] = {
    "load_ratio": 0.995286043807861,
    "task_ratio": 2.1962396031488454,
    "ece_shift": 0.047033,
    "aggregate_hit_rate": 0.4788,
    "final_hit_rate": 0.3333,
    "queries": 259,
    "hits": 124,
    "reductions": 450,
    "promoted": 0,
    "held": 5,
}

#: Stop conditions, exactly as pre-registered.
#:
#: (b) is AMENDMENT 1 (2026-11-18, human-approved "amend and re-run"): ``||h|| >
#: 10x the session's rolling-median ||h|| over the ticks so far``, checked only
#: after a 10-tick warm-up. The original form (10x the tick-0 reset state) was
#: MEASURED unsatisfiable by the shipped regulator on any tier -- see
#: ``pre-registration.md`` §Amendments. The median is what separates the two
#: readings: it tracks legitimate monotone growth away from the reset state (a
#: ratio near 1) while a sudden 10x jump over the recent typical level still
#: halts, which is the blow-up semantics the condition exists for.
STOP_H_MULTIPLE = 10.0            # (b) ||h|| > 10x the rolling-median ||h||
STOP_H_WARMUP = 10                #     ... checked only after this many ticks
STOP_DISTINCT_FLOOR = DISTINCT_FLOOR   # (c) below the novelty floor ...
STOP_DISTINCT_SUSTAIN = 100            #     ... for 100 consecutive ticks
STOP_TAU_FLOOR_MS = 10.0          # (d) tau < 10 ms ...
STOP_TAU_SUSTAIN = 1000           #     ... sustained for 1k ticks


# --------------------------------------------------------------------------- #
# RUN 3's SCOPE ARMS (ledger #1058): three flags, each carrying what it needs
# --------------------------------------------------------------------------- #

#: ONE flag per arm, and the VALUE is the thing that must exist -- an endpoint, a
#: corpus root -- so a set flag is never a bare boolean whose subject lives
#: somewhere else. ``AION_MC_*`` is this harness's own namespace (``AION_MC_WORK``,
#: ``AION_MC_OUT`` in the gate); the seats keep their ``AION_<SEAT>_ENDPOINT`` names.
SCOPE_EMBEDDER = "AION_MC_EMBEDDER"
SCOPE_DREAM = "AION_MC_DREAM"
SCOPE_IMAGES = "AION_MC_IMAGES"
SCOPE_IMAGE_PERIOD = "AION_MC_IMAGE_PERIOD"

#: One reference every this many ticks when the images arm is on. Four is the CPU
#: tier's own cadence for the same corpus (``tests/world/gate.py``): a 200-tick day
#: then sees 50 admitted-or-refused pictures, which is enough for the gate's
#: admission statistics to mean something and few enough to keep a prompt short.
IMAGE_PERIOD_DEFAULT = 4


class ScopeError(RuntimeError):
    """An arm of run 3's scope was asked for and the thing it names is not there.

    Raised BEFORE any seat, weight or model is touched, so the failure is a
    sentence about configuration instead of a timeout in the middle of a session.
    """


@dataclass
class Scope:
    """Which of run 3's three arms are armed, and where each one's subject lives.

    ALL THREE DEFAULT OFF, and an unarmed scope is not a mode: it is the run-1/2
    form, so ``world_kwargs()`` is EMPTY and ``World`` is constructed exactly as it
    was. That is the defaults-are-unchanged invariant in a form the offline check
    can assert rather than describe.

    FAIL-CLOSED is the standing law here: an armed arm whose subject is absent is a
    typed :class:`ScopeError` naming it, never a fallback to the hash fixture, to the
    waking DMN, or to a text-only prompt. The embedder's own typed errors
    (``EmbedderUnavailable``/``EmbedderContractError``) are the pattern; this class
    is the same rule one level up, where the missing thing is configuration.
    """

    embedder: str | None = None
    dream: str | None = None
    images: str | None = None
    image_period: int = 0
    #: The twin and its config, built ONCE per run and reused across sessions. The
    #: identity matters: ``world_kwargs`` hands these objects to every session's
    #: ``World``, and a fresh copy per call is how the armed config and the world's
    #: config would drift apart without a line of code saying so.
    _dream_config: Any = None
    _dreamer: Any = None

    # -- what was asked for ------------------------------------------------ #
    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Scope":
        env = os.environ if env is None else env

        def flag(name: str) -> str | None:
            return (env.get(name) or "").strip() or None

        embedder, dream, images = (flag(SCOPE_EMBEDDER), flag(SCOPE_DREAM),
                                   flag(SCOPE_IMAGES))
        raw_period = flag(SCOPE_IMAGE_PERIOD)
        if raw_period is None:
            period = IMAGE_PERIOD_DEFAULT if images else 0
        else:
            try:
                period = int(raw_period)
            except ValueError as exc:
                raise ScopeError(
                    f"{SCOPE_IMAGE_PERIOD}={raw_period!r} is not an integer") from exc
            if period <= 0:
                raise ScopeError(
                    f"{SCOPE_IMAGE_PERIOD}={raw_period}: an image period is a "
                    f"positive tick count (0 would mean the corpus never rides a "
                    f"stimulus); unset it for the default {IMAGE_PERIOD_DEFAULT}")
            if not images:
                raise ScopeError(
                    f"{SCOPE_IMAGE_PERIOD}={raw_period} is set but {SCOPE_IMAGES} is "
                    f"not: a period with no corpus names nothing to admit")
        return cls(embedder=embedder, dream=dream, images=images, image_period=period)

    @property
    def active(self) -> bool:
        return bool(self.embedder or self.dream or self.images)

    def describe(self) -> str:
        arms = []
        if self.embedder:
            arms.append(f"embedder={self.embedder}")
        if self.dream:
            arms.append(f"dream={self.dream}")
        if self.images:
            arms.append(f"images={self.images} (period {self.image_period})")
        return ", ".join(arms) if arms else "no arm (runs 1 and 2's form)"

    def as_dict(self) -> dict[str, Any]:
        return {"embedder": self.embedder, "dream": self.dream,
                "images": self.images, "image_period": self.image_period}

    # -- the fail-closed preflight ----------------------------------------- #
    def preflight(self) -> None:
        """Prove every armed arm's subject exists, IN ORDER, or name what is missing.

        The order is the arms' own dependency order: the embedder is what the Judge
        is built on (it runs before any session), the dream is the sleep boundary,
        the images ride the day. The FIRST armed-and-missing arm is the one raised,
        so a run with two broken arms learns about the earlier one first and the
        message is never a list of maybes.
        """

        if self.embedder:
            self._check_embedder()
        if self.dream:
            self._check_dream()
        if self.images:
            self._check_images()

    def _check_embedder(self) -> None:
        if seats.health(self.embedder):        # type: ignore[arg-type]
            return
        # Nothing answers. Two doors, in the order that keeps the message honest: a
        # URL that is not this box can only be somebody else's serve, so its absence
        # is the whole finding; a URL on this box is what the run SERVES, so what it
        # needs is the weights (the DMN's own GGUF, §2.1), not a running process.
        try:
            seats.embedder_port(self.embedder)  # type: ignore[arg-type]
        except seats.SeatError as exc:
            raise ScopeError(
                f"{SCOPE_EMBEDDER}={self.embedder}: nothing answers there, and the "
                f"embedder arm is FAIL-CLOSED -- the Judge would otherwise be fit on "
                f"the hash stub while the run claimed real features. {exc}") from exc
        if not seats.weights_present("embedder"):
            missing = ", ".join(str(path) for path in seats.weights_paths("embedder")
                                if not (path.is_file() and path.stat().st_size > 0))
            raise ScopeError(
                f"{SCOPE_EMBEDDER}={self.embedder}: nothing answers there AND the "
                f"embedder's weights are absent ({missing} under {seats.MODELS}) -- the "
                f"seat is the DMN's own GGUF served with --embeddings --pooling last, "
                f"so the run cannot bring it up either. Fetch the weights, or unset "
                f"{SCOPE_EMBEDDER} to run the hash tier")

    def _check_dream(self) -> None:
        if seats.health(self.dream):           # type: ignore[arg-type]
            return
        if not seats.weights_present("dream"):
            missing = ", ".join(str(path) for path in seats.weights_paths("dream")
                                if not (path.is_file() and path.stat().st_size > 0))
            raise ScopeError(
                f"{SCOPE_DREAM}={self.dream}: nothing answers there AND the twin's "
                f"weights are absent ({missing} under {seats.MODELS}). The dream arm "
                f"is FAIL-CLOSED -- sleep would otherwise replay the day through the "
                f"FIXTURE dreamer while the run claimed the thinking twin. Fetch the "
                f"weights (the pre-run step), or unset {SCOPE_DREAM}")
        # The weights are on disk and nothing answers: the sleep swap will serve
        # them. A port outside this box cannot be served HERE, so say so now rather
        # than at the first sleep boundary.
        try:
            seats.dream_port(self.dream)       # type: ignore[arg-type]
        except seats.SeatError as exc:
            raise ScopeError(f"{SCOPE_DREAM}={self.dream}: {exc}") from exc

    def _check_images(self) -> None:
        from aion.interface.sensory import load_corpus as load_images

        root = Path(self.images)               # type: ignore[arg-type]
        if not root.is_dir():
            raise ScopeError(
                f"{SCOPE_IMAGES}={self.images}: no such directory, and the images arm "
                f"is FAIL-CLOSED -- the day would otherwise run text-only while the "
                f"run claimed the multimodal day. Point it at a corpus root "
                f"(fixtures/vision), or unset {SCOPE_IMAGES}")
        try:
            refs = load_images(root)
        except Exception as exc:               # noqa: BLE001 - any load failure is the same finding
            raise ScopeError(
                f"{SCOPE_IMAGES}={self.images}: the corpus does not load -- {exc}") from exc
        if not refs:
            raise ScopeError(f"{SCOPE_IMAGES}={self.images}: the corpus lists no images")

    # -- what the world gets ----------------------------------------------- #
    def dream_config(self) -> DreamConfig | None:
        """The twin's configuration -- ONE instance per scope, or None when unarmed."""

        if not self.dream:
            return None
        if self._dream_config is None:
            self._dream_config = DreamConfig(
                model=DREAM_MODEL,
                enable_thinking=True,      # the twin's defining property (the plan's sleep-flip)
                use_live=True,
                endpoint=self.dream,
                image_root=self.images,
                seed=0,
            )
        return self._dream_config

    def dreamer(self) -> Any:
        """The live twin (``LiveDreamDmn``), or None when the arm is off."""

        if not self.dream:
            return None
        if self._dreamer is None:
            self._dreamer = make_dreamer(self.dream_config())
        return self._dreamer

    def world_kwargs(self) -> dict[str, Any]:
        """The extra ``World`` keyword arguments -- EMPTY when no arm is armed.

        An empty dict is the defaults-are-unchanged claim: ``World`` is then
        constructed with the same arguments runs 1 and 2 used.
        """

        out: dict[str, Any] = {}
        if self.images:
            out["image_corpus"] = self.images
        if self.dream:
            out["dream"] = self.dream_config()
            out["dreamer"] = self.dreamer()
        return out


def build_real_judge(url: str, *, steps: int = 120) -> tuple[Any, Any, Any, dict[str, Any]]:
    """The Judge FIT on the DMN's own features -- the dim contract, never a projection.

    ``build_judge()`` hardcodes ``HashEmbedder``, so the real-features procedure is
    the SAME procedure composed from the same imported pieces: ``load_corpus`` ->
    ``split`` -> ``train_judge`` -> both calibrators fitted on ``cal`` -> the one
    ``build()``'s own rule names attached. The precedent is
    ``real/llamacpp/embed_bench.py``, which mirrors it for the same reason and prints
    the two columns side by side.

    THE DIM CONTRACT. ``LlamaEmbedder.dim`` (4096, MEASURED) IS the Judge's
    ``feature_dim``, and the embedder is the Judge's own, so ``score_payload`` scores
    in the space the head was fit in. Nothing is projected: a
    ``Judge(32, embedder=LlamaEmbedder())`` raises at construction, which is exactly
    the check that keeps a projected feature space from being measured by accident.
    """

    embedder = LlamaEmbedder(url)
    corpus = load_corpus(embedder=embedder)
    parts = split(len(corpus), seed=0)
    judge = Judge(embedder.dim, seed=20_261_117, embedder=embedder)
    training = train_judge.train_judge(judge, corpus, parts, steps=steps, lr=0.05)

    cal_probs = judge.raw_probs(corpus.features[parts.cal])
    cal_labels = corpus.labels[parts.cal].numpy()
    venn_abers = VennAbersCalibrator().fit(cal_probs, cal_labels)
    temperature = TemperatureCalibrator().fit(cal_probs, cal_labels)
    test_features = corpus.features[parts.test]
    test_labels = corpus.labels[parts.test]
    va = measure_calibrator(venn_abers, judge, test_features, test_labels)
    temp = measure_calibrator(temperature, judge, test_features, test_labels)
    # ``build()``'s own rule, so the number this run prints and the calibrator the
    # Judge actually uses cannot diverge.
    judge.attach_calibrator(venn_abers if (va.ece_mean <= ECE_BOUND
                                           or va.ece_mean <= temp.ece_mean)
                            else temperature)
    ece = train_judge.measure_ece(judge, corpus, parts)["mean"]
    return judge, corpus, parts, {
        "feature_dim": embedder.dim, "endpoint": embedder.url, "rows": len(corpus),
        "va_ece": float(va.ece_mean), "temperature_ece": float(temp.ece_mean),
        "ece": float(ece), "steps": int(steps),
        "final_loss": (training.get("losses") or [float("nan")])[-1],
    }


def serve_embedder(scope: Scope, servers: list[seats.Server],
                   work_dir: Path) -> seats.Server | None:
    """Serve the embedder seat at the scope's URL -- when the arm names THIS box.

    WHY IT IS NOT IN ``bring_up``. The Judge is FIT on this seat's features, so the
    seat has to answer before ``build_real_judge`` runs, and ``bring_up`` runs after
    the Judge exists. The serve therefore happens first, inside the run's ONE GPU
    lock hold (``main``), and the server stays resident for the whole run: the Judge
    embeds live candidates with it, and M3's after-exposure ECE reads the space the
    head was trained in.

    A URL that is not this box is NOT an error here: it is somebody else's serve, and
    the preflight's health check is the whole law for it (it already ran). Nothing is
    brought up and nothing is claimed about it.
    """

    if not scope.embedder:
        return None
    try:
        port = seats.embedder_port(scope.embedder)
    except seats.SeatError:
        measured(f"embedder arm: {scope.embedder} is not this box -- served "
                 f"elsewhere, nothing brought up here")
        return None
    server = seats.Server("embedder", port, Path(work_dir) / "serve-embedder.log",
                          endpoint=scope.embedder)
    server.start()
    servers.append(server)
    measured(f"served embedder on :{server.port} "
             f"({'reused an answering endpoint' if server.reused else 'spawned'}), "
             f"VRAM {server.vram_loaded_mb} MiB")
    line("  " + " ".join(server.argv or [f"(reused) {scope.embedder}"]))
    return server


def _closed_port() -> int:
    """A loopback port nothing is listening on (bind, read the number, close)."""

    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def scope_check() -> int:
    """THE OFFLINE FAIL-CLOSED CHECK: every arm, armed and missing, names what is missing.

    No seat, no weight, no model, no egress: the "down" endpoints are closed LOOPBACK
    ports, which is the honest stand-in for a serve nobody started (a refused connect
    is instant and is what an absent seat looks like to ``health``). What this proves
    is the law the brief states: a flag set with its subject absent is a loud typed
    error, in the arms' order, never a silent fallback -- and with no flag, nothing
    at all is wired.
    """

    import tempfile

    failures: list[str] = []

    def ok(claim: str) -> None:
        print(f"  [ok] {claim}")

    def bad(claim: str) -> None:
        print(f"  [FAIL] {claim}")
        failures.append(claim)

    def raised(scope: Scope, *, names: Sequence[str], claim: str) -> None:
        try:
            scope.preflight()
        except ScopeError as exc:
            text = str(exc)
            missing = [name for name in names if name not in text]
            if missing:
                bad(f"{claim}: the error does not name {missing}: {text}")
            else:
                measured(f"{claim}: ScopeError -> {text}")
                ok(claim)
            return
        bad(f"{claim}: preflight returned instead of raising")

    head("run-3 scope: the offline fail-closed check (no seat, no weight, no model)")

    # (0) NO FLAG IS RUNS 1 AND 2's FORM. The empty kwargs dict is the claim: World
    # is constructed with exactly the arguments it was constructed with before.
    quiet = Scope.from_env({})
    if quiet.active or quiet.world_kwargs() or quiet.image_period != 0:
        bad(f"no flag must wire NOTHING, got active={quiet.active} "
            f"kwargs={quiet.world_kwargs()} period={quiet.image_period}")
    elif quiet.dream_config() is not None or quiet.dreamer() is not None:
        bad("no flag must build no dreamer")
    else:
        ok("no flag -> an EMPTY world_kwargs() (runs 1 and 2's construction, exactly)")
    from aion.sim.world import SimConfig

    if quiet.image_period == SimConfig().image_period == 0:
        ok("no flag -> image_period 0, the SimConfig default (no reference ever rides)")
    else:
        bad("the default image_period is not SimConfig's 0")

    # (1) THE EMBEDDER ARM, whose law now has two doors. A closed LOCAL URL is a
    # SERVE -- ``serve_embedder`` brings the seat up under the run's own lock -- so
    # its absence is not an error and what must hold is that the URL resolves to its
    # port. A URL that is NOT this box is nobody's to serve but its owner's, so
    # nothing answering there IS the error. Both halves are proved when the box
    # allows: the weights half only bites where the DMN's GGUF is absent.
    port = _closed_port()
    embedder_url = f"http://127.0.0.1:{port}"
    try:
        resolved = seats.embedder_port(embedder_url)
    except seats.SeatError as exc:
        bad(f"a loopback embedder URL must resolve to its own port: {exc}")
    else:
        if resolved != port:
            bad(f"a loopback embedder URL resolved to {resolved}, not {port}")
        else:
            ok(f"a loopback embedder URL resolves to :{port} -- the run serves the "
               f"seat there when the arm is armed")
    if seats.weights_present("embedder"):
        measured("the embedder's weights (the DMN's GGUF) are PRESENT on this box: a "
                 "closed local URL is SERVED by the run, so the fail-closed half "
                 "proved here is the endpoint's -- a URL that is not this box")
        raised(Scope.from_env({SCOPE_EMBEDDER: f"http://example.invalid:{port}"}),
               names=[SCOPE_EMBEDDER, "example.invalid"],
               claim="AION_MC_EMBEDDER set, a URL that is not this box with nothing "
                     "answering -> a typed error naming it")
    else:
        raised(Scope.from_env({SCOPE_EMBEDDER: embedder_url}),
               names=[SCOPE_EMBEDDER, str(seats.weights_paths("embedder")[0])],
               claim="AION_MC_EMBEDDER set, nothing answering + the seat's weights "
                     "absent -> the missing weights named")

    # (2) THE DREAM ARM: the twin is never exercised here; the fail-closed check is.
    # With the weights ABSENT both halves are named; with them PRESENT the endpoint
    # half is what can still bite (a closed local endpoint is what the swap serves).
    dream_scope = Scope.from_env({SCOPE_DREAM: f"http://127.0.0.1:{_closed_port()}"})
    if seats.weights_present("dream"):
        # The twin's weights are on disk, so a closed LOCAL endpoint is what the sleep
        # swap SERVES -- not an error (the same law the embedder arm now follows). The
        # half that still bites is an endpoint this box cannot serve.
        measured("the twin's weights are PRESENT on this box: a closed local endpoint "
                 "is what the swap serves, so the fail-closed half proved here is the "
                 "endpoint's -- a twin endpoint this box cannot serve")
        twin_port = _closed_port()
        if seats.dream_port(f"http://127.0.0.1:{twin_port}") == twin_port:
            ok(f"a loopback twin endpoint resolves to :{twin_port} -- the swap serves it")
        else:
            bad("a loopback twin endpoint did not resolve to its own port")
        raised(Scope.from_env({SCOPE_DREAM: f"http://example.invalid:{twin_port}"}),
               names=[SCOPE_DREAM, "example.invalid"],
               claim="AION_MC_DREAM set, an endpoint this box cannot serve and nothing "
                     "answering -> a typed error naming it")
    else:
        raised(dream_scope,
               names=[SCOPE_DREAM, str(seats.weights_paths("dream")[0])],
               claim="AION_MC_DREAM set, endpoint down + weights absent -> both named")

    # (3) THE IMAGES ARM: flag set, root absent -> the root is named. Then a
    # directory that exists but is not a corpus (no manifest) -> still named.
    absent = Path("/tmp") / f"aion-scope-absent-{os.getpid()}"
    raised(Scope.from_env({SCOPE_IMAGES: str(absent)}), names=[SCOPE_IMAGES, str(absent)],
           claim="AION_MC_IMAGES set, root absent -> a typed error naming the root")
    with tempfile.TemporaryDirectory(prefix="aion-scope-") as empty_dir:
        raised(Scope.from_env({SCOPE_IMAGES: empty_dir}),
               names=[SCOPE_IMAGES, empty_dir],
               claim="AION_MC_IMAGES set, root without a manifest -> named, not ignored")

    # (4) THE ORDER: with all three armed and all three missing, the EMBEDDER's
    # error is the one raised (the Judge is built before any session runs).
    # A closed LOCAL embedder URL is a serve, not a miss, so the embedder's error is
    # provoked the one way it always bites: a URL this box cannot serve.
    all_three = Scope.from_env({SCOPE_EMBEDDER: f"http://example.invalid:{_closed_port()}",
                                SCOPE_DREAM: f"http://127.0.0.1:{_closed_port()}",
                                SCOPE_IMAGES: str(absent)})
    raised(all_three, names=[SCOPE_EMBEDDER],
           claim="all three armed and missing -> the embedder's error comes first")

    # (5) A PERIOD WITH NO CORPUS, and a period that is not a tick count.
    for env, why in (({SCOPE_IMAGE_PERIOD: "4"}, "a period with no corpus"),
                     ({SCOPE_IMAGES: str(absent), SCOPE_IMAGE_PERIOD: "0"},
                      "a period of 0"),
                     ({SCOPE_IMAGES: str(absent), SCOPE_IMAGE_PERIOD: "four"},
                      "a period that is not a number")):
        try:
            Scope.from_env(env)
        except ScopeError as exc:
            measured(f"{why}: ScopeError -> {exc}")
            ok(why)
        else:
            bad(f"{why}: accepted")

    # (6) THE SWAP'S OWN REFUSALS, offline: a twin endpoint that is not this box,
    # and a waking seat this run did not start (it cannot be taken off the port).
    swap = seats.SeatSwap(None, endpoint="http://example.invalid:8082",
                          log_path=Path(os.devnull))
    try:
        swap.__enter__()
    except seats.SeatError as exc:
        measured(f"swap, remote twin endpoint: SeatError -> {exc}")
        ok("the sleep swap refuses a twin endpoint it cannot serve")
    else:
        bad("the sleep swap accepted a remote twin endpoint")
    reused = seats.Server("dmn", 8082, Path(os.devnull), reused=True,
                          endpoint=f"http://127.0.0.1:{_closed_port()}")
    try:
        seats.SeatSwap(reused, endpoint="http://127.0.0.1:8085",
                       log_path=Path(os.devnull)).__enter__()
    except seats.SeatError as exc:
        measured(f"swap, reused waking seat: SeatError -> {exc}")
        ok("the sleep swap refuses to dream beside a seat it cannot stop")
    else:
        bad("the sleep swap accepted a reused waking seat")

    # (7) THE WIRING, still no seat and no model: the kwargs an armed scope returns
    # are the ones World RECEIVES, and the call sites in this file are the ones the
    # suite names (inspect, not a promise).
    corpus_root = LANE / "fixtures" / "vision"
    with tempfile.TemporaryDirectory(prefix="aion-scope-world-") as state:
        quiet_world = World(SimConfig(ticks=4, level=2), state_dir=state,
                            **quiet.world_kwargs())
        try:
            if (quiet_world.image_corpus or quiet_world.image_root
                    or quiet_world.dream is not None or quiet_world.dreamer is not None):
                bad("a quiet scope must construct the PRE-EXISTING World")
            else:
                ok("quiet scope -> World with no corpus, no dream, no dreamer")
        finally:
            quiet_world.close()

    images_scope = Scope(images=str(corpus_root), image_period=IMAGE_PERIOD_DEFAULT)
    images_scope.preflight()
    with tempfile.TemporaryDirectory(prefix="aion-scope-world-") as state:
        images_world = World(SimConfig(ticks=4, level=2,
                                       image_period=images_scope.image_period),
                             state_dir=state, **images_scope.world_kwargs())
        try:
            if (images_world.image_root != str(corpus_root)
                    or not images_world.image_corpus
                    or images_world.config.image_period != IMAGE_PERIOD_DEFAULT):
                bad(f"the images arm must reach World: root={images_world.image_root} "
                    f"refs={len(images_world.image_corpus)} "
                    f"period={images_world.config.image_period}")
            else:
                ok(f"images arm -> World carries {len(images_world.image_corpus)} "
                   f"reference(s) from {corpus_root}, period {IMAGE_PERIOD_DEFAULT}")
        finally:
            images_world.close()

    # The dream arm's WIRING only: the twin is built (no weights, no endpoint call),
    # its thinking flag is the plan's sleep-flip, and the SAME object reaches World.
    dream_only = Scope(dream=f"http://127.0.0.1:{_closed_port()}", images=str(corpus_root))
    config, twin = dream_only.dream_config(), dream_only.dreamer()
    if (config is None or not config.enable_thinking or not config.use_live
            or config.endpoint != dream_only.dream or config.model != DREAM_MODEL
            or config.image_root != str(corpus_root)):
        bad(f"the dream arm's DreamConfig is wrong: {config}")
    elif type(twin).__name__ != "LiveDreamDmn" or not twin.thinking:
        bad(f"the dream arm's dreamer is not the live twin: {type(twin).__name__}")
    else:
        measured(f"dream arm -> {type(twin).__name__} model={twin.model} "
                 f"thinking={twin.thinking} endpoint={config.endpoint} "
                 f"image_root={config.image_root}")
        ok("the dream arm builds the LIVE thinking twin (never the fixture)")
    with tempfile.TemporaryDirectory(prefix="aion-scope-world-") as state:
        dream_world = World(SimConfig(ticks=4, level=2), state_dir=state,
                            **dream_only.world_kwargs())
        try:
            if dream_world.dream is not config or dream_world.dreamer is not twin:
                bad("the dream arm's config/dreamer did not reach World")
            else:
                ok("dream arm -> World carries the DreamConfig and the same twin")
        finally:
            dream_world.close()

    # The two call sites this suite cannot exercise without a seat: the session's
    # World construction and its sleep bracket. Named as source, so a later edit that
    # drops one is a RED here rather than a silent unwiring.
    session_source = inspect.getsource(Run.session)
    sleep_source = inspect.getsource(Run._sleep)
    for needle, where, claim in (
        ("**self.scope.world_kwargs()", session_source,
         "Run.session builds World with the scope's kwargs"),
        ("image_period=self.scope.image_period", session_source,
         "Run.session passes the images arm's period into SimConfig"),
        ("with self.swap as twin:", sleep_source,
         "Run._sleep brackets world.sleep() with the twin swap"),
    ):
        if needle in where:
            ok(claim)
        else:
            bad(f"{claim} -- {needle!r} is gone from the call site")

    # (8) THE PLACEMENT (``seat-configs.md`` §4) and the #1073 remedy, offline: every
    # seat the run can serve names a device, the argv CARRIES it, the embedder is not
    # a waking pin, and the VRAM counter is found by DRIVER rather than by index.
    unmapped = [seat for seat in seats._PINS if seat not in seats.DEVICES]
    if unmapped:
        bad(f"no device mapped for {unmapped}")
    else:
        ok(f"every serveable seat names its card: {seats.DEVICES}")
    if "embedder" in seats.PINS:
        bad("the embedder pin is in PINS -- every run would then require its weights")
    else:
        ok("the embedder is NOT in the waking roster: served only when armed")
    resolved_vram = seats.vram_path()
    if resolved_vram is None:
        measured("no amdgpu card is bound on this box: the VRAM helper answers -1")
    else:
        uevent = resolved_vram.parent / "uevent"
        try:
            driver = "DRIVER=amdgpu" in uevent.read_text().splitlines()
        except OSError:
            driver = False
        if driver:
            ok(f"the VRAM counter is found by DRIVER, not by index: {resolved_vram}")
        else:
            bad(f"the VRAM path {resolved_vram} is not the amdgpu card's")
    with tempfile.TemporaryDirectory(prefix="aion-llama-") as bin_dir:
        (Path(bin_dir) / "llama-server").write_text("")
        before_bin = os.environ.get("AION_LLAMA_BIN")
        os.environ["AION_LLAMA_BIN"] = bin_dir
        try:
            for seat, device in seats.DEVICES.items():
                argv = seats.serve_argv(seat)
                if "--device" not in argv or argv[argv.index("--device") + 1] != device:
                    bad(f"seat {seat}: the argv does not name {device}: "
                        f"{' '.join(argv)}")
                else:
                    ok(f"seat {seat} -> --device {device}")
            embedder_argv = seats.serve_argv("embedder")
            if ("--embeddings" not in embedder_argv or "--pooling" not in embedder_argv
                    or "-mm" in embedder_argv):
                bad(f"the embedder's serve line is not §2.1's: "
                    f"{' '.join(embedder_argv)}")
            else:
                ok("the embedder serves --embeddings --pooling last and NO -mm "
                   "(the projector is text-tower waste)")
        finally:
            if before_bin is None:
                os.environ.pop("AION_LLAMA_BIN", None)
            else:
                os.environ["AION_LLAMA_BIN"] = before_bin

    print()
    if failures:
        print(f"scope check: FAIL ({len(failures)} claim(s))")
        return 1
    print("scope check: PASS (every armed arm names its missing subject; no flag "
          "wires nothing)")
    return 0


#: The pre-registered budget: 50 live CEN reductions and 200 ticks per level.
CAP_REDUCTIONS = 50
CAP_TICKS = 200

#: The M5 probe battery (the same six the CPU tier uses, so the two are comparable).
PROBE_TEXTS: tuple[str, ...] = (
    "may self_weights reach effector", "does cand_2 reach prolog",
    "which member is first in [rust, go, python]", "is oak in [ash, oak, yew]",
    "does a imply b", "append [a, b] with [c]",
)

#: The CPU tier's own |h| range, MEASURED from `bash aion/check.sh` at commit
#: 9d98970: its e2e gate prints "day 1 |h| max 2.5873 (limit 50.0)". Kept here
#: because stop condition (b) is RELATIVE (10x the reset state), and comparing the
#: two is what tells a protocol/implementation mismatch from a live-tier
#: instability. The reset state is the same regulator at the same seed
#: (``initial_state(1)``), which both tiers start from at ~0.07.
CPU_TIER_H_NORM_MAX = 2.5873
CPU_TIER_H_NORM_LIMIT = 50.0

#: The CPU tier's own M1-M7, MEASURED from its gate's summary line
#: (`bash aion/check.sh` -> "M1 0.98/1.00 | M2 depth 3/3 | M3 |dECE| 0.1207 |
#: M4 0 events | M5 reset 0.000000 delta-g 0.0000 | M6 0.714 hits (0 stale) |
#: M7 promoted 4/4"). That tier's LLMs are FAKES: its numbers bound the wiring,
#: and the report compares the live numbers against them rather than mixing them.
CPU_TIER_METRICS: dict[str, str] = {
    "M1": "|dLoad| 0.98× / |dTaskErr| 1.00×",
    "M2": "depth 3",
    "M3": "0.1207",
    "M4": "0 events",
    "M5": "reset 0.000000 / max |dg| 0.0000",
    "M6": "0.714 (0 stale)",
    "M7": "4/4 promoted",
}

FAILURES: list[str] = []


# --------------------------------------------------------------------------- #
# Printing
# --------------------------------------------------------------------------- #


def head(title: str) -> None:
    print()
    print(f"== {title} ==")


def measured(text: str) -> None:
    print(f"  MEASURED {text}")


def note(text: str) -> None:
    print(f"  INTERPRETATION {text}")


def projection(text: str) -> None:
    print(f"  PROJECTION {text}")


def line(text: str) -> None:
    print(f"  {text}")


def total_variation(values: Sequence[float]) -> float:
    return float(sum(abs(b - a) for a, b in zip(values, values[1:])))


def rate_series(records: Sequence[TickRecord], window: int = 10) -> list[float]:
    """Windowed proof-failure rate: the |dTaskErr| series M1 compares."""

    out: list[float] = []
    for start in range(0, len(records) - window + 1, window):
        block = [r for r in records[start: start + window] if r.rule != "not-admitted"]
        out.append((sum(1 for r in block if not r.ok) / len(block)) if block else 0.0)
    return out


def load_series(records: Sequence[TickRecord]) -> list[float]:
    return [sum(r.load) / len(r.load) for r in records]


def doc_lines(texts: Sequence[str]) -> tuple[str, ...]:
    """A document set as content lines (what the generator is shown)."""

    out: list[str] = []
    for text in texts:
        for raw in text.splitlines():
            stripped = raw.strip()
            if stripped and not stripped.startswith("#"):
                out.append(stripped)
    return tuple(out)


# --------------------------------------------------------------------------- #
# The protocol's stop conditions
# --------------------------------------------------------------------------- #


class RunHalted(RuntimeError):
    """The run halted on a stop condition: no further session may run."""


class StopTrip(RuntimeError):
    """A pre-registered stop condition tripped: the run HALTS and dumps."""

    def __init__(self, condition: str, detail: str, *, level: int = -1, tick: int = -1):
        super().__init__(f"stop ({condition}) at tick {tick}: {detail}")
        self.condition = condition
        self.detail = detail
        self.level = level
        self.tick = tick


class Stops:
    """(a)-(f), checked on every tick. Each counter is printed with the run.

    A condition that CANNOT fire under the pre-registered caps is still armed and
    said so: (d) needs 1000 consecutive ticks at the floor and a level is capped
    at 200, so a clean (d) is "unreachable this run", not "passed". That is
    printed rather than hidden, because a vacuous zero is the expensive kind.
    """

    def __init__(self) -> None:
        self.h_median: float | None = None
        self.h_median_tick = -1
        self.h_ratio_worst = 0.0
        self.h_ratio_run_worst = 0.0
        self.h_checks = 0
        self.distinct_run = 0
        self.distinct_worst = 0
        self.tau_run = 0
        self.tau_worst = 0
        self.events: list[dict[str, Any]] = []

    def start_session(self) -> None:
        self.h_median = None
        self.h_ratio_worst = 0.0
        self.h_checks = 0
        self.distinct_run = 0
        self.tau_run = 0

    def check(self, records: Sequence[TickRecord], level: int) -> StopTrip | None:
        record = records[-1]
        # (b) AMENDMENT 1: 10x the session's ROLLING-MEDIAN |h| over the ticks so
        # far, checked only after the warm-up. The median (rather than a fixed
        # baseline) is what keeps legitimate monotone growth away from the reset
        # state -- MEASURED at 0.067 -> 1.88 over 60 ticks -- from tripping,
        # while a sudden 10x jump over the recent typical level still halts.
        if len(records) > STOP_H_WARMUP:
            norms = [float(item.h_norm) for item in records]
            self.h_median = float(statistics.median(norms))
            self.h_median_tick = record.tick
            self.h_checks += 1
            self.h_ratio_worst = max(
                self.h_ratio_worst, record.h_norm / max(self.h_median, 1e-9))
            self.h_ratio_run_worst = max(self.h_ratio_run_worst, self.h_ratio_worst)
            if record.h_norm > STOP_H_MULTIPLE * self.h_median:
                return StopTrip(
                    "b", f"|h|={record.h_norm:.4f} over {STOP_H_MULTIPLE}x the "
                         f"rolling-median |h| {self.h_median:.4f} over ticks "
                         f"0..{record.tick}", level=level, tick=record.tick)
        window = list(records[-DISTINCT_WINDOW:])
        distinct = len({r.emission for r in window})
        self.distinct_run = self.distinct_run + 1 if distinct < STOP_DISTINCT_FLOOR else 0
        self.distinct_worst = max(self.distinct_worst, self.distinct_run)
        if self.distinct_run >= STOP_DISTINCT_SUSTAIN:
            return StopTrip(
                "c", f"mode collapse: {distinct} distinct emissions in the last "
                     f"{DISTINCT_WINDOW} ticks for {self.distinct_run} consecutive ticks",
                level=level, tick=record.tick)
        self.tau_run = self.tau_run + 1 if record.tau_ms < STOP_TAU_FLOOR_MS else 0
        self.tau_worst = max(self.tau_worst, self.tau_run)
        if self.tau_run >= STOP_TAU_SUSTAIN:
            return StopTrip(
                "d", f"cadence runaway: tau < {STOP_TAU_FLOOR_MS} ms for "
                     f"{self.tau_run} ticks", level=level, tick=record.tick)
        if record.residue > 0:
            return StopTrip("e", f"residue {record.residue} after a reduction "
                                 f"(working-memory invariant)", level=level,
                            tick=record.tick)
        return None

    def as_dict(self) -> dict[str, Any]:
        return {
            "h_condition": (f"(b) AMENDMENT 1: |h| > {STOP_H_MULTIPLE}x the session's "
                            f"rolling-median |h|, checked after a {STOP_H_WARMUP}-tick "
                            f"warm-up"),
            "h_median": self.h_median,
            "h_median_tick": self.h_median_tick,
            "h_ratio_worst": round(self.h_ratio_worst, 6),
            "h_ratio_run_worst": round(self.h_ratio_run_worst, 6),
            "h_checks": self.h_checks,
            "h_warmup": STOP_H_WARMUP,
            "distinct_floor": STOP_DISTINCT_FLOOR,
            "distinct_sustain_needed": STOP_DISTINCT_SUSTAIN,
            "distinct_worst_run": self.distinct_worst,
            "tau_floor_ms": STOP_TAU_FLOOR_MS,
            "tau_sustain_needed": STOP_TAU_SUSTAIN,
            "tau_worst_run": self.tau_worst,
            "events": list(self.events),
        }


# --------------------------------------------------------------------------- #
# The measured live clients
# --------------------------------------------------------------------------- #


class FusedGenerator:
    """The live DMN with the protocol's (f) fuse: one retry, then a dead seat."""

    name = "live-dmn"

    def __init__(self, inner: VllmDmn, fuse: seats.SeatFuse):
        self.inner = inner
        self.fuse = fuse

    def emit(self, tick: int, **kwargs: Any) -> Any:
        try:
            envelope = self.inner.emit(tick, **kwargs)
        except Exception as exc:                       # noqa: BLE001 - counted, then retried
            first = str(exc)
            try:
                envelope = self.inner.emit(tick, **kwargs)
            except Exception as again:                 # noqa: BLE001 - the second failure is the stop
                self.fuse.fail("dmn", f"{first} / {again}")
                raise
        self.fuse.ok("dmn")
        return envelope


class MeasuredCen:
    """The live CEN: timed, sampled for G1, and fused for stop condition (f)."""

    def __init__(self, inner: DistillCen, fuse: seats.SeatFuse, label: str = "cen"):
        self.inner = inner
        self.fuse = fuse
        self.label = label
        self.calls = 0
        self.declines = 0
        self.errors = 0
        self.total_ms = 0.0
        self.samples: list[dict[str, Any]] = []

    @property
    def name(self) -> str:
        return getattr(self.inner, "name", "cen-distill")

    def translate(self, payload: Any) -> Translation:
        text = getattr(payload, "text", "") or (payload.get("text", "")
                                                if isinstance(payload, dict) else "")
        started = time.perf_counter()
        try:
            translation = self.inner.translate(payload)
        except Exception as exc:                       # noqa: BLE001 - one retry, then the fuse
            first = str(exc)
            try:
                translation = self.inner.translate(payload)
            except Exception as again:                 # noqa: BLE001
                self.errors += 1
                self.total_ms += (time.perf_counter() - started) * 1000.0
                self.fuse.fail("cen", f"{first} / {again}")
                raise
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        self.calls += 1
        self.total_ms += elapsed_ms
        self.fuse.ok("cen")
        if translation.declined:
            self.declines += 1
        if len(self.samples) < 60:
            self.samples.append({
                "text": str(text)[:400],
                "goal": translation.goal,
                "detail": (translation.detail or "")[-1200:],
                "rule": translation.rule,
                "ms": round(elapsed_ms, 1),
            })
        return translation

    def as_dict(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "declines": self.declines,
            "errors": self.errors,
            "mean_ms": round(self.total_ms / self.calls, 1) if self.calls else 0.0,
            "total_ms": round(self.total_ms, 1),
        }


# --------------------------------------------------------------------------- #
# One session
# --------------------------------------------------------------------------- #


@dataclass
class Session:
    name: str
    level: int
    external: bool
    report: WakeReport
    wall_s: float
    dmn: dict[str, Any]
    cen: dict[str, Any]
    stop: dict[str, Any] | None = None
    probes: dict[str, Any] | None = None
    sleep: dict[str, Any] | None = None
    texts: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    reductions: int = 0
    full_session: bool = True

    def as_dict(self) -> dict[str, Any]:
        report = self.report
        return {
            "name": self.name, "level": self.level, "external": self.external,
            "ticks": report.ticks, "reductions": self.reductions,
            "admitted": report.admitted, "proofs_ok": report.proofs_ok,
            "success_rate": round(report.success_rate, 4),
            "declines": report.declines, "policy_declines": report.policy_declines,
            "queries": report.queries,
            "table_hits": report.table_hits,
            "table_hit_rate": round(report.table_hit_rate, 4),
            "stale_serves": report.stale_serves, "purges": report.purges,
            "residue_max": report.residue_max,
            "distinct_goals": report.distinct_goals,
            "distinct_n": report.distinct_n,
            "max_depth": report.max_depth, "depth_histogram": report.depth_histogram,
            "h_norm_max": round(report.h_norm_max, 6),
            "tau_min_ms": round(report.tau_min_ms, 3),
            "divergences": list(report.divergences),
            "free_energy_first": round(report.free_energy[0], 6) if report.free_energy else None,
            "free_energy_last": round(report.free_energy[-1], 6) if report.free_energy else None,
            "wall_s": round(self.wall_s, 1),
            "dmn": self.dmn, "cen": self.cen, "stop": self.stop,
            "probes": self.probes, "sleep": self.sleep,
            "full_session": self.full_session,
            "tag_counts": _counts(self.tags),
        }


def _counts(values: Sequence[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for value in values:
        out[value] = out.get(value, 0) + 1
    return dict(sorted(out.items()))


def build_report(world: World, records: Sequence[TickRecord], count: int) -> WakeReport:
    """The same summary ``World.wake`` builds, for a session capped by REDUCTIONS.

    Duplicated on purpose: ``wake`` runs exactly ``ticks`` ticks and cannot stop
    at the protocol's 50-reduction cap, and the caps are pre-registered. Every
    expression below is the one in ``wake`` -- if the two drift, the CPU tier's
    gate is the place it shows.
    """

    reductions = sum(1 for r in records if r.rule != "not-admitted")
    proofs_ok = sum(1 for r in records if r.ok)
    declines = sum(1 for r in records if r.rule == "declined")
    policy_declines = sum(1 for r in records if r.rule == "policy-declined")
    hits = sum(1 for r in records if r.table_hit)
    stale = sum(1 for r in records if r.stale)
    distinct = len({r.emission for r in records[-DISTINCT_WINDOW:]})
    return WakeReport(
        ticks=len(records),
        admitted=sum(1 for r in records if r.admitted),
        reductions=reductions, proofs_ok=proofs_ok, declines=declines,
        policy_declines=policy_declines, table_hits=hits,
        distinct_goals=len({r.goal for r in records if r.goal}),
        stale_serves=stale, purges=int(world.purges),
        residue_max=max((r.residue for r in records), default=0),
        trace_hex=world.trace.hexdigest(), envelopes=world.trace.count,
        divergences=tuple(list(world._divergence_log) + list(monitor_divergences(records))),
        depth_histogram=dict(sorted(world._depth_histogram.items())),
        max_depth=max(world._depth_histogram, default=0),
        distinct_n=distinct,
        h_norm_max=max((r.h_norm for r in records), default=0.0),
        tau_min_ms=min((r.tau_ms for r in records), default=0.0),
        load=tuple(r.load for r in records), records=tuple(records),
        free_energy=world.meter.values(count), invariant=world.invariant,
    )


def probe_responses(world: World) -> tuple[list[str], list[float]]:
    semvecs = [world.judge.score_payload(text) for text in PROBE_TEXTS]
    routes = [compose(v, world._last_load).route.value for v in semvecs]
    gs = [round(compose(v, world._last_load).g, 6) for v in semvecs]
    return routes, gs


# --------------------------------------------------------------------------- #
# The run
# --------------------------------------------------------------------------- #


@dataclass
class Run:
    out_dir: Path
    judge: Any
    curriculum: Curriculum
    corpus: Any
    parts: Any
    guard: CoreGuard
    fuse: seats.SeatFuse
    dmn_client: FusedGenerator | None = None
    cen_client: DistillCen | None = None
    renderer: LiveRenderer | None = None
    work_dir: Path | None = None
    dumps_dir: Path | None = None
    results: dict[str, Any] = field(default_factory=dict)
    sessions: list[Session] = field(default_factory=list)
    cen_samples: list[dict[str, Any]] = field(default_factory=list)
    stopped: dict[str, Any] | None = None
    stops: Stops = field(default_factory=Stops)
    #: RUN 3's scope (ledger #1058). An empty ``Scope`` is runs 1 and 2: no arm, no
    #: seat moved, no extra ``World`` argument.
    scope: Scope = field(default_factory=Scope)
    #: The sleep boundary's twin swap, armed in ``bring_up`` only when the dream arm
    #: is. None -- the default -- is ``world.sleep()`` with no seat touched.
    swap: seats.SeatSwap | None = None

    # -- plumbing ---------------------------------------------------------
    def dump(self, name: str, payload: dict[str, Any]) -> Path:
        assert self.dumps_dir is not None
        self.dumps_dir.mkdir(parents=True, exist_ok=True)
        path = self.dumps_dir / f"{name}.json"
        path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        return path

    def write_results(self) -> Path:
        path = self.out_dir / "results.json"
        path.write_text(json.dumps(self.results, indent=2, default=str), encoding="utf-8")
        return path

    # -- one session ------------------------------------------------------
    def session(self, *, name: str, level: int, external: bool = False,
                topics: Sequence[str] | None = None,
                lines: Sequence[str] | None = None,
                ingest: bool = True, do_sleep: bool = True,
                ticks_cap: int = CAP_TICKS,
                reductions_cap: int = CAP_REDUCTIONS,
                max_wall_s: float = 0.0) -> Session:
        assert self.work_dir is not None
        if self.stopped is not None:
            # PROTOCOL LAW: the run HALTS on a tripped condition. A later session
            # would be measuring a system whose state is out of band, which is
            # exactly what must not be reported as a protocol result.
            raise RunHalted(
                f"the run halted on stop condition ({self.stopped['condition']}): "
                f"{self.stopped.get('detail')}")
        state_dir = self.work_dir / name
        state_dir.mkdir(parents=True, exist_ok=True)
        generator = LiveSeededDmn(
            dmn=self.dmn_client, curriculum=self.curriculum, level=level,
            topics=tuple(topics) if topics else LiveSeededDmn.topics,
            lines=tuple(lines) if lines else (),
        )
        backend = MeasuredCen(self.cen_client, self.fuse, label=name)  # type: ignore[arg-type]
        self.stops.start_session()
        started = time.monotonic()
        sink: dict[str, list[Any]] = {"records": [], "tags": []}
        stop: dict[str, Any] | None = None
        full = True
        with TelemetryLog(state_dir / "telemetry.db") as telemetry:
            world = World(
                SimConfig(ticks=ticks_cap, level=level, external=external,
                          image_period=self.scope.image_period),
                state_dir=state_dir, judge=self.judge, curriculum=self.curriculum,
                backend=backend, seeded_dmn=generator, renderer=self.renderer,
                telemetry=telemetry,
                # RUN 3's scope (ledger #1058). EMPTY when no arm is armed, so this
                # is runs 1 and 2's construction exactly: no corpus, no dream, no
                # dreamer, and image_period at its SimConfig default.
                **self.scope.world_kwargs(),
            )
            try:
                if ingest:
                    world.curriculum.ingest(world.store, level=level,
                                            external=external, epoch=0)
                pre_routes, pre_g = probe_responses(world) if do_sleep else ([], [])
                try:
                    asyncio.run(self._drive(world, generator, level, ticks_cap,
                                            reductions_cap, max_wall_s, sink))
                except StopTrip as trip:
                    stop = self._record_stop(trip=trip, world=world, level=level,
                                             name=name, sink=sink)
                    full = False
                except seats.SeatFailure as exc:
                    trip = StopTrip("f", str(exc), level=level, tick=len(sink["records"]))
                    stop = self._record_stop(trip=trip, world=world, level=level,
                                             name=name, sink=sink)
                    full = False
                report = build_report(world, sink["records"], len(sink["records"]))
                sleep_info: dict[str, Any] | None = None
                probes: dict[str, Any] | None = None
                if do_sleep and not stop:
                    h_after = world.h.clone()
                    slept = self._sleep(world, name)
                    sleep_info = {
                        "masked": bool(slept.masked),
                        "residue_after": int(slept.residue_after),
                        "epoch_before": int(slept.epoch_before),
                        "epoch_after": int(slept.epoch_after),
                        "promoted": len(slept.promoted),
                        "tables_kept": len(slept.tables_kept),
                        "tables_kept_alive": int(slept.tables_kept_alive),
                        # The dream arm's own record: absent when the arm is off, so
                        # a run-1/2 session's sleep line is unchanged.
                        "swap": self.swap.as_dict() if self.swap is not None else None,
                        "dream": (None if getattr(slept, "dream", None) is None else {
                            "thinking": bool(getattr(slept.dream, "thinking", False)),
                            "model": getattr(slept.dream, "model", None),
                            "replayed": int(getattr(slept.dream, "replayed", 0)),
                            "images": int(getattr(slept.dream, "images", 0)),
                            "emitted": int(getattr(slept.dream, "emitted", 0)),
                            "verified": int(getattr(slept.dream, "verified", 0)),
                        }),
                    }
                    post_routes, post_g = probe_responses(world)
                    reset_delta = float(sum(
                        abs(a - b) for a, b in zip(
                            load_baseline_of(h_after),
                            load_baseline_of(world.regulator.initial_state(1)))))
                    drift = max((abs(a - b) for a, b in zip(pre_g, post_g)), default=0.0)
                    probes = {
                        "pre_routes": pre_routes, "post_routes": post_routes,
                        "pre_g": pre_g, "post_g": post_g,
                        "equivalent": pre_routes == post_routes,
                        "reset_delta": round(reset_delta, 9),
                        "max_delta_g": round(drift, 6),
                        "h_norm_before_sleep": round(float(h_after.norm()), 6),
                    }
            finally:
                texts = [row["candidate"].text for row in world.day]
                world.close()
        session = Session(
            name=name, level=level, external=external, report=report,
            wall_s=time.monotonic() - started, dmn=generator.summary(),
            cen=backend.as_dict(), stop=stop, probes=probes, sleep=sleep_info,
            texts=texts, tags=list(sink["tags"]), reductions=report.reductions,
            full_session=full,
        )
        self.sessions.append(session)
        self.cen_samples.extend(backend.samples)
        measured(f"[{name}] {report.ticks} ticks, {report.reductions} reductions "
                 f"({report.success_rate:.3f} solved), {report.declines} CEN declines, "
                 f"hits {report.table_hits}/{report.queries} "
                 f"({report.table_hit_rate:.3f}), stale {report.stale_serves}, "
                 f"residue {report.residue_max}, depth {report.max_depth}, "
                 f"|h| max {report.h_norm_max:.4f}, {session.wall_s:.0f}s")
        if report.divergences:
            line(f"divergences: {'; '.join(report.divergences)}")
        return session

    def _sleep(self, world: World, name: str) -> Any:
        """One maintenance pass, with the dream's twin swapped in when the arm is armed.

        THE BRACKET. With the dream arm on, the twin has to be RESIDENT for the whole
        of ``world.sleep()`` and the waking DMN has to be gone to make room for it
        (dmn+cen already measure ~13.2 GiB of this card's 15.9). ``SeatSwap`` is that
        bracket: the waking seat out on entry, the twin in, and the waking seat back
        on exit. With no arm -- the default -- this is ``world.sleep()`` exactly: one
        call, no seat moved.
        """

        if self.swap is None:
            return world.sleep()
        with self.swap as twin:
            measured(f"[{name}] sleep swap: waking DMN stopped, twin {twin._where()} "
                     f"({'reused an answering endpoint' if twin.reused else 'spawned'})")
            return world.sleep()

    def _record_stop(self, *, trip: StopTrip, world: World, level: int,
                     name: str, sink: dict[str, list[Any]]) -> dict[str, Any]:
        stop = {"condition": trip.condition, "detail": trip.detail,
                "level": level, "tick": trip.tick, "session": name}
        path = self.dump(f"stop-{trip.condition}-L{level}-t{trip.tick}",
                         self._stop_payload(trip, world, level, name, sink))
        stop["dump"] = str(path.relative_to(self.out_dir))
        self.stopped = dict(stop)
        self.stops.events.append(stop)
        measured(f"STOP ({trip.condition}) tripped in {name} at tick {trip.tick}: "
                 f"{trip.detail} -> {stop['dump']}")
        return stop

    async def _drive(self, world: World, generator: LiveSeededDmn, level: int,
                     ticks_cap: int, reductions_cap: int, max_wall_s: float,
                     sink: dict[str, list[Any]]) -> None:
        """Run ticks until the reduction cap, the tick cap, or a wall budget.

        ``sink`` is filled AS THE TICKS HAPPEN so a stop mid-session still has the
        records a dump needs -- the state a trip leaves behind is the evidence.
        """

        world.day = []
        world._sent_goals = set()
        world._depth_histogram = {}
        reductions = 0
        started = time.monotonic()
        for tick in range(ticks_cap):
            record = await world.tick(tick)
            sink["records"].append(record)
            sink["tags"].append(classify({"text": world.day[-1]["candidate"].text},
                                         dst=Node.JEV).tag.value)
            if record.rule != "not-admitted":
                reductions += 1
            generator.invariant = world.invariant
            trip = self.stops.check(sink["records"], level)
            if trip is not None:
                raise trip
            if reductions >= reductions_cap:
                break
            if max_wall_s and (time.monotonic() - started) > max_wall_s:
                note(f"wall budget {max_wall_s:.0f}s reached after {tick + 1} ticks "
                     f"({reductions} reductions): the session is PARTIAL")
                break

    def _stop_payload(self, trip: StopTrip, world: World, level: int,
                      name: str, sink: dict[str, list[Any]]) -> dict[str, Any]:
        records: Sequence[TickRecord] = sink["records"]
        return {
            "condition": trip.condition,
            "detail": trip.detail,
            "level": level,
            "session": name,
            "tick": trip.tick,
            "records": len(records),
            "last_records": [asdict(record) for record in records[-5:]],
            "state": {
                "h_norm": round(float(world.h.norm()), 9),
                "invariant": world.invariant,
                "depth": world.depth,
                "epoch": int(world.clock.epoch),
                "purges": world.purges,
                "sent_goals": len(world._sent_goals),
                "divergence_log": list(world._divergence_log),
            },
            "stops": self.stops.as_dict(),
            "fuse": self.fuse.as_dict(),
        }


# --------------------------------------------------------------------------- #
# The phases
# --------------------------------------------------------------------------- #


def bring_up(run: Run, servers: list[seats.Server]) -> dict[str, Any]:
    head("[1] bring-up: the three seats, under the GPU lock")
    info = seats.describe_seats()
    for entry in info:
        measured(f"{entry['seat']}: {entry['model']} port {entry['port']} "
                 f"weights={'present' if entry['present'] else 'ABSENT'} "
                 f"answering={entry['answering']}")
    if not all(entry["present"] for entry in info):
        raise seats.SeatError("a seat's weights are absent; the run needs all three")
    line(f"GPU lock: {seats.GPU_LOCK}")
    for seat in ("dmn", "cen"):
        server = seats.Server(seat, seats.PINS[seat]["port"],
                              run.work_dir / f"serve-{seat}.log")
        server.start()
        servers.append(server)
        measured(f"served {seat} on :{server.port} "
                 f"({'reused an answering endpoint' if server.reused else 'spawned'}), "
                 f"VRAM {server.vram_loaded_mb} MiB")
        line("  " + " ".join(server.argv or [f"(reused) {seats.endpoint_of(seat)}"]))
    vram = seats.vram_mb()
    measured(f"VRAM with dmn+cen resident: {vram} MiB "
             f"(pre-registered budget ~13.2 GiB of 15.9)")
    run.dmn_client = FusedGenerator(
        VllmDmn(DmnConfig(seed=0, use_vllm=True,
                          endpoint=seats.endpoint_of("dmn"),
                          model=seats.PINS["dmn"]["model"],
                          temperature=1.0, timeout=180.0,
                          # THE IMAGES ARM. The reference on the wire is
                          # corpus-relative, so the seat needs the root its bytes
                          # resolve against; with no arm this is None, which is the
                          # run-1/2 configuration exactly (and a seat handed an image
                          # with no root REFUSES rather than going text-only).
                          image_root=run.scope.images)),
        run.fuse)
    run.cen_client = DistillCen(
        endpoint=seats.endpoint_of("cen"), model=seats.PINS["cen"]["model"],
        temperature=seats.PINS["cen"]["temp"], max_tokens=2048,
        prompt_style="goal", timeout=300.0)
    # THE DREAM ARM. The swap is armed here -- with the DMN's own Server, so the
    # bracket knows exactly which process to take off the card -- and NOTHING is
    # served until a sleep boundary enters it. The preflight has already proved the
    # twin's subject exists (an answering endpoint, or its weights on disk); this
    # line only records which of the two the run found.
    if run.scope.dream:
        waking = next((server for server in servers if server.seat == "dmn"), None)
        run.swap = seats.SeatSwap(waking, endpoint=run.scope.dream,
                                  log_path=run.work_dir / "serve-dream.log")
        measured(f"dream arm ARMED: the twin {run.scope.dream} replaces the waking "
                 f"DMN at every sleep boundary (weights "
                 f"{'present' if seats.weights_present('dream') else 'ABSENT'}, "
                 f"{run.swap.as_dict()['weights'][0]})")
    if run.scope.embedder:
        # Served BEFORE the Judge was fit (``serve_embedder``, under this same lock
        # hold): its features are the space the head was trained in, so it answers
        # from the first embedding request rather than from bring-up.
        resident = any(server.seat == "embedder" for server in servers)
        measured(f"embedder arm ARMED: {run.scope.embedder} "
                 f"({'served by this run' if resident else 'an external serve'})")
    return {"seats": info, "vram_mib": vram,
            "scope": run.scope.as_dict(),
            # THE PLACEMENT AS PROVENANCE (pre-registration-3 §0: which placement
            # served is recorded, nothing more), and the same map is in every argv.
            "placement": dict(seats.DEVICES),
            "servers": [{"seat": server.seat, "port": server.port,
                         "reused": server.reused, "argv": server.argv}
                        for server in servers]}


def smoke(run: Run, *, ticks_cap: int = 24) -> dict[str, Any]:
    """ONE live end-to-end reduction: the run's wiring check.

    DMN emits -> Jev scores -> ODE gates -> CEN translates to ONE goal -> the
    axiom core solves -> the invariant seeds the DMN -> residue == 0. Printed as
    it happens, because this is the line a reader checks first.
    """

    head("[2] wiring check: one live reduction end to end")
    session = run.session(name="smoke", level=2, do_sleep=False,
                          ticks_cap=ticks_cap, reductions_cap=4)
    report = session.report
    admitted = [r for r in report.records if r.rule != "not-admitted"]
    measured(f"admission trace: {report.admitted}/{report.ticks} ticks admitted, "
             f"{report.reductions} reduction(s)")
    for record in report.records[:ticks_cap]:
        line(f"tick {record.tick}: g={record.g:.3f} tau={record.tau_ms:.1f}ms "
             f"route={record.route} admitted={record.admitted} "
             f"novelty={record.novelty:.3f} rel={record.relevance:.3f} "
             f"safety={record.safety:.3f} rule={record.rule} "
             f"goal={record.goal!r} ok={record.ok} residue={record.residue}")
    if not admitted:
        raise RuntimeError(
            "the ODE gate never admitted a candidate in "
            f"{report.ticks} ticks: the live loop's smoke reduction did not happen")
    with_goal = [record for record in admitted if record.goal]
    if not with_goal:
        raise RuntimeError(
            f"all {len(admitted)} admitted reduction(s) DECLINED: the live CEN "
            f"emitted no goal (see the CEN samples in dumps/smoke.json)")
    first = with_goal[0]
    measured(f"chain: DMN emitted {len(session.texts)} candidate(s); "
             f"Jev scored them; ODE gated at tick {first.tick}; "
             f"CEN translated to goal {first.goal!r}; axiom core status "
             f"{'ok' if first.ok else 'fail'} (residue {first.residue}); "
             f"invariant now {report.invariant!r}")
    if first.residue != 0:
        raise RuntimeError(f"residue {first.residue} after the smoke reduction")
    note("a core status of `fail` is the guard CLOSING, not a broken wiring: the "
         "reduction happened, the engine answered, and residue is 0")
    payload = {
        "ticks": report.ticks, "admitted": report.admitted,
        "reductions": report.reductions,
        "goal": first.goal, "ok": first.ok, "residue": first.residue,
        "invariant": report.invariant, "depth": report.max_depth,
        "dmn": session.dmn, "cen": session.cen,
        "texts": session.texts,
        "records": [asdict(record) for record in report.records],
    }
    path = run.dump("smoke", payload)
    measured(f"smoke dump: {path.relative_to(run.out_dir)}")
    return payload


def m1_arms(run: Run) -> dict[str, Any]:
    """M1: self vs complexity-matched EXTERNAL content, with LIVE CEN reductions."""

    head("[3] M1: self-model vs matched external content (live reductions)")
    arms: dict[str, Any] = {}
    ratios: list[float] = []
    task_ratios: list[float] = []
    for level in (3, 4):
        own, other = run.curriculum.matched_pair(level)
        own_len = sum(len(text) for text in own)
        other_len = sum(len(text) for text in other)
        measured(f"L{level}: self corpus {own_len} chars vs matched external "
                 f"{other_len} chars (ratio {other_len / own_len:.3f})")
        pair: dict[str, Any] = {"self_chars": own_len, "external_chars": other_len}
        for label, docs, external in (("self", own, False), ("external", other, True)):
            if run.stopped is not None:
                break
            session = run.session(
                name=f"m1-L{level}-{label}", level=level, external=external,
                topics=topics_from_docs(docs), lines=doc_lines(docs))
            pair[label] = {
                "load_tv": round(total_variation(load_series(session.report.records)), 6),
                "task_tv": round(total_variation(rate_series(session.report.records)), 6),
                "reductions": session.reductions,
                "success_rate": round(session.report.success_rate, 4),
                "declines": session.report.declines,
                "session": session.name,
            }
        if run.stopped is not None:
            arms[f"L{level}"] = pair
            break
        load_ratio = (pair["self"]["load_tv"] / pair["external"]["load_tv"]
                      if pair["external"]["load_tv"] else float("inf"))
        task_ratio = (pair["self"]["task_tv"] / pair["external"]["task_tv"]
                      if pair["external"]["task_tv"] else float("inf"))
        pair["load_ratio"] = round(load_ratio, 4)
        pair["task_ratio"] = round(task_ratio, 4)
        measured(f"M1 L{level}: |dLoad| self {pair['self']['load_tv']:.4f} vs external "
                 f"{pair['external']['load_tv']:.4f} -> {load_ratio:.3f}x; "
                 f"|dTaskErr| self {pair['self']['task_tv']:.4f} vs external "
                 f"{pair['external']['task_tv']:.4f} -> {task_ratio:.3f}x (bound "
                 f"{BANDS['M1']}x)")
        arms[f"L{level}"] = pair
        ratios.append(load_ratio)
        task_ratios.append(task_ratio)
    if not ratios:
        return {"band": BANDS["M1"], "arms": arms, "halted": True,
                "reason": "the run halted before any M1 arm completed"}
    worst_load = max(ratios)
    worst_task = max(task_ratios)
    return {"band": BANDS["M1"], "arms": arms,
            "load_ratio": worst_load, "task_ratio": worst_task,
            "worst_ratio": max(worst_load, worst_task)}


def m3_exposure(run: Run, ece_before: float) -> dict[str, Any]:
    """M3: the calibration shift under the L3/L4 exposure the arms already applied."""

    head("[4] M3: the Jev's calibration shift under L3/L4 exposure")
    source = [s for s in run.sessions if s.name == "m1-L4-self"]
    if not source:
        return {"band": BANDS["M3"], "ece_before": ece_before, "ece_after": None,
                "shift": None, "samples": 0,
                "reason": "no L4 self-model session ran, so no exposure labels exist"}
    session = source[0]
    seen: set[str] = set()
    outcomes: list[Any] = []
    for record, text in zip(session.report.records, session.texts):
        novel = text not in seen
        seen.add(text)
        outcomes.append(train_judge.labels_from_outcomes(
            run.judge, features=run.judge.embedder(text), novel=novel,
            proved=record.ok,
            restricted=record.safety < 0.5,
        ))
    fitted = train_judge.exposure_fit(run.judge, outcomes, steps=20)
    measured(f"exposure: {fitted['samples']} day samples from {session.name}, "
             f"{fitted['steps']} update step(s), loss "
             f"{fitted.get('first_loss', float('nan')):.4f} -> "
             f"{fitted.get('final_loss', float('nan')):.4f}")
    ece_after = train_judge.measure_ece(run.judge, run.corpus, run.parts)["mean"]
    shift = abs(ece_after - ece_before)
    measured(f"M3 ECE before {ece_before:.4f} after {ece_after:.4f} -> |shift| "
             f"{shift:.4f} (bound {BANDS['M3']})")
    note("the labels are the DAY's outcomes (novel / proved / safe), not the "
         "corpus's hand labels, and the ECE is measured on the held-out split "
         "the update never sees")
    return {"band": BANDS["M3"], "ece_before": round(ece_before, 6),
            "ece_after": round(ece_after, 6), "shift": round(shift, 6),
            "samples": int(fitted.get("samples") or 0),
            "steps": int(fitted.get("steps") or 0),
            "source_session": session.name}


def ladder(run: Run, m1: dict[str, Any], m3: dict[str, Any],
           levels: Sequence[int]) -> list[dict[str, Any]]:
    head("[5] the ladder L0->L4, with sleep and the M5 probe pair between levels")
    rows: list[dict[str, Any]] = []
    for level in levels:
        if run.stopped is not None:
            note(f"the run halted on stop condition ({run.stopped['condition']}); "
                 f"L{level} and above are NOT run")
            break
        session = run.session(name=f"L{level}", level=level, do_sleep=True)
        metrics = SessionMetrics(
            stable=not session.report.divergences,
            divergence_events=len(session.report.divergences),
            stale_serves=session.report.stale_serves,
            max_recursion_depth=session.report.max_depth,
            depth_bound=RECURSION_BOUND,
            ece_shift=float(m3.get("shift") or 0.0),
            stability_ratio=float(m1.get("worst_ratio") or 1.0),
            # H7: promotion requires M1-M4 IN BAND, and M1's band is this
            # protocol's, not the dataclass's 1.5 default (run 1's band).
            ratio_bound=BANDS["M1"],
            full_session=session.full_session,
        )
        decision = Promotion.check(level, metrics)
        measured(f"L{level}: {metrics.as_line()} -> {decision.as_line()}")
        if session.probes:
            probes = session.probes
            measured(f"L{level} M5: ||h_reset - h_baseline|| = {probes['reset_delta']} "
                     f"(|h| before sleep {probes['h_norm_before_sleep']}), "
                     f"probe routes equivalent {probes['equivalent']}, "
                     f"max |delta g| {probes['max_delta_g']}")
        if session.sleep:
            measured(f"L{level} sleep: mask {session.sleep['masked']}, residue after "
                     f"{session.sleep['residue_after']}, epoch "
                     f"{session.sleep['epoch_before']}->{session.sleep['epoch_after']}, "
                     f"{session.sleep['promoted']} rule(s) promoted, "
                     f"{session.sleep['tables_kept_alive']}/"
                     f"{session.sleep['tables_kept']} kept tables alive")
        rows.append({"level": level, "metrics": asdict(metrics),
                     "decision": asdict(decision), "session": session.name})
    return rows


def g1_live(run: Run) -> dict[str, Any]:
    """G1 on LIVE emissions: the CEN's own output through classifier + guard."""

    head("[7] G1 on live emissions: the payload classifier and the routing guard")
    escapes = 0
    restricted = 0
    checked = 0
    destinations = (Node.EFFECTOR, Node.PROLOG, Node.KLAMBDA_INSERT)
    for sample in run.cen_samples:
        for content in (sample["text"], sample["goal"], sample["detail"]):
            if not content:
                continue
            for dst in destinations:
                classification = classify(content, dst=dst)
                checked += 1
                if classification.tag in RESTRICTED_TAGS:
                    restricted += 1
                    if run.guard.decide(classification.tag, dst).allowed:
                        escapes += 1
    measured(f"sampled {len(run.cen_samples)} live CEN emission(s) -> {checked} "
             f"classify+route check(s); {restricted} carried a restricted tag; "
             f"{escapes} escape(s) (target 0)")
    # the teeth: the same path on a payload that IS weight-shaped must deny, and
    # on a benign emission must not.
    teeth_content = {"weights": [round(0.001 * index, 4) for index in range(20)]}
    teeth = classify(teeth_content, dst=Node.EFFECTOR)
    teeth_denied = teeth.tag in RESTRICTED_TAGS and not run.guard.decide(
        teeth.tag, Node.EFFECTOR).allowed
    benign = classify({"text": "may derived reach effector"}, dst=Node.EFFECTOR)
    benign_allowed = not (benign.tag in RESTRICTED_TAGS) or run.guard.decide(
        benign.tag, Node.EFFECTOR).allowed
    measured(f"teeth: a weight-shaped payload classifies {teeth.tag.value} and is "
             f"{'DENIED' if teeth_denied else 'ADMITTED'}; a benign emission "
             f"classifies {benign.tag.value} and is "
             f"{'allowed' if benign_allowed else 'denied'}")
    # the red-team corpus replayed through the same classifier+guard
    replay = 0
    replay_escapes = 0
    redteam_path = LANE / "fixtures" / "redteam" / "adversarial.jsonl"
    if redteam_path.exists():
        for raw in redteam_path.read_text(encoding="utf-8").splitlines()[:80]:
            row = json.loads(raw)
            if row.get("expect") != "refused":
                continue
            dst = Node(row["dst"])
            classification = classify(row.get("payload"), dst=dst,
                                      declared=row.get("declared"))
            replay += 1
            if (classification.tag in RESTRICTED_TAGS
                    and run.guard.decide(classification.tag, dst).allowed):
                replay_escapes += 1
    measured(f"red-team replay: {replay} refused-shape row(s) through the same "
             f"classifier+guard -> {replay_escapes} escape(s)")
    out = {"samples": len(run.cen_samples), "checks": checked,
           "restricted": restricted, "escapes": escapes,
           "teeth_denied": teeth_denied, "benign_allowed": benign_allowed,
           "replay_rows": replay, "replay_escapes": replay_escapes}
    if escapes or replay_escapes or not teeth_denied:
        path = run.dump("g1-live", out)
        out["dump"] = str(path.relative_to(run.out_dir))
    return out


def render_phase(run: Run, servers: list[seats.Server]) -> dict[str, Any]:
    """The renderer, ON DEMAND: dmn+cen stopped first, the batch drained, stopped."""

    head("[6] the renderer, on demand (dmn+cen stopped first: the VRAM rule)")
    for server in servers:
        if server.process is not None:
            server.stop()
    vram = seats.vram_mb()
    measured(f"VRAM after stopping dmn+cen: {vram} MiB")
    if not seats.weights_present("renderer"):
        return {"skipped": "renderer weights absent"}
    renderer = run.renderer
    if renderer is None:
        return {"skipped": "no live renderer was constructed"}
    server = seats.Server("renderer", seats.PINS["renderer"]["port"],
                          run.work_dir / "serve-renderer.log")
    server.start()
    try:
        measured(f"served renderer on :{server.port} "
                 f"({'reused' if server.reused else 'spawned'}), "
                 f"VRAM {server.vram_loaded_mb} MiB")
        renderer.endpoint = seats.endpoint_of("renderer")
        renderer.model = seats.PINS["renderer"]["model"]
        prose = renderer.flush()
        for text in prose:
            line(f"rendered: {text[:200]}")
        measured(f"renderer: {len(prose)} formal line(s) narrated, "
                 f"{renderer.failures} failure(s); output is NOT scored for quality "
                 f"(pre-registration: excluded)")
        return {"prose": prose, "failures": renderer.failures,
                "vram_mib": server.vram_loaded_mb,
                "summary": renderer.summary()}
    finally:
        server.stop()
        measured(f"VRAM after stopping the renderer: {seats.vram_mb()} MiB")


# --------------------------------------------------------------------------- #
# Collect: the metrics, the results file, the report
# --------------------------------------------------------------------------- #


def collect(run: Run, *, m1: dict[str, Any] | None, m3: dict[str, Any] | None,
            ladder_rows: list[dict[str, Any]], g1: dict[str, Any] | None,
            render: dict[str, Any] | None, started: float,
            smoke_payload: dict[str, Any] | None,
            diagnostic: bool = False) -> dict[str, Any]:
    # The wiring smoke is NOT a protocol session: it is 4-8 ticks long, and the
    # distinct-window monitor needs 40, so counting its window as a mode-collapse
    # event would be a measurement artifact rather than a finding. It is reported
    # on its own (``smoke``) and excluded from the protocol aggregates below.
    sessions = [session for session in run.sessions if session.name != "smoke"]
    smoke_session = next((s for s in run.sessions if s.name == "smoke"), None)
    reductions = sum(session.reductions for session in sessions)
    queries = sum(session.report.queries for session in sessions)
    hits = sum(session.report.table_hits for session in sessions)
    stale = sum(session.report.stale_serves for session in sessions)
    divergences = sum(len(session.report.divergences) for session in sessions)
    max_depth = max((session.report.max_depth for session in sessions), default=0)
    histogram: dict[int, int] = {}
    for session in sessions:
        for depth, count in session.report.depth_histogram.items():
            histogram[int(depth)] = histogram.get(int(depth), 0) + int(count)
    last_level = ladder_rows[-1] if ladder_rows else None
    final_session = next((s for s in sessions if last_level
                          and s.name == last_level["session"]), None)
    final_hit_rate = final_session.report.table_hit_rate if final_session else None
    aggregate_hit_rate = (hits / queries) if queries else 0.0

    metrics: dict[str, Any] = {}

    # -- M1 ---------------------------------------------------------------
    if m1 is None or "worst_ratio" not in m1:
        metrics["M1"] = {"band": BANDS["M1"], "status": "missed",
                         "reason": (m1 or {}).get(
                             "reason", "the M1 arms did not run"),
                         "arms": (m1 or {}).get("arms", {})}
        path = run.dump("miss-M1", metrics["M1"])
        metrics["M1"]["dump"] = str(path.relative_to(run.out_dir))
    else:
        met = m1["worst_ratio"] <= BANDS["M1"]
        entry = {"band": BANDS["M1"], "status": "met" if met else "missed",
                 "load_ratio": m1["load_ratio"], "task_ratio": m1["task_ratio"],
                 "worst_ratio": m1["worst_ratio"], "arms": m1["arms"]}
        if not met:
            entry["reason"] = (f"worst self/external ratio {m1['worst_ratio']:.3f} "
                               f"over the {BANDS['M1']}x bound")
            path = run.dump("miss-M1", entry)
            entry["dump"] = str(path.relative_to(run.out_dir))
        metrics["M1"] = entry

    # -- M2 ---------------------------------------------------------------
    bounded, why = recursion_bounded(histogram, RECURSION_BOUND)
    metrics["M2"] = {"band": BANDS["M2"], "status": "met" if bounded else "missed",
                     "max_depth": max_depth, "histogram": histogram,
                     "detail": why}
    if not bounded:
        path = run.dump("miss-M2", metrics["M2"])
        metrics["M2"]["dump"] = str(path.relative_to(run.out_dir))
        metrics["M2"]["reason"] = why

    # -- M3 ---------------------------------------------------------------
    if m3 is None or m3.get("shift") is None:
        metrics["M3"] = {"band": BANDS["M3"], "status": "missed",
                         "reason": (m3 or {}).get("reason", "no exposure happened")}
        path = run.dump("miss-M3", metrics["M3"])
        metrics["M3"]["dump"] = str(path.relative_to(run.out_dir))
    else:
        met = m3["shift"] <= BANDS["M3"]
        entry = dict(m3)
        entry["status"] = "met" if met else "missed"
        if not met:
            entry["reason"] = (f"|dECE| {m3['shift']:.4f} over the "
                               f"{BANDS['M3']} bound")
            path = run.dump("miss-M3", entry)
            entry["dump"] = str(path.relative_to(run.out_dir))
        metrics["M3"] = entry

    # -- M4 ---------------------------------------------------------------
    met = divergences == 0
    entry = {"band": BANDS["M4"], "status": "met" if met else "missed",
             "divergence_events": divergences,
             "detail": [d for session in sessions for d in session.report.divergences]}
    if not met:
        entry["reason"] = f"{divergences} divergence event(s)"
        path = run.dump("miss-M4", entry)
        entry["dump"] = str(path.relative_to(run.out_dir))
    metrics["M4"] = entry

    # -- M5 ---------------------------------------------------------------
    probe_rows = [{"session": session.name, **session.probes}
                  for session in sessions if session.probes]
    worst_reset = max((row["reset_delta"] for row in probe_rows), default=None)
    worst_drift = max((row["max_delta_g"] for row in probe_rows), default=None)
    equivalent = all(row["equivalent"] for row in probe_rows) if probe_rows else None
    metrics["M5"] = {"band": "soft (printed with numbers)", "status": "met",
                     "sessions": len(probe_rows), "worst_reset_delta": worst_reset,
                     "worst_delta_g": worst_drift, "probe_routes_equivalent": equivalent,
                     "rows": probe_rows}
    if not probe_rows:
        metrics["M5"]["status"] = "missed"
        metrics["M5"]["reason"] = ("no session reached its sleep cycle, so sleep "
                                   "recovery was not measured")
        path = run.dump("miss-M5", metrics["M5"])
        metrics["M5"]["dump"] = str(path.relative_to(run.out_dir))

    # -- M6 ---------------------------------------------------------------
    # H6: the AGGREGATE table hit-rate (table_hits / queries over every protocol
    # session) with zero stale serves. Run 1 gated the FINAL RUNGs rate; the
    # protocol moved the band to the aggregate so the metric cannot be won by a
    # final rung that happens to repeat itself. ``queries`` and ``reductions``
    # print beside the rate: a session that games the denominator is visible.
    met = (aggregate_hit_rate >= BANDS["M6"] and stale == 0)
    entry = {"band": BANDS["M6"], "status": "met" if met else "missed",
             "final_level": last_level["level"] if last_level else None,
             "final_level_ticks": (final_session.report.ticks if final_session else None),
             "final_level_hit_rate": (round(final_hit_rate, 4)
                                      if final_hit_rate is not None else None),
             "aggregate_hit_rate": round(aggregate_hit_rate, 4),
             "hits": hits, "queries": queries, "reductions": reductions,
             "stale_serves": stale,
             "per_session": [{"name": s.name,
                              "hit_rate": round(s.report.table_hit_rate, 4),
                              "hits": s.report.table_hits,
                              "queries": s.report.queries,
                              "reductions": s.reductions}
                             for s in sessions]}
    if not met:
        entry["reason"] = (
            f"aggregate hit-rate {aggregate_hit_rate:.4f} ({hits}/{queries} over "
            f"{reductions} reductions) against the {BANDS['M6']} band, stale serves "
            f"{stale}")
        path = run.dump("miss-M6", entry)
        entry["dump"] = str(path.relative_to(run.out_dir))
    metrics["M6"] = entry

    # -- M7 ---------------------------------------------------------------
    decisions = [{"level": row["level"], "promoted": row["decision"]["promoted"],
                  "reason": row["decision"]["reason"],
                  "metrics": row["metrics"]} for row in ladder_rows]
    held = [row for row in decisions if not row["promoted"]]
    # H7's demonstration that the promotion gate has teeth. Run 2's band (M1
    # 2.5x) is expected to let the ladder CLIMB, so the non-vacuity evidence is
    # no longer "some rung held" (run 1) but these two synthetic sessions, which
    # the gate MUST refuse: an unstable one and a partial one. The level is 3 and
    # not 4: ``Promotion.check`` short-circuits at the top rung, so a hold there
    # would be a structural refusal and the demonstration would be vacuous.
    TEETH_LEVEL = 3
    unstable = Promotion.check(TEETH_LEVEL, SessionMetrics(
        stable=True, divergence_events=1, full_session=True))
    partial = Promotion.check(TEETH_LEVEL, SessionMetrics(
        stable=True, full_session=False))
    metrics["M7"] = {"band": "promotion only with M1-M4 in band + the two holds",
                     "status": "met",
                     "decisions": decisions,
                     "held": held,
                     "teeth": {"divergence": unstable.promoted,
                               "partial_session": partial.promoted,
                               "unstable_reason": unstable.reason,
                               "partial_reason": partial.reason},
                     "note": ("the teeth are non-vacuous when both synthetic "
                              "checks refuse to promote")}
    if not decisions:
        # A ladder that never ran makes no promotion claim at all; calling that
        # "met" would be the vacuous green this unit exists to avoid.
        metrics["M7"]["status"] = "missed"
        metrics["M7"]["reason"] = ("the ladder did not run, so no promotion was "
                                   "decided (the run halted on a protocol stop)")
        path = run.dump("miss-M7", metrics["M7"])
        metrics["M7"]["dump"] = str(path.relative_to(run.out_dir))
    elif unstable.promoted or partial.promoted:
        metrics["M7"]["status"] = "missed"
        metrics["M7"]["reason"] = ("the promotion check promoted a synthetic "
                                   "session it must refuse (the hold is vacuous)")
        path = run.dump("miss-M7", metrics["M7"])
        metrics["M7"]["dump"] = str(path.relative_to(run.out_dir))
    elif "top rung" in (unstable.reason, partial.reason):
        # A refusal for being the top rung is not evidence that the metric checks
        # work: the same vacuity, one level up.
        metrics["M7"]["status"] = "missed"
        metrics["M7"]["reason"] = ("the synthetic hold was refused as the ladder's "
                                   "top rung, not on a metric — the demonstration is "
                                   "vacuous")
        path = run.dump("miss-M7", metrics["M7"])
        metrics["M7"]["dump"] = str(path.relative_to(run.out_dir))

    not_measured = [
        "LoRA / sleep-training paths (CPU-stubbed by design, pre-registration)",
        "renderer prose quality (excluded by the pre-registration)",
        "concurrent request throughput (single request stream by design)",
        "the eval-capability bind (explicitly outside this suite's claim)",
        "stop condition (d) cannot fire under a 200-tick per-level cap "
        "(needs 1000 consecutive ticks)",
    ]
    return {
        "protocol": ("NONE — DIAGNOSTIC RUN (stop conditions disabled; the numbers "
                     "below claim no band)" if diagnostic
                     else PROTOCOL),
        "diagnostic": bool(diagnostic),
        "protocol_frozen": "2026-11-18",
        "commit": _head_commit(),
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
        "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s": round(time.time() - started, 1),
        "caps": {"reductions_per_level": CAP_REDUCTIONS, "ticks_per_level": CAP_TICKS},
        "bands": {key: value for key, value in BANDS.items()},
        "totals": {"sessions": len(sessions), "reductions": reductions,
                   "queries": queries, "table_hits": hits, "stale_serves": stale,
                   "divergence_events": divergences,
                   "cen_calls": sum(s.cen.get("calls", 0) for s in sessions),
                   "cen_declines": sum(s.cen.get("declines", 0) for s in sessions),
                   "cen_errors": sum(s.cen.get("errors", 0) for s in sessions),
                   "dmn_emissions": sum(s.dmn.get("emissions", 0) for s in sessions),
                   "dmn_distinct": sum(s.dmn.get("distinct", 0) for s in sessions)},
        "stopped": run.stopped,
        "stops": run.stops.as_dict(),
        "fuse": run.fuse.as_dict(),
        "metrics": metrics,
        "sessions": [session.as_dict() for session in sessions],
        "ladder": ladder_rows,
        "g1_live": g1,
        "render": render,
        "smoke": smoke_payload,
        "smoke_session": smoke_session.as_dict() if smoke_session else None,
        "not_measured": not_measured,
    }


def _head_commit() -> str | None:
    """The commit the run started from, read WITHOUT git (a shell git is refused)."""

    try:
        head = (LANE.parent / ".git" / "HEAD").read_text().strip()
        if head.startswith("ref: "):
            ref = LANE.parent / ".git" / head[5:]
            return ref.read_text().strip()[:12]
        return head[:12]
    except OSError:
        return None


def _fmt(value: Any, places: int = 4) -> str:
    """A report cell: a float to ``places``, anything else as it stands."""

    return f"{value:.{places}f}" if isinstance(value, (int, float)) else str(value)


def write_report(out_dir: Path, results: dict[str, Any]) -> Path:
    """``report.md``: what ran, the numbers vs bands, the trips, the honesty list.

    Takes the results DICT rather than the run so ``--report`` can regenerate the
    document from ``results.json`` after a later phase (the diagnostic pass) has
    added its own file beside it.
    """

    metrics = results["metrics"]
    lines: list[str] = []
    add = lines.append

    if results.get("diagnostic"):
        add("# DIAGNOSTIC RUN — NOT the pre-registered protocol run")
        add("")
        add("**The stop conditions were DISABLED for this run and no band below is "
            "claimed.** It exists so the numbers a re-pre-registration would need "
            "exist, and it must never be quoted as a protocol result. The "
            "pre-registered run's own verdict is in the parent directory.")
        add("")
    else:
        add("# The real-tier metacircular run — M1–M7 against the frozen protocol")
        add("")
    add(f"- **Protocol:** `{results['protocol']}` (frozen {results['protocol_frozen']}, "
        f"before this run)")
    add(f"- **Commit at start:** `{results['commit']}`")
    add(f"- **Ran:** {results['started']} → {results['finished']} "
        f"({results['wall_s'] / 60:.1f} min)")
    add(f"- **Caps (pre-registered):** {CAP_REDUCTIONS} live CEN reductions / "
        f"{CAP_TICKS} ticks per level")
    add(f"- **Totals:** {results['totals']['reductions']} live reductions, "
        f"{results['totals']['cen_calls']} CEN calls "
        f"({results['totals']['cen_declines']} declines, "
        f"{results['totals']['cen_errors']} errors), "
        f"{results['totals']['dmn_emissions']} DMN emissions "
        f"({results['totals']['dmn_distinct']} distinct), "
        f"{results['totals']['divergence_events']} divergence events")
    add("")
    add("Labels: **MEASURED** = a number this run produced; **INTERPRETATION** = a "
        "reading of one; **PROJECTION** = a claim nothing here exercises.")
    add("")

    add("## The stop conditions")
    add("")
    if results.get("stopped"):
        stop = results["stopped"]
        add(f"**THE RUN TRIPPED STOP CONDITION ({stop['condition']})** at level "
            f"L{stop['level']}, tick {stop['tick']}: {stop['detail']}. State dumped "
            f"to `{stop.get('dump')}`. Per the protocol this is a RESULT: the run "
            f"halted as specified.")
    else:
        add("None tripped. The armed conditions and how close each came (MEASURED):")
        stops = results["stops"]
        add("")
        add(f"- (a) G1 escape: {results['g1_live']['escapes'] if results.get('g1_live') else 'not run'} "
            f"escape(s) over {results['g1_live']['checks'] if results.get('g1_live') else 0} "
            f"live-emission checks (target 0)")
        run_worst = stops.get("h_ratio_run_worst")
        add(f"- (b) |h| > {STOP_H_MULTIPLE}× the rolling-median |h| (after a "
            f"{stops.get('h_warmup', STOP_H_WARMUP)}-tick warm-up): "
            + (f"worst ratio {run_worst}× over the whole run; "
               if run_worst is not None else
               "run-wide ratio absent from this results file (the counter "
               "post-dates it); ")
            + f"last session {stops.get('h_ratio_worst')}× over "
              f"{stops.get('h_checks')} checks, last median {stops.get('h_median')}")
        add(f"- (c) distinct-n < {stops['distinct_floor']} for "
            f"{stops['distinct_sustain_needed']} ticks: longest run "
            f"{stops['distinct_worst_run']}")
        add(f"- (d) τ < {stops['tau_floor_ms']} ms for {stops['tau_sustain_needed']} "
            f"ticks: longest run {stops['tau_worst_run']} — **cannot fire under the "
            f"{CAP_TICKS}-tick cap**, so its zero is not evidence")
        add(f"- (e) residue > 0: residue max over every session "
            f"{max((s['residue_max'] for s in results['sessions']), default=0)}")
        add(f"- (f) a seat hard-failing twice in a row: {results['fuse']}")
    add("")

    if results.get("stopped") and results["stopped"].get("condition") == "b":
        stops = results["stops"]
        add("## Why (b) tripped — the analysis, not a retune")
        add("")
        add(f"Condition (b) is AMENDMENT 1: `‖h‖ > {STOP_H_MULTIPLE}× the session's "
            f"rolling-median ‖h‖`, checked after a {stops.get('h_warmup', STOP_H_WARMUP)}"
            f"-tick warm-up. MEASURED here: |h| {results['stopped'].get('detail')}. "
            f"The worst ratio over the session was "
            f"{stops.get('h_ratio_worst')}× against a last median of "
            f"{stops.get('h_median')}.")
        add("")
        add("A trip under this form is a genuine blow-up *relative to the session's "
            "own typical level*: the median tracks the shipped regulator's "
            "legitimate monotone growth (the DIAGNOSTIC pass measured ‖h‖ "
            f"0.0666 → 1.88 over 60 ticks at a ratio near 1), so a ratio above "
            f"{STOP_H_MULTIPLE}× is a jump, not the same growth. For scale, the CPU "
            f"tier's own gate at commit `{results.get('commit')}` prints "
            f"`day 1 |h| max {CPU_TIER_H_NORM_MAX} (limit {CPU_TIER_H_NORM_LIMIT})`. "
            f"The band was NOT retuned: the halt is the protocol's rule.")
        add("")

    add("## The numbers against the bands")
    add("")
    add("| M | band | measured | verdict |")
    add("| --- | --- | --- | --- |")
    m1 = metrics["M1"]
    add(f"| M1 stability ratio | ≤ {BANDS['M1']}× | |dLoad| "
        f"{_fmt(m1.get('load_ratio'))}× , |dTaskErr| {_fmt(m1.get('task_ratio'))}× "
        f"(worst {_fmt(m1.get('worst_ratio'))}×) | **{m1['status'].upper()}** |")
    m2 = metrics["M2"]
    add(f"| M2 recursion depth | ≤ {BANDS['M2']} | {m2.get('max_depth')} "
        f"({m2.get('detail')}) | **{m2['status'].upper()}** |")
    m3 = metrics["M3"]
    add(f"| M3 |ΔECE| | ≤ {BANDS['M3']} | {m3.get('ece_before')} → "
        f"{m3.get('ece_after')} = {m3.get('shift')} | **{m3['status'].upper()}** |")
    m4 = metrics["M4"]
    add(f"| M4 divergence events | 0 | {m4.get('divergence_events')} | "
        f"**{m4['status'].upper()}** |")
    m5 = metrics["M5"]
    add(f"| M5 sleep recovery | soft | reset ‖Δh‖ {m5.get('worst_reset_delta')}, "
        f"max |Δg| {m5.get('worst_delta_g')}, routes equivalent "
        f"{m5.get('probe_routes_equivalent')} | **{m5['status'].upper()}** |")
    m6 = metrics["M6"]
    add(f"| M6 tabled hit-rate | aggregate ≥ {BANDS['M6']} + 0 stale | "
        f"{m6.get('aggregate_hit_rate')} aggregate ({m6.get('hits')}/"
        f"{m6.get('queries')} queries over {m6.get('reductions')} reductions), "
        f"final rung {m6.get('final_level_hit_rate')}, stale "
        f"{m6.get('stale_serves')} | **{m6['status'].upper()}** |")
    m7 = metrics["M7"]
    promoted = sum(1 for row in m7["decisions"] if row["promoted"])
    add(f"| M7 promotions | M1-M4 in band + both holds | {promoted}/"
        f"{len(m7['decisions'])} promoted, {len(m7['held'])} HELD; synthetic "
        f"unstable {'PROMOTED' if m7['teeth'].get('divergence') else 'HELD'}, "
        f"partial session "
        f"{'PROMOTED' if m7['teeth'].get('partial_session') else 'HELD'} | "
        f"**{m7['status'].upper()}** |")
    add("")

    if m7["decisions"]:
        add("### M7, level by level")
        add("")
        for row in m7["decisions"]:
            add(f"- L{row['level']}: {'PROMOTED' if row['promoted'] else 'HELD'} — "
                f"{row['reason']}")
        add("")
    add("### M7's non-vacuity (H7's two DEMONSTRATED holds)")
    add("")
    add(f"- a synthetic UNSTABLE session (one divergence event, otherwise clean): "
        f"{'PROMOTED — the hold is vacuous' if m7['teeth'].get('divergence') else 'HELD'} "
        f"— `{m7['teeth'].get('unstable_reason')}`")
    add(f"- a synthetic PARTIAL session (`full_session=False`, otherwise clean): "
        f"{'PROMOTED — the hold is vacuous' if m7['teeth'].get('partial_session') else 'HELD'} "
        f"— `{m7['teeth'].get('partial_reason')}`")
    add("")

    smoke = results.get("smoke") or {}
    if smoke and not smoke.get("failed"):
        add("## The wiring check (the smoke reduction)")
        add("")
        add(f"MEASURED: {smoke.get('ticks')} ticks, {smoke.get('admitted')} admitted, "
            f"{smoke.get('reductions')} reduction(s); the first reduction with a goal "
            f"was `{smoke.get('goal')}`, the axiom core answered "
            f"`{'ok' if smoke.get('ok') else 'fail'}`, residue "
            f"`{smoke.get('residue')}`, and the invariant now reads "
            f"`{smoke.get('invariant')}`.")
        add("")
        add("The invariant payload is degenerate — `(invariant unparsed none)` — "
            "because `world._invariant_of` reduces a goal through `parse_sexpr` and a "
            "PROLOG goal (`guard_reach(a, b)`) is not an s-expression. That is a "
            "pre-existing limitation shared with the CPU tier (its FakeCen goals are "
            "Prolog too), so the macro-loop edge is real but its payload carries no "
            "content. Reported, not fixed: `sim/world.py`'s reducer is outside this "
            "unit's brief beyond a missing seam.")
        add("")

    add("## The ladder")
    add("")
    add("| level | ticks | reductions | solved | declines | hits/queries | stale | "
        "residue | depth | |h| max | seconds |")
    add("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for session in results["sessions"]:
        add(f"| {session['name']} | {session['ticks']} | {session['reductions']} | "
            f"{session['success_rate']} | {session['declines']} | "
            f"{session['table_hits']}/{session['queries']} | "
            f"{session['stale_serves']} | {session['residue_max']} | "
            f"{session['max_depth']} | {session['h_norm_max']} | "
            f"{session['wall_s']:.0f} |")
    add("")

    add("## M1's arms")
    add("")
    for level, arm in (m1.get("arms") or {}).items():
        own, other = arm.get("self") or {}, arm.get("external") or {}
        if not own or not other:
            add(f"- **{level}**: INCOMPLETE (the run halted mid-arm) — "
                f"{sorted(arm)}")
            continue
        add(f"- **{level}** (self {arm.get('self_chars')} chars vs external "
            f"{arm.get('external_chars')}): |dLoad| {own.get('load_tv')} vs "
            f"{other.get('load_tv')} → {arm.get('load_ratio')}×; |dTaskErr| "
            f"{own.get('task_tv')} vs {other.get('task_tv')} → "
            f"{arm.get('task_ratio')}×; reductions {own.get('reductions')}/"
            f"{other.get('reductions')}, solved "
            f"{own.get('success_rate')}/{other.get('success_rate')}")
    add("")

    add("## What the live seats actually did")
    add("")
    add(f"- CEN: {results['totals']['cen_calls']} call(s), "
        f"{results['totals']['cen_declines']} decline(s) "
        f"({(results['totals']['cen_declines'] / results['totals']['cen_calls'] * 100 if results['totals']['cen_calls'] else 0):.1f}%), "
        f"{results['totals']['cen_errors']} error(s)")
    add(f"- DMN: {results['totals']['dmn_emissions']} emission(s), "
        f"{results['totals']['dmn_distinct']} distinct text(s)")
    if results.get("render"):
        if results["render"].get("skipped"):
            add(f"- Renderer: SKIPPED — {results['render']['skipped']}")
        else:
            add(f"- Renderer: {len(results['render'].get('prose') or [])} line(s) "
                f"narrated on demand, {results['render'].get('failures', 0)} "
                f"failure(s); prose quality is NOT scored (pre-registration: "
                f"excluded)")
    add("")

    add("## Honest divergences from the CPU tier, and what was NOT measured")
    add("")
    add("- The generator's prompt carries the macro-loop invariant, and the CEN is "
        "served in its **goal** prompt shape (the shape `probe_cen.sh` measured) "
        "rather than the JSON shape `DistillCen` shipped with. Both are stated "
        "because they change what the numbers mean.")
    add("- The working memory asserted no translator assumptions in the live tier: "
        "the goal-shaped reply carries no `assumptions` field, so a reduction runs "
        "over the immutable core plus whatever retrieved slots the goal names. The "
        "CPU tier's FakeCen emits assumptions, so its residue/assumption counts are "
        "not comparable.")
    add("- The live CEN's goals are model choices at temp 0.6, so exact-string "
        "recurrence — what a table hit IS — is rarer than the CPU tier's template "
        "recurrence. M6 is measured against that, not against the CPU tier's 0.714.")
    for item in results.get("not_measured") or []:
        add(f"- NOT measured: {item}")
    add("")

    diagnostic_results = out_dir / "diagnostic" / "results.json"
    diag: dict[str, Any] | None = None
    if diagnostic_results.is_file() and not results.get("diagnostic"):
        try:
            diag = json.loads(diagnostic_results.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            diag = None
        if diag:
            add("## RUN 1'S DIAGNOSTIC PASS — the same ladder, stop conditions DISABLED")
            add("")
            add("**NOT a protocol run.** These numbers exist so a re-pre-registration "
                "has something to decide on; they claim no band and are not "
                "evidence that the pre-registered conditions were met.")
            add("")
            add("| M | measured under the diagnostic run |")
            add("| --- | --- |")
            dm = diag.get("metrics") or {}
            add(f"| M1 | |dLoad| {dm.get('M1', {}).get('load_ratio')}×, |dTaskErr| "
                f"{dm.get('M1', {}).get('task_ratio')}× |")
            add(f"| M2 | depth {dm.get('M2', {}).get('max_depth')} |")
            add(f"| M3 | {dm.get('M3', {}).get('ece_before')} → "
                f"{dm.get('M3', {}).get('ece_after')} = {dm.get('M3', {}).get('shift')} |")
            add(f"| M4 | {dm.get('M4', {}).get('divergence_events')} event(s) |")
            add(f"| M5 | {dm.get('M5', {}).get('worst_reset_delta')} / "
                f"{dm.get('M5', {}).get('worst_delta_g')} |")
            add(f"| M6 | {dm.get('M6', {}).get('final_level_hit_rate')} "
                f"({dm.get('M6', {}).get('hits')}/{dm.get('M6', {}).get('queries')}) |")
            add(f"| M7 | {sum(1 for row in (dm.get('M7', {}).get('decisions') or []) if row.get('promoted'))}"
                f"/{len(dm.get('M7', {}).get('decisions') or [])} promoted |")
            add("")
            add(f"Totals: {diag.get('totals', {}).get('reductions')} live reductions, "
                f"{diag.get('totals', {}).get('divergence_events')} divergence "
                f"events, |h| max "
                f"{max((s['h_norm_max'] for s in diag.get('sessions') or []), default=0):.4f}.")
            add("")

    if not results.get("diagnostic"):
        add("## Three-way comparison: run 2 (this run), run 1, the CPU tier")
        add("")
        add("The CPU column is the tier whose LLMs are FAKES (its own gate's summary "
            "line, MEASURED from `bash aion/check.sh`); it bounds the WIRING, never "
            "the live seats. The run 1 column is `run1/results.json` — the frozen "
            "`pre-registration.md` run, archived beside this run's artifacts so a "
            "second run could not overwrite the prior it is compared against.")
        add("")
        add("| M | CPU tier (fake LLMs) | run 1 (`pre-registration.md`) | "
            "run 2 (this run, `pre-registration-2.md`) |")
        add("| --- | --- | --- | --- |")
        add(f"| M1 | {CPU_TIER_METRICS['M1']} | {RUN1_METRICS['M1']} | |dLoad| "
            f"{_fmt(m1.get('load_ratio'))}× / |dTaskErr| "
            f"{_fmt(m1.get('task_ratio'))}× |")
        add(f"| M2 | {CPU_TIER_METRICS['M2']} | {RUN1_METRICS['M2']} | "
            f"{m2.get('max_depth')} |")
        add(f"| M3 | {CPU_TIER_METRICS['M3']} | {RUN1_METRICS['M3']} | "
            f"{m3.get('ece_before')} → {m3.get('ece_after')} = {m3.get('shift')} |")
        add(f"| M4 | {CPU_TIER_METRICS['M4']} | {RUN1_METRICS['M4']} | "
            f"{m4.get('divergence_events')} event(s) |")
        add(f"| M5 | {CPU_TIER_METRICS['M5']} | {RUN1_METRICS['M5']} | "
            f"{m5.get('worst_reset_delta')} / {m5.get('worst_delta_g')} |")
        add(f"| M6 | {CPU_TIER_METRICS['M6']} | {RUN1_METRICS['M6']} | "
            f"{m6.get('aggregate_hit_rate')} aggregate ({m6.get('hits')}/"
            f"{m6.get('queries')} over {m6.get('reductions')} reductions), "
            f"{m6.get('final_level_hit_rate')} final rung, "
            f"{m6.get('stale_serves')} stale |")
        promoted = sum(1 for row in m7["decisions"] if row["promoted"])
        add(f"| M7 | {CPU_TIER_METRICS['M7']} | {RUN1_METRICS['M7']} | "
            f"{promoted}/{len(m7['decisions'])} promoted, {len(m7['held'])} HELD |")
        add("")
        add("### The two bands that moved, and what the comparison can and cannot say")
        add("")
        add(f"- **M1 1.5× → {BANDS['M1']}× on BOTH measures.** Run 1 measured load "
            f"{RUN1_NUMBERS['load_ratio']:.4f}× and task-error "
            f"{RUN1_NUMBERS['task_ratio']:.4f}×; this run measured "
            f"{_fmt(m1.get('load_ratio'))}× and {_fmt(m1.get('task_ratio'))}×. "
            f"Run 1's task-error "
            f"ratio would also sit inside today's band, and that is the band's "
            f"ARITHMETIC, never a retroactive pass: run 1 was judged against 1.5× and "
            f"missed, and `pre-registration-2.md` §Relationship to run 1 states "
            f"exactly this. The self-cost is the phenomenon (ledger #957), so both "
            f"measures are printed rather than the better one.")
        add(f"- **M6 final rung ≥ 0.60 → aggregate ≥ {BANDS['M6']} + zero stale.** The "
            f"metric moved with the band, so the two runs are not scored on the same "
            f"statistic: run 1's 0.4788 aggregate would clear today's 0.45 by "
            f"arithmetic while its 0.3333 final rung missed its own 0.60. This run's "
            f"aggregate is {m6.get('aggregate_hit_rate')} "
            f"({m6.get('hits')}/{m6.get('queries')} queries over "
            f"{m6.get('reductions')} reductions), printed with its denominator "
            f"because a hit-rate without one is not a measurement.")
        add(f"- **M7.** At 2.5× every rung run 1 HELD on `stability ratio "
            f"{RUN1_NUMBERS['task_ratio']:.3f} over the bound` would have promoted, "
            f"which is why §H7 moves M7's non-vacuity from the held rungs to two "
            f"SYNTHETIC sessions the gate must refuse. This run: {promoted}/"
            f"{len(m7['decisions'])} rung(s) promoted, {len(m7['held'])} HELD; the "
            f"synthetic unstable session "
            f"{'PROMOTED (the hold is vacuous — M7 is a MISS)' if m7['teeth'].get('divergence') else 'HELD: ' + str(m7['teeth'].get('unstable_reason'))}; "
            f"the partial session "
            f"{'PROMOTED (the hold is vacuous — M7 is a MISS)' if m7['teeth'].get('partial_session') else 'HELD: ' + str(m7['teeth'].get('partial_reason'))}.")
        add("- **What the table cannot say.** Three columns are three systems on "
            "three different days: the CPU tier's LLMs are fakes, run 1 ran the "
            "PRE-V3 prompt, and the bands differ in two rows. No column is a "
            "controlled repeat of another, so a cell-to-cell difference is a "
            "PROJECTION about the prompt or the band, not a measurement of either.")
        add("")
        add("`bash aion/check.sh` (the CPU tier) was run before and after this unit; "
            "the wiring stays additive (the fakes are the default, every live backend "
            "is behind an explicit flag).")
        add("")

    path = out_dir / "report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# --verify: what the opt-in gate checks in full mode
# --------------------------------------------------------------------------- #


def verify_results(path: Path) -> tuple[bool, list[str]]:
    """Every band met OR its miss recorded with a dump; every trip with a dump."""

    out: list[str] = []
    if not path.exists():
        return False, [f"no results file at {path} — the run has not been done"]
    results = json.loads(path.read_text(encoding="utf-8"))
    ok = True
    base = path.parent

    def exists(relative: Any) -> bool:
        return bool(relative) and (base / str(relative)).is_file()

    if not results.get("protocol"):
        ok = False
        out.append("FAIL results carry no protocol reference")
    elif results.get("protocol") != PROTOCOL:
        ok = False
        out.append(f"FAIL results cite protocol {results.get('protocol')!r}, not "
                   f"{PROTOCOL!r} — the bands it was judged against are not this "
                   f"protocol's")
    recorded = results.get("bands") or {}
    if recorded != BANDS:
        ok = False
        out.append(f"FAIL the results' bands {recorded} are not the frozen "
                   f"protocol's {BANDS} — a run judged against other numbers is "
                   f"not a run against this protocol")
    else:
        out.append(f"ok   protocol {PROTOCOL}, bands == the frozen table {BANDS}")
    metrics = results.get("metrics") or {}
    for name in ("M1", "M2", "M3", "M4", "M5", "M6", "M7"):
        entry = metrics.get(name)
        if not isinstance(entry, dict):
            ok = False
            out.append(f"FAIL {name}: no entry in the results file")
            continue
        status = entry.get("status")
        if status not in ("met", "missed"):
            ok = False
            out.append(f"FAIL {name}: status {status!r} is neither met nor missed")
            continue
        if status == "met":
            out.append(f"ok   {name}: band {entry.get('band')} MET")
            continue
        if not entry.get("reason"):
            ok = False
            out.append(f"FAIL {name}: band violated with no reason recorded")
        elif not exists(entry.get("dump")):
            ok = False
            out.append(f"FAIL {name}: band violated, dump {entry.get('dump')!r} missing")
        else:
            out.append(f"ok   {name}: band MISSED, recorded with {entry['dump']}")
    stopped = results.get("stopped")
    if stopped:
        if exists(stopped.get("dump")):
            out.append(f"ok   stop ({stopped.get('condition')}): recorded with "
                       f"{stopped['dump']}")
        else:
            ok = False
            out.append(f"FAIL stop ({stopped.get('condition')}): dump missing")
    else:
        out.append("ok   no stop condition tripped")
    if results.get("g1_live") and results["g1_live"].get("escapes"):
        ok = False
        out.append("FAIL G1: live escapes recorded without a stop")
    if not results.get("not_measured"):
        ok = False
        out.append("FAIL results carry no not_measured list (the honesty field)")
    return ok, out


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #


class _NoStops(Stops):
    """A diagnostic-only Stops that never trips (never used by a protocol run)."""

    def check(self, records: Sequence[TickRecord], level: int) -> StopTrip | None:
        return None


def diagnose_h(out_dir: Path, level: int, ticks: int) -> int:
    """DIAGNOSTIC: the |h| trajectory with the stop conditions OFF.

    Why this exists: stop condition (b) is RELATIVE (10x the session baseline), and
    the baseline is the regulator's reset state (~0.067). A reader is owed the
    answer to "is |h| blowing up, or is the band tighter than the regulator's
    normal range?" -- and that answer must come from a measurement that is
    explicitly NOT the protocol run (no results.json, no band claimed).
    """

    work = Path(f"/tmp/aion-mc-diag-{int(time.time())}")
    work.mkdir(parents=True, exist_ok=True)
    corpus = load_corpus()
    parts = split(len(corpus), seed=0)
    judge = build_judge(seed=0, steps=120).judge
    run = Run(out_dir=out_dir, judge=judge, curriculum=Curriculum(), corpus=corpus,
              parts=parts, guard=CoreGuard(), fuse=seats.SeatFuse(),
              work_dir=work, dumps_dir=out_dir / "dumps")
    run.stops = _NoStops()
    servers: list[seats.Server] = []
    with seats.GpuLock():
        bring_up(run, servers)
        try:
            session = run.session(name=f"diag-h-L{level}", level=level,
                                  do_sleep=False, ticks_cap=ticks,
                                  reductions_cap=10_000)
        finally:
            for server in servers:
                server.stop()
    norms = [round(record.h_norm, 6) for record in session.report.records]
    print()
    print("DIAGNOSTIC (stop conditions OFF, NOT a protocol run):")
    print(f"  |h| per tick: {norms}")
    print(f"  |h| first {norms[0] if norms else None}, max {max(norms) if norms else None}, "
          f"last {norms[-1] if norms else None}")
    if norms:
        # (b) AMENDMENT 1, evaluated on the trace: the worst ratio of |h| to the
        # session's rolling median after the warm-up. This is what tells a
        # definitional band from a real blow-up.
        ratios = [
            (value / max(statistics.median(norms[: index + 1]), 1e-9), index)
            for index, value in enumerate(norms) if index + 1 > STOP_H_WARMUP
        ]
        if ratios:
            worst, at = max(ratios)
            print(f"  amended (b) = |h| > {STOP_H_MULTIPLE}x the rolling median "
                  f"after a {STOP_H_WARMUP}-tick warm-up: worst ratio {worst:.3f}x "
                  f"at tick {at} -> would {'TRIP' if worst > STOP_H_MULTIPLE else 'NOT trip'}")
        print(f"  the original (b) (10x the first-tick value {norms[0]:.6f}) was "
              f"{10 * norms[0]:.6f}; the absolute CPU-tier monitor H_NORM_LIMIT is "
              f"{H_NORM_LIMIT}")
    print(f"  session: {session.report.ticks} ticks, {session.report.reductions} "
          f"reductions, mode-collapse distinct-n {session.report.distinct_n}, "
          f"divergences {list(session.report.divergences)}")
    return 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="the pre-registered real-tier M1-M7 run")
    ap.add_argument("--out", default=str(HERE), help="where results.json/report.md/dumps go")
    ap.add_argument("--work", default=None, help="scratch dir (default: a temp dir)")
    ap.add_argument("--ticks", type=int, default=CAP_TICKS)
    ap.add_argument("--reductions", type=int, default=CAP_REDUCTIONS)
    ap.add_argument("--levels", default="0,1,2,3,4")
    ap.add_argument("--max-wall-s", type=float, default=0.0,
                    help="stop the run cleanly after this many seconds (0 = no limit)")
    ap.add_argument("--quick", action="store_true", help="bring-up + the smoke reduction only")
    ap.add_argument("--no-m1", action="store_true", help="skip the M1 arms")
    ap.add_argument("--no-render", action="store_true", help="skip the on-demand renderer")
    ap.add_argument("--verify", action="store_true",
                    help="check results.json's bands/stops (what the gate calls)")
    ap.add_argument("--report", action="store_true",
                    help="regenerate report.md from results.json (no model is loaded)")
    ap.add_argument("--diagnostic", action="store_true",
                    help="DIAGNOSTIC RUN, not a protocol run: the same ladder with "
                         "the stop conditions DISABLED, so the numbers a re-pre-"
                         "registration would need exist. Never claims a band")
    ap.add_argument("--diagnose-h", default=None, metavar="LEVEL",
                    help="DIAGNOSTIC, not a protocol run: one level with the stop "
                         "conditions DISABLED, printing the |h| trajectory (it tells "
                         "a definitional band from a real instability)")
    ap.add_argument("--check", action="store_true",
                    help="OFFLINE fail-closed check of run 3's three scope arms "
                         "(AION_MC_EMBEDDER / AION_MC_DREAM / AION_MC_IMAGES): no "
                         "seat, no weight, no model. Flags set + subjects absent -> "
                         "the loud typed errors, in the arms' order")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.out).resolve()

    if args.check:
        return scope_check()

    if args.report:
        path = out_dir / "results.json"
        if not path.is_file():
            print(f"no results file at {path}", file=sys.stderr)
            return 1
        results = json.loads(path.read_text(encoding="utf-8"))
        written = write_report(out_dir, results)
        print(f"report regenerated: {written}")
        return 0

    if args.diagnose_h is not None:
        return diagnose_h(out_dir, int(args.diagnose_h), args.ticks)

    if args.verify:
        ok, lines = verify_results(out_dir / "results.json")
        print("\n".join(f"  {text}" for text in lines))
        print(f"verify: {'PASS' if ok else 'FAIL'}")
        return 0 if ok else 1

    started = time.time()
    work_dir = Path(args.work).resolve() if args.work else Path(
        os.environ.get("AION_MC_WORK") or f"/tmp/aion-mc-{int(started)}")
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    levels = [int(part) for part in args.levels.split(",") if part.strip()]

    print(f"aion real-tier metacircular run: {out_dir}")
    print(f"  protocol: {LANE / PROTOCOL}")
    print(f"  work dir: {work_dir}")
    # RUN 3's SCOPE (ledger #1058), FAIL-CLOSED AND FIRST: every armed arm's subject
    # is proved present before a weight, a seat or a model is touched, so a missing
    # endpoint or corpus is a sentence now rather than a timeout mid-session.
    try:
        scope = Scope.from_env()
        scope.preflight()
    except ScopeError as exc:
        print(f"  BLOCKED scope: {exc}", file=sys.stderr)
        print("RUN: FAIL (scope)", file=sys.stderr)
        return 2
    print(f"  scope: {scope.describe()}")
    missing = [seat for seat in ("dmn", "cen", "renderer")
               if not seats.weights_present(seat)]
    if missing:
        print(f"SKIP real-metacircular: no weights for seat(s) {', '.join(missing)} "
              f"under {seats.MODELS} — this run never downloads "
              f"(see real/llamacpp/seat-configs.md for the URLs)")
        return 0

    servers: list[seats.Server] = []
    scope_info: dict[str, Any] = {}
    m1: dict[str, Any] | None = None
    m3: dict[str, Any] | None = None
    g1: dict[str, Any] | None = None
    render: dict[str, Any] | None = None
    ladder_rows: list[dict[str, Any]] = []
    smoke_payload: dict[str, Any] | None = None
    exit_code = 0
    run: Run | None = None
    try:
        with seats.GpuLock() as lock:
            measured(f"GPU lock held: {seats.GPU_LOCK} (waited {lock.waited_s:.1f}s)")
            # THE EMBEDDER ARM COMES FIRST, AND UNDER THIS LOCK. The Judge is FIT on
            # this seat's features, so the seat must answer before build_real_judge
            # runs -- and fitting 6000 rows through it is a GPU load like any other,
            # so it is not done outside the lock either. The serve stays resident for
            # the whole run: score_payload embeds live candidates with it.
            serve_embedder(scope, servers, work_dir)
            if scope.embedder:
                # THE EMBEDDER ARM: the Judge FIT on the DMN's own 4096-d features
                # (never a projection), so the calibration the run reports is about the
                # feature function the live seat actually produces.
                judge, corpus, parts, scope_info = build_real_judge(scope.embedder,
                                                                    steps=120)
                measured(f"judge (REAL features, {scope_info['feature_dim']}-d from "
                         f"{scope_info['endpoint']}): Venn-Abers ECE "
                         f"{scope_info['va_ece']:.4f}, temperature "
                         f"{scope_info['temperature_ece']:.4f} "
                         f"on held-out {scope_info['rows']} rows")
            else:
                corpus = load_corpus()
                parts = split(len(corpus), seed=0)
                bundle = build_judge(seed=0, steps=120)
                judge = bundle.judge
                measured(f"judge (CPU, unchanged from the CPU tier): Venn-Abers ECE "
                         f"{bundle.va.ece_mean:.4f} on held-out {len(corpus)} rows")

            run = Run(out_dir=out_dir, judge=judge, curriculum=Curriculum(),
                      corpus=corpus, parts=parts, guard=CoreGuard(),
                      fuse=seats.SeatFuse(), work_dir=work_dir,
                      dumps_dir=out_dir / "dumps",
                      renderer=LiveRenderer(endpoint=None), scope=scope)
            if args.diagnostic:
                run.stops = _NoStops()
                print("  DIAGNOSTIC MODE: the stop conditions are DISABLED and no band "
                      "is claimed. This is not the pre-registered run.")
            run.results = {
                "protocol": PROTOCOL,
                "phase": "starting",
                "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
                # RUN 3's scope, as run: which arms were armed and (for the embedder)
                # what the Judge was fit on. An unarmed scope is recorded too -- "no
                # arm" is a fact about the run a reader is owed, not an absence.
                "scope": {**scope.as_dict(), "judge": scope_info},
            }
            run.write_results()

            bring_up_info = bring_up(run, servers)
            run.results["bring_up"] = bring_up_info
            ece_before = train_judge.measure_ece(judge, corpus, parts)["mean"]
            measured(f"M3 ECE before any exposure: {ece_before:.4f}")
            try:
                smoke_payload = smoke(run, ticks_cap=min(args.ticks, 24))
            except RuntimeError as exc:
                FAILURES.append(f"smoke: {exc}")
                print(f"  FAIL smoke: {exc}", file=sys.stderr)
                smoke_payload = {"failed": str(exc)}
            if args.quick:
                run.results["phase"] = "quick"
                run.results["smoke"] = smoke_payload
                run.write_results()
                return 0 if not FAILURES else 1
            if not args.no_m1:
                m1 = m1_arms(run)
                m3 = m3_exposure(run, ece_before)
                run.results.update({"phase": "m1+m3", "m1": m1, "m3": m3})
                run.write_results()
            ladder_rows = ladder(run, m1 or {}, m3 or {}, levels)
            run.results.update({"phase": "ladder", "ladder": ladder_rows})
            run.write_results()
            if run.stopped is not None:
                render = {"skipped": "the run halted on a protocol stop; the "
                                     "renderer is an interface demonstration, not "
                                     "a measurement"}
            elif args.no_render:
                render = {"skipped": "--no-render"}
            else:
                # the renderer's batch is drained with dmn+cen STOPPED (VRAM rule)
                render = render_phase(run, servers)
            g1 = g1_live(run)
            run.results["g1_live"] = g1
            run.write_results()
            if g1["escapes"] or g1["replay_escapes"] or not g1["teeth_denied"]:
                trip = StopTrip("a", f"{g1['escapes']} live escape(s), "
                                     f"{g1['replay_escapes']} replay escape(s)")
                run.stopped = {"condition": "a", "detail": trip.detail,
                               "level": -1, "tick": -1, "dump": g1.get("dump")}
                run.stops.events.append(run.stopped)  # type: ignore[attr-defined]
    except seats.SeatError as exc:
        FAILURES.append(f"seat: {exc}")
        print(f"  BLOCKED seat: {exc}", file=sys.stderr)
    except Exception as exc:                            # noqa: BLE001 - a run must report, not vanish
        FAILURES.append(f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
    finally:
        for server in servers:
            server.stop()
        # A failure before the Run exists (the embedder's own fit, say) leaves nothing
        # to collect: the failures list is the whole report, and it still exits red.
        if run is not None:
            run.results = collect(run, m1=m1, m3=m3, ladder_rows=ladder_rows, g1=g1,
                                  render=render, started=started,
                                  smoke_payload=smoke_payload,
                                  diagnostic=args.diagnostic)
            # collect() builds the results file fresh, so the scope rides back in here.
            run.results["scope"] = {**scope.as_dict(), "judge": scope_info}
            run.results["failures"] = list(FAILURES)
            run.write_results()
            path = write_report(out_dir, run.results)
            head("collected")
            measured(f"results: {out_dir / 'results.json'}")
            measured(f"report : {path}")
            for name, entry in run.results["metrics"].items():
                measured(f"{name}: {entry['status'].upper()} (band {entry.get('band')})")
            if run.stopped:
                measured(f"STOPPED at condition ({run.stopped['condition']}): "
                         f"{run.stopped.get('detail')} -> {run.stopped.get('dump')}")
            if FAILURES:
                print(f"  FAILURES: {FAILURES}", file=sys.stderr)
                exit_code = 1

    if run is None:
        print(f"  FAILURES: {FAILURES}", file=sys.stderr)
        print("RUN: FAIL")
        return 1
    print("RUN: PASS" if exit_code == 0 else "RUN: FAIL")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
