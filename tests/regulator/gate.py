#!/usr/bin/env python3
"""GATE DRIVER for ``aion/scripts/check-regulator.sh`` -- Phase 3, CPU tier.

Four sections, each printing the numbers it asserts on, so a reader of the gate's
output can disagree with the verdict without re-running anything:

(a) CALIBRATION   -- ECE <= 0.05 on held-out, per output, plus the reliability
                     bins for the shipped calibrator;
(b) PHASE PLANE   -- synthetic (semvec, load) grid: high-value+high-load throttles,
                     low-value routes back to DMN, high-value+low-load admits fast,
                     and no cell inverts either documented monotone axis;
(c) STIFFNESS     -- adversarial clamped telemetry, 100k ticks, zero NaN, and the
                     solver-effort (rejection proxy) rate against a smooth baseline
                     through the same code path;
(d) LATENCY       -- P50/P99 of the single-tick path against a CPU bound.

Exit status is nonzero if any assertion fails.  CPU only, seeded, no network, no
model endpoint, no container.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]      # aion/
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aion.judge import calibration as cal              # noqa: E402
from aion.bus.envelope import Route                    # noqa: E402
from aion.judge.head import OUTPUTS, semvec_from_scores  # noqa: E402
from aion.regulator import gate, ode                   # noqa: E402

#: The alarm threshold for the rejection proxy (extra step attempts per tick).
REJECTION_ALARM = 0.50
#: The CPU bound for one tick.  A tick is one dopri5 solve over a 64-dim state plus
#: two small matmuls; 50ms is ~30x the measured cost, which is what makes it a
#: regression alarm rather than a flake.
LATENCY_P99_BOUND_MS = 50.0
#: 100k ticks, as the plan's stiffness stress asks.
STRESS_TICKS = 100_000

FAILURES: list[str] = []


def check(condition: bool, message: str) -> bool:
    print(f"  {'PASS' if condition else 'FAIL'}  {message}", flush=True)
    if not condition:
        FAILURES.append(message)
    return bool(condition)


def section(title: str) -> None:
    print(f"\n== {title} ==", flush=True)


# --------------------------------------------------------------------------- #
# (a) calibration
# --------------------------------------------------------------------------- #


def calibration_section() -> tuple[cal.Bundle, float]:
    section("(a) CALIBRATION -- Venn-Abers primary, temperature fallback, ECE bound 0.05")
    started = time.time()
    bundle = cal.build(seed=0)
    print(f"  corpus: {len(bundle.corpus)} rows, split {bundle.parts.describe()}", flush=True)
    print(
        f"  head: 2-layer MLP ({bundle.judge.feature_dim}->{bundle.judge.hidden}->3), "
        f"{bundle.training['steps']} full-batch BCE steps, loss "
        f"{bundle.training['losses'][0]:.4f} -> {bundle.training['final_loss']:.4f}",
        flush=True,
    )
    for measurement in (bundle.raw, bundle.va, bundle.temp):
        print(f"  {measurement.as_line()}", flush=True)

    shipped, reason = bundle.shipped()
    print(f"  shipped: {shipped} ({reason})", flush=True)
    check(shipped == "venn-abers", "Venn-Abers meets the bound and ships")
    check(
        bundle.va.ece_mean <= bundle.raw.ece_mean,
        f"calibration improves the mean ECE ({bundle.raw.ece_mean:.4f} -> {bundle.va.ece_mean:.4f})",
    )
    for output in OUTPUTS:
        value = bundle.va.ece_per_output[output]
        check(value <= cal.ECE_BOUND, f"ECE[{output}] = {value:.4f} <= {cal.ECE_BOUND}")

    print(f"  reliability bins of the SHIPPED calibrator ({shipped}), 15 bins:", flush=True)
    for output in OUTPUTS:
        cal.print_table(bundle.va, output)

    # The printed table must be the same object the ECE was computed from: a table
    # that disagrees with its own number is the classic reliability-diagram bug.
    recomputed = {}
    index = 0
    bins = cal.BIN_COUNT
    with torch.no_grad():
        probs = bundle.judge.probabilities(bundle.corpus.features[torch.as_tensor(bundle.parts.test)])
    calibrated = bundle.venn_abers.calibrate(probs.numpy())
    labels = bundle.corpus.labels[torch.as_tensor(bundle.parts.test)].numpy()
    worst_gap = 0.0
    for k, output in enumerate(OUTPUTS):
        rows = bundle.va.table[index : index + bins]
        index += bins
        total = sum(row["count"] for row in rows)
        recomputed[output] = cal.ece(calibrated.points[:, k], labels[:, k])
        for row in rows:
            if row["count"] >= 20:
                worst_gap = max(worst_gap, abs(row["mean_conf"] - row["observed"]))
        check(total == len(bundle.parts.test), f"bins[{output}] cover all {len(bundle.parts.test)} rows")
    for output in OUTPUTS:
        check(
            abs(recomputed[output] - bundle.va.ece_per_output[output]) < 1e-9,
            f"ECE[{output}] recomputes from the printed bins",
        )
    check(worst_gap < 0.15, f"no bin with n>=20 is off by more than 0.15 (worst {worst_gap:.3f})")
    check(
        float(np.mean(calibrated.highs - calibrated.lows)) > 0.0,
        f"Venn-Abers intervals have width (mean {bundle.va.mean_width:.4f})",
    )
    check(
        bundle.va.accuracy < 1.0,
        f"the task is not trivially solved (accuracy {bundle.va.accuracy:.4f} < 1)",
    )
    print(f"  section (a) took {time.time() - started:.1f}s", flush=True)
    return bundle, bundle.va.ece_mean


# --------------------------------------------------------------------------- #
# (b) phase plane
# --------------------------------------------------------------------------- #


def phase_plane_section() -> None:
    section("(b) PHASE PLANE -- admission/cadence monotone, no inverted cell")

    cells = gate.phase_plane()
    print("  grid (value x load, safety=0.90):", flush=True)
    for cell in cells:
        print(f"    {cell.as_line()}", flush=True)

    violations = gate.inverted_cells(cells)
    check(violations == [], f"no inverted cell in the {len(cells)}-cell grid")
    for violation in violations:
        print(f"    VIOLATION: {violation}", flush=True)

    print("  named behaviours the brief asks for:", flush=True)
    high_value_low_load = gate.compose(
        semvec_from_scores(0.9, 0.9, 0.95, 0.9),
        (0.05, 0.05, 0.05, 0.05),
    )
    high_value_high_load = gate.compose(
        semvec_from_scores(0.9, 0.9, 0.95, 0.9),
        (0.95, 0.95, 0.95, 0.95),
    )
    low_value = gate.compose(
        semvec_from_scores(0.05, 0.05, 0.9, 0.9),
        (0.05, 0.05, 0.05, 0.05),
    )
    print(
        f"    high-value+low-load : tau={high_value_low_load.tau_ms:7.2f}ms "
        f"g={high_value_low_load.g:.3f} route={high_value_low_load.route.value} "
        f"admits={high_value_low_load.admits}",
        flush=True,
    )
    print(
        f"    high-value+high-load: tau={high_value_high_load.tau_ms:7.2f}ms "
        f"g={high_value_high_load.g:.3f} route={high_value_high_load.route.value}",
        flush=True,
    )
    print(
        f"    low-value           : tau={low_value.tau_ms:7.2f}ms "
        f"g={low_value.g:.3f} route={low_value.route.value}",
        flush=True,
    )
    check(
        high_value_high_load.tau_ms > high_value_low_load.tau_ms,
        f"high-value+high-load throttles (tau {high_value_high_load.tau_ms:.1f}ms > "
        f"{high_value_low_load.tau_ms:.1f}ms)",
    )
    check(low_value.route.value == "DMN", "low-value fires the route-back-to-DMN")
    check(
        high_value_low_load.admits and high_value_low_load.tau_ms < 100.0,
        f"high-value+low-load admits fast (tau {high_value_low_load.tau_ms:.1f}ms < 100ms)",
    )

    print("  monotone sweeps:", flush=True)
    fixed = semvec_from_scores(0.9, 0.9, 0.9, 0.9)
    loads = (0.0, 0.15, 0.3, 0.5, 0.7, 0.85, 1.0)
    taus = [gate.compose(fixed, (load,) * 4).tau_ms for load in loads]
    print("    tau(load) at value 0.90: " + " ".join(f"{value:7.2f}" for value in taus), flush=True)
    check(taus == sorted(taus) and taus[-1] > taus[0], "tau is non-decreasing in load")

    scores = []
    for value in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9, 1.0):
        decision = gate.compose(
            semvec_from_scores(value, value, 0.9, 0.9),
            (0.3, 0.3, 0.3, 0.3),
        )
        scores.append(decision.admission_score)
    print("    admission(value) at load 0.30: " + " ".join(f"{value:6.3f}" for value in scores), flush=True)
    check(scores == sorted(scores), "admission is non-decreasing in value")
    check(max(scores) > min(scores), "the value axis actually moves admission")

    # Total function over a dense random sweep: no deadlock, bounds held.
    rng = np.random.default_rng(0)
    bounded = True
    for _ in range(2000):
        semvec = semvec_from_scores(
            rng.uniform(), rng.uniform(), rng.uniform(), 0.5
        )
        decision = gate.compose(semvec, tuple(rng.uniform(size=4)))
        bounded &= (
            gate.TAU_MIN_MS <= decision.tau_ms <= gate.TAU_MAX_MS
            and 0.0 <= decision.g <= 1.0
            and decision.route in (Route.DMN, Route.CEN)
        )
    check(bounded, "2000 random decisions stay in bounds (no deadlock, no tau outside [10,5000])")


# --------------------------------------------------------------------------- #
# (c) stiffness
# --------------------------------------------------------------------------- #


def stiffness_section(regulator: ode.NeuralODERegulator) -> dict[str, float]:
    section(f"(c) STIFFNESS -- clamped adversarial spikes, {STRESS_TICKS:,} ticks, zero NaN")

    baseline_inputs = ode.synthetic_ticks(ticks=2000, seed=99)
    started = time.time()
    with torch.no_grad():
        baseline = regulator.run(baseline_inputs)
    baseline_seconds = time.time() - started
    baseline_effort = baseline.effort()
    print(
        f"  smooth baseline (2000 ticks, seed 99): mean {baseline_effort['mean_evals_per_tick']:.2f} "
        f"evals/tick, max {baseline_effort['max_evals_per_tick']:.0f}, {baseline_seconds:.1f}s",
        flush=True,
    )

    stress_inputs = ode.adversarial_ticks(ticks=STRESS_TICKS)
    started = time.time()
    with torch.no_grad():
        stress = regulator.run(stress_inputs)
    stress_seconds = time.time() - started
    effort = stress.effort()
    rate = ode.rejection_proxy_rate(stress)
    baseline_rate = ode.rejection_proxy_rate(baseline)
    print(f"  chunk: {ode.CHUNK} interval(s) per solve (the exact-ZOH setting)", flush=True)
    print(f"  smooth-baseline rejection proxy: {baseline_rate:.4f} extra attempts per tick", flush=True)
    print(
        f"  stress ({STRESS_TICKS:,} ticks): {stress_seconds:.1f}s, mean "
        f"{effort['mean_evals_per_tick']:.2f} evals/tick, max {effort['max_evals_per_tick']:.0f}, "
        f"min {effort['min_evals_per_tick']:.0f}",
        flush=True,
    )
    print(
        f"  solver rejection proxy rate: {rate:.4f} extra attempts per tick "
        f"(baseline {baseline_rate:.4f}, ratio {rate / baseline_rate if baseline_rate else float('inf'):.2f})",
        flush=True,
    )
    print(f"  NaN events: {stress.nan_events}, clamped inputs: {stress.clamp_events}", flush=True)
    print(f"  |h| max: {float(stress.h_norm.max()):.4f}, mean {float(stress.h_norm.mean()):.4f}", flush=True)

    check(stress.nan_free, "zero NaN across the whole run")
    check(bool(torch.isfinite(stress.h).all()), "every state component is finite")
    check(
        int((~stress.failed).all()) == 1,
        "the fail-safe never had to reject a tick",
    )
    check(rate < REJECTION_ALARM, f"rejection proxy {rate:.4f} < alarm {REJECTION_ALARM}")
    check(stress.clamp_events > 0, "the adversarial corpus actually exercised the clamps")
    check(float(stress.h_norm.max()) < 100.0, "the state stays bounded under clamped spikes")

    # The gate must remain total over the whole stress: sample every 250th tick and
    # compose a decision from the real ODE state.
    checked = 0
    total_ok = True
    for tick in range(0, len(stress), 250):
        readout = stress.readout(tick)
        decision = gate.compose(
            semvec_from_scores(
                0.9, 0.9, 0.9, 0.9
            ),
            tuple(float(value) for value in stress_inputs.load[tick].clamp(0.0, 1.0)),
            ode=readout,
        )
        total_ok &= (
            gate.TAU_MIN_MS <= decision.tau_ms <= gate.TAU_MAX_MS
            and 0.0 <= decision.g <= 1.0
            and not decision.sensory_mask
        )
        checked += 1
    check(total_ok, f"{checked} decisions composed from the stressed ODE state stay in bounds")
    return {"rate": rate, "seconds": stress_seconds}


# --------------------------------------------------------------------------- #
# (d) latency
# --------------------------------------------------------------------------- #


def latency_section(regulator: ode.NeuralODERegulator) -> dict[str, float]:
    section("(d) TICK LATENCY -- P50/P99 of the single-tick path")

    tick_inputs = ode.synthetic_ticks(ticks=1, seed=1234)
    state = None
    timings: list[float] = []
    for _ in range(20):                      # warm-up: first call pays solver setup
        _, state = regulator.tick(tick_inputs, h=state)
    for _ in range(300):
        started = time.perf_counter()
        readout, state = regulator.tick(tick_inputs, h=state)
        timings.append((time.perf_counter() - started) * 1000.0)
        if not readout.finite:
            FAILURES.append("a latency tick was not finite")
    samples = np.asarray(timings)
    p50 = float(np.percentile(samples, 50))
    p99 = float(np.percentile(samples, 99))
    print(
        f"  n=300 ticks: P50={p50:.3f}ms P99={p99:.3f}ms mean={samples.mean():.3f}ms "
        f"max={samples.max():.3f}ms",
        flush=True,
    )
    check(p99 < LATENCY_P99_BOUND_MS, f"P99 {p99:.3f}ms < {LATENCY_P99_BOUND_MS}ms")
    check(p50 < LATENCY_P99_BOUND_MS / 2, f"P50 {p50:.3f}ms < {LATENCY_P99_BOUND_MS / 2}ms")
    return {"p50": p50, "p99": p99}


# --------------------------------------------------------------------------- #


def main() -> int:
    torch.set_num_threads(1)
    started = time.time()
    print("GATE regulator: Judge (calibrated) + Neural ODE + lexicographic gate", flush=True)

    bundle, ece_mean = calibration_section()
    phase_plane_section()

    regulator = ode.NeuralODERegulator()
    print("\n== training the accuracy term (next-tick load prediction, adjoint) ==", flush=True)
    corpus = ode.training_corpus(sequences=3, ticks=100, seed=0)
    trained_at = time.time()
    history = regulator.fit(corpus, steps=12, lr=0.01)
    print(
        f"  {history['steps']} steps, load-prediction MSE {history['initial_loss']:.5f} -> "
        f"{history['final_loss']:.5f} in {time.time() - trained_at:.1f}s",
        flush=True,
    )
    check(
        history["final_loss"] <= history["initial_loss"],
        f"the accuracy term decreased ({history['initial_loss']:.5f} -> {history['final_loss']:.5f})",
    )

    stiffness = stiffness_section(regulator)
    latency = latency_section(regulator)

    total = time.time() - started
    print("\n== SUMMARY ==", flush=True)
    print(f"  ECE (shipped calibrator, mean)   : {ece_mean:.4f} (bound {cal.ECE_BOUND})", flush=True)
    print(f"  rejection proxy rate             : {stiffness['rate']:.4f} (alarm {REJECTION_ALARM})", flush=True)
    print(f"  stress wall time                 : {stiffness['seconds']:.1f}s", flush=True)
    print(f"  tick latency P50/P99             : {latency['p50']:.3f}ms / {latency['p99']:.3f}ms", flush=True)
    print(f"  total gate wall time             : {total:.1f}s", flush=True)
    if FAILURES:
        print(f"\nGATE regulator: FAIL ({len(FAILURES)} assertion(s))", flush=True)
        for failure in FAILURES:
            print(f"  - {failure}", flush=True)
        return 1
    print("\nGATE regulator: PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
