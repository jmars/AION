#!/usr/bin/env python3
"""aion/real/llamacpp/embed_bench.py -- THE HASH-VS-REAL ECE TABLE.

The unit's deliverable, and the reason the endpoint exists at all: the Judge's
calibration has so far been measured on HASH features (32 hashed symbol slots,
``aion.judge.head.HashEmbedder``, the CPU-tier stand-in).  This driver measures the
SAME corpus, the SAME three-way split, the SAME seed and the SAME training/fitting
procedure TWICE -- once on hash features, once on the DMN's own last hidden state
(4096-d, MEASURED from the live seat; see ``aion/judge/embedder.py``) -- and prints
the two columns side by side, per split, with interval widths attached.

WHY THE PROCEDURE IS IDENTICAL AND UNTUNED.  A comparison is only worth the
symmetry it keeps.  So:

  * one ``cal.split(len(corpus), seed=0)`` call, reused for both columns -- the
    train/cal/test row indexes are literally the same integers;
  * one ``cal.train_judge(judge, corpus, parts, steps=400, lr=0.05)`` per column,
    the same full-batch BCE the Phase-3 gate runs, with the Judge seeded
    ``20_261_117 + 0`` in both (``cal.build``'s own numbers, mirrored here because
    ``build()`` hardcodes ``HashEmbedder`` -- this driver is the same procedure
    with the embedder pluggable, NOT a second procedure);
  * both calibrators fit on the ``cal`` rows only, and measured on every split, so
    "ECE on test" means the same thing in both columns;
  * NOTHING is tuned per source.  The 4096-d head is not given more steps, a
    different lr, or a dimensionality-reducing layer.  If real features want those,
    that is a follow-up unit with its own measurement -- and inventing them here
    would turn this table into a claim about the tuning rather than the features.

THE METRIC IS THE PHASE-3 ONE.  ``cal.measure`` -> expected calibration error over
15 bins, per output and averaged, plus mean Venn-Abers interval width (``1 - mean
width`` is the ``conf`` the Judge reports, so a wider interval IS a weaker claim --
the second column a calibration table must carry).

The corpus is the committed ``fixtures/judge/corpus.jsonl`` (6000 rows, labels
derived from the fixture's soft scores at 0.5 -- the CPU tier's own convention, so
a reader can compare this table to ``check-regulator.sh``'s section (a) directly).

Usage (the gate does this for you; the server must be up with --embeddings):

    python3 aion/real/llamacpp/embed_bench.py --base http://127.0.0.1:8084
    python3 aion/real/llamacpp/embed_bench.py --sources hash        # offline

Exit status: 0 when the table was produced end to end (every source, every split,
finite numbers); 2 when the real features were UNAVAILABLE (a typed failure --
never a fallback to hash, which would print a table of one column twice); 1 when
an internal assertion failed.  The numbers are REPORTED, not gated: a real column
worse than the hash column is a finding, not a failure, and a bound written before
the measurement would be a bar invented to be cleared.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]          # aion/
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np                                   # noqa: E402
import torch                                         # noqa: E402

from aion.judge import calibration as cal            # noqa: E402
from aion.judge.embedder import EmbedderError, LlamaEmbedder   # noqa: E402
from aion.judge.head import FEATURE_DIM, OUTPUTS, HashEmbedder, Judge  # noqa: E402

#: The splits, in the order the table prints them (fit -> calibration -> held out).
SPLITS: tuple[str, ...] = ("train", "cal", "test")

#: ``cal.build``'s own settings, mirrored so the hash column IS the Phase-3 number.
SEED = 0
STEPS = 400
LR = 0.05

CALIBRATORS = ("uncalibrated", "venn-abers", "temperature")


def run_source(
    name: str,
    corpus: cal.Corpus,
    parts: cal.Parts,
    *,
    seed: int = SEED,
    steps: int = STEPS,
    lr: float = LR,
) -> dict[str, Any]:
    """Train one head on ``corpus.features``, fit both calibrators, measure all splits."""

    feature_dim = int(corpus.features.shape[1])
    judge = Judge(feature_dim, seed=20_261_117 + seed)
    began = time.time()
    training = cal.train_judge(judge, corpus, parts, steps=steps, lr=lr)
    fit_seconds = time.time() - began

    probs: dict[str, np.ndarray] = {}
    labels: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for split_name in SPLITS:
            index = torch.as_tensor(getattr(parts, split_name))
            probs[split_name] = judge.probabilities(corpus.features[index]).numpy()
            labels[split_name] = corpus.labels[index].numpy()

    # Fitted on ``cal`` only, in both columns: the calibration set never sees test.
    venn_abers = cal.VennAbersCalibrator().fit(probs["cal"], labels["cal"])
    temperature = cal.TemperatureCalibrator().fit(probs["cal"], labels["cal"])

    measurements: dict[tuple[str, str], cal.Measurement] = {}
    for split_name in SPLITS:
        measurements[(split_name, "uncalibrated")] = cal.measure(
            "uncalibrated", probs[split_name], labels[split_name]
        )
        for calibrator in (venn_abers, temperature):
            calibrated = calibrator.calibrate(probs[split_name])
            measurements[(split_name, calibrator.name)] = cal.measure(
                calibrator.name,
                calibrated.points,
                labels[split_name],
                lows=calibrated.lows,
                highs=calibrated.highs,
            )

    return {
        "name": name,
        "feature_dim": feature_dim,
        "judge": judge,
        "training": training,
        "fit_seconds": fit_seconds,
        "measurements": measurements,
    }


def print_source(source: dict[str, Any], parts: cal.Parts) -> None:
    training = source["training"]
    losses = training.get("losses") or [float("nan")]
    print()
    print(
        f"== {source['name']}: feature_dim={source['feature_dim']}, "
        f"head {source['feature_dim']}->{source['judge'].hidden}->3, "
        f"{training['steps']} full-batch BCE steps, "
        f"loss {losses[0]:.4f} -> {training['final_loss']:.4f} "
        f"({source['fit_seconds']:.1f}s) =="
    )
    print(f"   split {parts.describe()} (identical row indexes for every source)")
    for split_name in SPLITS:
        for calibrator in CALIBRATORS:
            measurement = source["measurements"][(split_name, calibrator)]
            print(f"   {split_name:5s} {measurement.as_line()}")


def print_side_by_side(sources: list[dict[str, Any]]) -> None:
    print()
    print(f"== {' vs '.join(s['name'] for s in sources).upper()} -- ECE (15 bins) and mean "
          f"interval width, same corpus, same splits ==")
    header = (
        f"   {'split':5s} {'features':22s} {'calibrator':13s} {'ECE':>7s} "
        + " ".join(f"{output:>9s}" for output in OUTPUTS)
        + f" {'acc':>7s} {'width':>7s} {'n':>5s}"
    )
    print(header)
    for split_name in SPLITS:
        for source in sources:
            for calibrator in CALIBRATORS:
                m = source["measurements"][(split_name, calibrator)]
                per_output = " ".join(f"{m.ece_per_output[o]:9.4f}" for o in OUTPUTS)
                print(
                    f"   {split_name:5s} {source['name']:22s} {calibrator:13s} "
                    f"{m.ece_mean:7.4f} {per_output} {m.accuracy:7.4f} {m.mean_width:7.4f} {m.n:5d}"
                )
        print()


def print_summary(sources: list[dict[str, Any]], parts: cal.Parts) -> dict[str, Any]:
    """The line the gate quotes: per-calibrator test ECE and width, hash vs real."""

    by_name = {source["name"]: source for source in sources}
    hash_source = by_name.get("hash(32)")
    real_source = by_name.get("real(4096)") or next(
        (s for s in sources if s["name"].startswith("real(")), None
    )
    summary: dict[str, Any] = {"split": parts.describe(), "rows": {}}
    print("== MEASURED -- held-out split, side by side ==")
    for calibrator in ("venn-abers", "temperature"):
        row: dict[str, Any] = {}
        for source in sources:
            m = source["measurements"][("test", calibrator)]
            row[source["name"]] = {
                "ece_mean": m.ece_mean,
                "ece_per_output": dict(m.ece_per_output),
                "mean_interval_width": m.mean_width,
                "accuracy": m.accuracy,
                "n": m.n,
            }
            print(
                f"   test {source['name']:22s} [{calibrator}] ECE={m.ece_mean:.4f} "
                f"width={m.mean_width:.4f} acc={m.accuracy:.4f} n={m.n}"
            )
        if hash_source is not None and real_source is not None:
            h = hash_source["measurements"][("test", calibrator)]
            r = real_source["measurements"][("test", calibrator)]
            row["delta_real_minus_hash"] = {
                "ece_mean": r.ece_mean - h.ece_mean,
                "mean_interval_width": r.mean_width - h.mean_width,
            }
            print(
                f"   delta (real - hash) [{calibrator}] "
                f"ECE {r.ece_mean - h.ece_mean:+.4f}, width {r.mean_width - h.mean_width:+.4f}"
            )
        summary["rows"][calibrator] = row
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", default="http://127.0.0.1:8084",
                        help="the embeddings server (the §2.1 serve line's port)")
    parser.add_argument("--url", default=None,
                        help="base URL override; the client appends /v1/embeddings")
    parser.add_argument("--sources", default="hash,real",
                        help="which feature functions to measure: hash, real (default both)")
    parser.add_argument("--dim", type=int, default=None,
                        help="pin the real feature width (default: the client's 4096)")
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--corpus", default=None, help="corpus path (default: fixtures/judge)")
    parser.add_argument("--json-out", default=None, help="write the measured numbers here")
    args = parser.parse_args(argv)

    wanted = [name.strip() for name in args.sources.split(",") if name.strip()]
    unknown = [name for name in wanted if name not in ("hash", "real")]
    if unknown or not wanted:
        parser.error(f"--sources must be hash and/or real, got {args.sources!r}")

    began = time.time()
    print("aion embed-bench -- hash vs real features, one corpus, one split, one procedure")
    print(f"   corpus : {args.corpus or cal.CORPUS_PATH}")

    corpus_hash = cal.load_corpus(args.corpus)
    # Split ONCE: the two columns are measured on the same integers, not on
    # "the same seed" -- a re-derivation here could drift and read as a difference.
    parts = cal.split(len(corpus_hash), seed=args.seed)
    print(f"   rows   : {len(corpus_hash)}, split {parts.describe()} (seed {args.seed})")

    sources: list[dict[str, Any]] = []
    summary: dict[str, Any] = {}

    if "hash" in wanted:
        print()
        print(f"   embedding {len(corpus_hash)} texts through HashEmbedder({FEATURE_DIM}) ... ", end="", flush=True)
        started = time.time()
        source = run_source(
            f"hash({FEATURE_DIM})", corpus_hash, parts, seed=args.seed, steps=args.steps
        )
        print(f"{time.time() - started:.1f}s (embed + fit)")
        sources.append(source)

    if "real" in wanted:
        embedder = LlamaEmbedder(args.url or args.base, dim=args.dim)
        print()
        print(f"   features: {embedder!r}")
        print(f"   embedding {len(corpus_hash)} texts through the DMN seat ", end="", flush=True)
        started = time.time()
        try:
            corpus_real = cal.load_corpus(args.corpus, embedder=embedder)  # type: ignore[arg-type]
        except EmbedderError as exc:
            print()
            print(f"embed-bench: RED -- the real features are UNAVAILABLE: {exc}", file=sys.stderr)
            print("  (no hash fallback exists in this driver: that would print one column twice)",
                  file=sys.stderr)
            return 2
        elapsed = time.time() - started
        if corpus_real.texts != corpus_hash.texts:
            print()
            print("embed-bench: FAIL -- the two feature sources read different texts", file=sys.stderr)
            return 1
        rows_per_second = len(corpus_real) / elapsed if elapsed > 0 else float("inf")
        print(f"{elapsed:.1f}s ({rows_per_second:.1f} texts/s, batch {embedder.batch})")
        print(
            f"   widths : hash {int(corpus_hash.features.shape[1])}-d vs real "
            f"{int(corpus_real.features.shape[1])}-d (no projection: each head is FIT at its own width)"
        )
        started = time.time()
        source = run_source(
            f"real({corpus_real.features.shape[1]})",
            corpus_real,
            parts,
            seed=args.seed,
            steps=args.steps,
        )
        print(f"   fitted : real head in {time.time() - started:.1f}s")
        sources.append(source)

    for source in sources:
        print_source(source, parts)
    print_side_by_side(sources)
    if len(sources) == 2:
        summary = print_summary(sources, parts)

    # The end-to-end check: every source, every split, every calibrator present and finite.
    failures: list[str] = []
    for source in sources:
        for split_name in SPLITS:
            for calibrator in CALIBRATORS:
                measurement = source["measurements"].get((split_name, calibrator))
                if measurement is None:
                    failures.append(f"{source['name']} {split_name} {calibrator}: missing")
                elif not np.isfinite(measurement.ece_mean):
                    failures.append(f"{source['name']} {split_name} {calibrator}: ECE not finite")
                elif measurement.n <= 0:
                    failures.append(f"{source['name']} {split_name} {calibrator}: no rows")

    if args.json_out:
        payload = {
            "corpus": str(args.corpus or cal.CORPUS_PATH),
            "rows": len(corpus_hash),
            "split": parts.describe(),
            "seed": args.seed,
            "steps": args.steps,
            "sources": [
                {
                    "name": source["name"],
                    "feature_dim": source["feature_dim"],
                    "fit_seconds": source["fit_seconds"],
                    "final_loss": source["training"]["final_loss"],
                    "measurements": [
                        {
                            "split": split_name,
                            "calibrator": calibrator,
                            "ece_mean": source["measurements"][(split_name, calibrator)].ece_mean,
                            "ece_per_output": dict(
                                source["measurements"][(split_name, calibrator)].ece_per_output
                            ),
                            "mean_interval_width": source["measurements"][(split_name, calibrator)].mean_width,
                            "accuracy": source["measurements"][(split_name, calibrator)].accuracy,
                            "n": source["measurements"][(split_name, calibrator)].n,
                        }
                        for split_name in SPLITS
                        for calibrator in CALIBRATORS
                    ],
                }
                for source in sources
            ],
            "summary": summary,
        }
        Path(args.json_out).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"   json   : {args.json_out}")

    print()
    if failures:
        for failure in failures:
            print(f"embed-bench: FAIL -- {failure}", file=sys.stderr)
        return 1
    print(
        f"embed-bench: TABLE PRODUCED -- {len(sources)} feature source(s) x {len(SPLITS)} splits x "
        f"{len(CALIBRATORS)} calibrators, {int(time.time() - began)}s end to end"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
