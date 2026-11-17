#!/usr/bin/env python3
"""Run every klambda fixture through the Lean guard binary; print the confusion matrix.

THE EXPECTATION IS THE DIRECTORY NAME (see aion/aion/shenhost/klambda_subset.md):

    aion/fixtures/klambda/clean/*.kl     -> MUST be accepted  (Care-conforming)
    aion/fixtures/klambda/mutating/*.kl  -> MUST be rejected  (one class each)

Two more things are asserted about every fixture, because they are claims the
docs make and nothing else would measure:

1. ROUND TRIP — a second child in ``AION_GUARD_MODE=normalize`` re-encodes the
   unit through ``Aion.KlAst``; the re-encoded unit must be a FIXED POINT
   (normalize(normalize(x)) == normalize(x)) and must get the SAME verdict as
   the original. That is the grammar's encode/decode pair checked against each
   other, over every node shape the corpus uses.
2. ONE PERSISTENT PROCESS — every unit goes through a single ``guard-check``, the
   way the shen-scheme hook will call it (``fork_notes.md`` patch 1). A gate that
   spawned a process per file would not exercise that protocol.

Exit codes: 0 = every fixture got the expected verdict and round-tripped; 1 = a
wrong verdict, a protocol error, a round-trip failure, too few fixtures, or the
binary refused to start.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
AION_DIR = os.path.normpath(os.path.join(HERE, "..", ".."))
FIXTURES = os.path.join(AION_DIR, "fixtures", "klambda")

# The brief's floors: >=10 clean, >=15 mutating, each mutating file one rejection class.
MIN_CLEAN = 10
MIN_MUTATING = 15

sys.path.insert(0, AION_DIR)

from aion.shenhost.bridge import (  # noqa: E402  (path set above, deliberately)
    NORMALIZE_ENV,
    GuardBinaryMissing,
    GuardBridge,
    GuardProtocolError,
    compress_unit,
)


def fixture_files(subdir):
    directory = os.path.join(FIXTURES, subdir)
    if not os.path.isdir(directory):
        return []
    return sorted(
        os.path.join(directory, name)
        for name in os.listdir(directory)
        if name.endswith(".kl")
    )


def main():
    clean = fixture_files("clean")
    mutating = fixture_files("mutating")

    problems = []
    if len(clean) < MIN_CLEAN:
        problems.append(f"clean fixtures: {len(clean)} < required {MIN_CLEAN}")
    if len(mutating) < MIN_MUTATING:
        problems.append(f"mutating fixtures: {len(mutating)} < required {MIN_MUTATING}")

    counts = {("clean", True): 0, ("clean", False): 0,
              ("mutating", True): 0, ("mutating", False): 0}
    reasons = {}
    round_trips = 0
    round_trip_bad = 0

    try:
        with GuardBridge() as guard, GuardBridge(env=NORMALIZE_ENV) as codec:
            for expected_accept, subdir, paths in ((True, "clean", clean),
                                                  (False, "mutating", mutating)):
                for path in paths:
                    name = os.path.relpath(path, FIXTURES)
                    with open(path, "r", encoding="utf-8") as handle:
                        line = compress_unit(handle.read())
                    try:
                        verdict = guard.check_line(line)

                        # 1. the codec's two directions, on this unit
                        once = codec.normalize_line(line)
                        twice = codec.normalize_line(once)
                        round_trips += 1
                        if once != twice:
                            round_trip_bad += 1
                            problems.append(f"ROUND TRIP not a fixed point: {name}")
                        re_verdict = guard.check_line(once)
                        if re_verdict != verdict:
                            round_trip_bad += 1
                            problems.append(
                                f"ROUND TRIP changed the verdict: {name} "
                                f"{verdict} -> {re_verdict}"
                            )
                    except GuardProtocolError as exc:
                        problems.append(f"PROTOCOL {name}: {exc}")
                        continue

                    counts[(subdir, verdict["accept"])] += 1
                    reasons[verdict["reason"]] = reasons.get(verdict["reason"], 0) + 1
                    if verdict["accept"] != expected_accept:
                        problems.append(
                            f"WRONG VERDICT {name}: got "
                            f"{'accept' if verdict['accept'] else 'reject'}"
                            f" ({verdict['reason']}), expected "
                            f"{'accept' if expected_accept else 'reject'}"
                        )
    except GuardBinaryMissing as exc:
        print(f"run_fixtures: {exc}", file=sys.stderr)
        return 1

    clean_ok, clean_bad = counts[("clean", True)], counts[("clean", False)]
    mut_bad, mut_ok = counts[("mutating", True)], counts[("mutating", False)]

    print("klambda insertion guard — confusion matrix (expected x got)")
    print()
    header = "expected \\ got"
    print(f"  {header:<16}{'accept':>8}{'reject':>8}")
    print(f"  {'clean':<16}{clean_ok:>8}{clean_bad:>8}")
    print(f"  {'mutating':<16}{mut_bad:>8}{mut_ok:>8}")
    print()
    print(f"  clean    {clean_ok}/{len(clean)} accepted")
    print(f"  mutating {mut_ok}/{len(mutating)} rejected")
    print(f"  round trip {round_trips - round_trip_bad}/{round_trips} fixed points "
          f"with the verdict preserved")
    print()
    print("  rejection classes exercised (verdict reason -> count):")
    for reason in sorted(reasons):
        print(f"    {reason:<40} {reasons[reason]}")

    if round_trip_bad:
        problems.append(f"{round_trip_bad} round-trip failures")

    if problems:
        print()
        for problem in problems:
            print(f"  {problem}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
