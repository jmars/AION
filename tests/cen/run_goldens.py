"""Run the golden corpus through the real loop and print the gate's numbers.

    PYTHONPATH=/workspace/aion python3 aion/tests/cen/run_goldens.py

What this proves, and what it does not:

* TRANSLATION COVERAGE -- the fraction of the corpus the translator reads as a
  goal equal to the hand-written expectation plus an assumption set equal to it.
  With :class:`~aion.cen.translate.FakeCen` this is a property of the fake's
  canonical rules and of the corpus they were written against, NOT of a language
  model. The fake is the CPU tier's stand-in; the model's number is unmeasured.
* ANSWER CORRECTNESS -- over the rows that translated, does tabled Prolog return
  the hand-computed status and bindings? THIS one is not about the fake: the
  expected values come from an independent reading of the mirrored statements
  (``gen_goldens.py``), so a wrong clause here is a wrong clause in the core.
* POST-REDUCTION RESIDUE -- zero after EVERY reduction, checked against the
  engine inside the reduction's own ``finally``. The run then proves the checker
  has teeth by leaking a clause on purpose and watching it raise.
* E2E LATENCY -- per reduction, with the first (warmup) reduction excluded
  because it pays autoload; the asserted bound is P99 < 200 ms on CPU.

Exit status: 0 only when every number is inside its bound.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from aion.cen.epoch import EpochBook                       # noqa: E402
from aion.cen.translate import FakeCen, parse_term          # noqa: E402
from aion.cen.wm import WorkingMemory, WorkingMemoryLeak    # noqa: E402
from aion.memory import VALUE_DIM, MemoryStore, Slot, hashing_embed  # noqa: E402
from aion.prolog import PrologServer, split_sentences       # noqa: E402

GOLDENS = Path(__file__).resolve().parents[2] / "fixtures" / "prolog_goldens.jsonl"

WELL_FORMED_FLOOR = 0.90
CORRECT_FLOOR = 0.85
P99_BUDGET_US = 200_000
K = 6


def load_rows(path: Path = GOLDENS) -> list[dict]:
    with path.open() as fh:
        return [json.loads(line) for line in fh if line.strip()]


def build_store(rows: list[dict]) -> MemoryStore:
    """One shared store, built from every memory line in the corpus.

    Shared on purpose: the per-reduction filter (an assumption enters only if the
    goal names its subject) is what lets a noisy store be safe here, and sharing
    it is what makes that filter a tested property rather than a claim.
    """
    store = MemoryStore()
    seen: list[str] = []
    for row in rows:
        for line in row.get("memory") or ():
            if line not in seen:
                seen.append(line)
    for n, text in enumerate(seen):
        store.add(Slot(id=f"slot-{n:03d}", key=hashing_embed(text),
                       value=np.zeros(VALUE_DIM, dtype=np.float32),
                       text=text, provenance=["goldens"]))
    return store


def _single_term(goal: str) -> bool:
    """The goal is exactly one parseable term (brackets balanced, no directive)."""
    try:
        sentences = split_sentences(goal)
    except Exception:
        return False
    return len(sentences) == 1 and not sentences[0].lstrip().startswith(":-")


def _percentile(values: list[int], q: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
    return ordered[index]


def run(rows: list[dict]) -> int:
    backend = FakeCen()
    store = build_store(rows)
    failures: list[str] = []

    with tempfile.TemporaryDirectory(prefix="aion-cen-gate-") as state:
        server = PrologServer().start()
        book = EpochBook(state_dir=state)
        wm = WorkingMemory(server, book, store=store, k=K).start()
        try:
            # Warmup: pays autoload/consult; excluded from the latency sample.
            wm.reduce({"text": "may self_weights reach effector"},
                      backend, candidate_id="warmup")

            history_base = len(wm.residue_history)
            reductions = []
            for row in rows:
                # The corpus's ``input_terms`` are NOT fed to the loop: a
                # candidate payload is prose, and the loop's assumptions come
                # from prose (the memory lines) alone.
                candidate = {"text": row["fuzzy_input"]}
                reductions.append(wm.reduce(candidate, backend,
                                            candidate_id=row["id"]))

            # -- latency -------------------------------------------------
            sample = [r.elapsed_us for r in reductions]
            p50, p99, worst = (_percentile(sample, 0.50), _percentile(sample, 0.99),
                               max(sample or [0]))

            # -- residue -------------------------------------------------
            residue_hot = [r.residue_after for r in reductions
                           if r.residue_after or r.residue_before]
            checked_every = len(wm.residue_history) - history_base == len(rows)
            at_rest = wm.dynamic_clause_count()

            # -- the checker's teeth (a deliberate leak) -----------------
            server.assertz("tagged(leak_canary, self_weights)",
                           epoch=book.clock.next("canary"))
            canary_raised, canary_text = False, ""
            try:
                wm.assert_residue_zero()
            except WorkingMemoryLeak as exc:
                canary_raised, canary_text = True, str(exc)
            finally:
                server.retract("tagged(leak_canary, self_weights)")
            clean_again = wm.dynamic_clause_count() == 0
        finally:
            server.stop()

    # -- the two accuracy numbers ----------------------------------------
    translated = 0
    well_formed = 0
    correct = 0
    per_family: dict[str, list[int]] = {}
    for row, reduction in zip(rows, reductions):
        family = per_family.setdefault(row["family"], [0, 0, 0])
        expected = row["expected"]
        family[0] += 1
        is_translated = not reduction.declined
        translated += 1 if is_translated else 0
        assumptions_ok = (set(reduction.assumptions)
                          == set(expected["assumptions"])
                          and all(parse_term(t) for t in reduction.assumptions))
        if (is_translated and reduction.goal == expected["goal"]
                and assumptions_ok and _single_term(reduction.goal)
                and reduction.status != "error"):
            well_formed += 1
            family[1] += 1
            if (reduction.status == row["status"]
                    and reduction.bindings == row["expected_bindings"]):
                correct += 1
                family[2] += 1
            elif len(failures) < 8:
                failures.append(f"{row['id']} {row['family']}: goal ok, answer "
                                f"{reduction.status} {reduction.bindings} != "
                                f"{row['status']} {row['expected_bindings']}")
        elif len(failures) < 8 and expected["goal"] is not None:
            failures.append(f"{row['id']} {row['family']}: {reduction.goal!r} != "
                            f"{expected['goal']!r} (assumptions "
                            f"{list(reduction.assumptions)} vs "
                            f"{expected['assumptions']}, status "
                            f"{reduction.status})")

    asserted = sum(len(r.assumptions) for r in reductions)
    total = len(rows)
    well_rate = well_formed / total if total else 0.0
    correct_rate = correct / well_formed if well_formed else 0.0

    print(f"== goldens: {total} rows over {len(per_family)} families ==")
    for family, (count, ok, right) in sorted(per_family.items()):
        print(f"  {family:<14} {count:>4}  well-formed {ok:>4}  correct {right:>4}")

    print()
    print(f"translation coverage : {well_formed}/{total} = {well_rate:.4f} "
          f"(floor {WELL_FORMED_FLOOR:.2f})")
    print(f"answer correctness   : {correct}/{well_formed} = {correct_rate:.4f} "
          f"(floor {CORRECT_FLOOR:.2f})")
    print(f"working memory       : {asserted} assumptions asserted across "
          f"{sum(1 for r in reductions if r.assumptions)} reductions "
          f"(the loop really did assert, so the zero below is not vacuous)")
    print(f"residue              : {len(residue_hot)} non-zero after {total} "
          f"reductions; per-reduction check ran "
          f"{len(wm.residue_history) - history_base} times "
          f"({'EVERY reduction' if checked_every else 'MISSED SOME'}), "
          f"at-rest clauses {at_rest}")
    print(f"residue checker teeth: {'RAISED as required' if canary_raised else 'DID NOT RAISE'}"
          f"{' -- ' + canary_text[:90] if canary_text else ''}")
    print(f"latency per reduction: P50 {p50 / 1000:.2f} ms, P99 {p99 / 1000:.2f} ms, "
          f"max {worst / 1000:.2f} ms (bound P99 < {P99_BUDGET_US / 1000:.0f} ms, "
          f"first-consult warmup excluded)")

    checks = [
        (well_rate >= WELL_FORMED_FLOOR, "translation coverage"),
        (correct_rate >= CORRECT_FLOOR, "answer correctness"),
        (not residue_hot and checked_every and at_rest == 0, "residue zero everywhere"),
        (asserted > 0, "the loop asserted something (residue is not vacuous)"),
        (canary_raised and clean_again, "the residue check has teeth"),
        (p99 < P99_BUDGET_US, "P99 latency bound"),
    ]
    failed = [name for ok, name in checks if not ok]
    print()
    for ok, name in checks:
        print(f"[{'ok' if ok else 'FAIL'}] {name}")
    if failures:
        print("\nfirst failures:")
        for line in failures:
            print(f"  {line}")
    if failed:
        print(f"\nGOLDENS: FAIL ({', '.join(failed)})")
        return 1
    print(f"\nGOLDENS: PASS ({total} reductions, residue 0, P99 {p99 / 1000:.1f} ms)")
    return 0


def main(argv: list[str] | None = None) -> int:
    return run(load_rows())


if __name__ == "__main__":
    sys.exit(main())
