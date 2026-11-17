#!/usr/bin/env bash
# GATE: aion/scripts/check-cen.sh -- Phase 2 (the CEN translation loop over
# tabled Prolog, with the working-memory invariant enforced).
#
# Step 1 asserts the IMMUTABLE AXIOMATIC CORE is what it claims: no directives,
#   no dynamic declaration (parsed from the file, before anything runs).
# Step 2 runs the CONFORMANCE test: every "@mirrors <LeanName> at <path>:<line>"
#   citation in axiom_core.pl is re-checked against /workspace/dcare with rg
#   (file exists, line exists, line carries the name), the engine is asked
#   whether any core predicate is dynamic or accepts a write, the core's deny
#   table is compared pair-for-pair with the bus's routing guard, and a set of
#   hand-computed semantic smokes is answered.
# Step 3 runs the GOLDEN CORPUS through the real loop
#   (fixtures/prolog_goldens.jsonl, >=200 seeded pairs):
#     * translation coverage  >= 0.90
#     * answer correctness    >= 0.85   (over the rows that translated)
#     * POST-REDUCTION RESIDUE == 0 after EVERY reduction, checked against the
#       engine, with a deliberate leak proving the check has teeth
#     * P99 e2e latency per reduction < 200 ms (first-consult warmup excluded)
# Step 4 runs the unit's pytest suite (translation, working memory, DMN, corpus).
#
# CPU tier only: no network, no LLM endpoint, no container, no model download.
# The CEN is the DETERMINISTIC FAKE this phase; SenseNovaCen is code only and is
# never reached from here. Exit status is nonzero on any failure.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 2

PY="${PYTHON:-python3}"
# The gate spawns a swipl process and a few hundred queries; the soft fd limit is
# 1024 on a busy host.
ulimit -n 16384 2>/dev/null || true
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONHASHSEED=0

command -v swipl >/dev/null 2>&1 || { echo "check-cen: swipl not on PATH" >&2; exit 2; }

start=$(date +%s)

echo "== [1/4] the axiom module: no directives, no dynamic predicate (parsed) =="
"$PY" - "$ROOT/aion/cen/axioms/axiom_core.pl" <<'PYCHECK' || exit $?
import re, sys
path = sys.argv[1]
text = open(path).read()
lines = text.splitlines()
directives = [n for n, line in enumerate(lines, 1) if line.lstrip().startswith(":-")]
dynamic = [n for n, line in enumerate(lines, 1)
           if re.search(r"\bdynamic\b", line) and not line.lstrip().startswith("%")]
print(f"  {len(lines)} lines, {len(directives)} directives, "
      f"{len(dynamic)} dynamic declarations")
if directives or dynamic:
    print(f"  FAIL directives={directives} dynamic={dynamic}", file=sys.stderr)
    sys.exit(1)
print("  [ok] the core carries no directive and declares nothing dynamic")
PYCHECK

echo
echo "== [2/4] conformance: citations, immutability, mirror-vs-bus, semantic smokes =="
"$PY" -m aion.cen.axioms.conformance_test || exit $?

echo
echo "== [3/4] goldens: coverage, correctness, residue == 0 per reduction, latency =="
"$PY" tests/cen/run_goldens.py || exit $?

echo
echo "== [4/4] pytest aion/tests/cen =="
"$PY" -m pytest tests/cen -q -p no:cacheprovider
status=$?

end=$(date +%s)
echo
if [ "$status" -eq 0 ]; then
  echo "GATE cen: PASS ($((end - start))s elapsed)"
else
  echo "GATE cen: FAIL (pytest exit ${status}, $((end - start))s elapsed)" >&2
fi
exit "$status"
