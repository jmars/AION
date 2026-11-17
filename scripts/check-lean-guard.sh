#!/bin/sh
# Aion lane gate — THE INSERTION GUARD (the ONE command this unit is proved by).
#
# What this proves, in order:
#   1. the lake project builds — including the read-only dcare path dependency
#      the Care contracts are pinned to (a change to a pinned dcare statement
#      breaks the build);
#   2. the build carries no `sorry`, and `#print axioms` over every theorem of
#      Guard.lean shows no `sorryAx` and no `Lean.ofReduceBool` (i.e. no
#      native_decide hiding inside a proof);
#   3. the compiled binary is OUR checker (a smoke test with exact expected
#      lines — MEASURED failure this catches: a namespaced `main` links against
#      the toolchain's LeanExport library and the exe runs `leanexport`);
#   4. every clean fixture is ACCEPTED and every mutating fixture REJECTED,
#      through one persistent process (the same path the shen-scheme hook uses),
#      with the confusion matrix printed;
#   5. the host bridge's own tests pass (fixture corpus completeness, one-line
#      protocol encoding, fail-closed on a missing binary).
#
# Transport failures are verdicts: exit 0 means every step passed, anything else
# is a red. Usage (from the repo root): bash aion/scripts/check-lean-guard.sh
set -eu

LANE=$(cd "$(dirname "$0")/.." && pwd)   # .../aion
cd "$LANE"

export PATH="$HOME/.elan/bin:$PATH"
ulimit -n 16384 2>/dev/null || true

BIN="$LANE/lean/.lake/build/bin/guard-check"
TMP=$(mktemp -d /tmp/aion-guard-gate-XXXXXX)
trap 'rm -rf "$TMP"' EXIT

fail() {
  echo "FAIL: $*" >&2
  exit 1
}

# ---------------------------------------------------------------- 1. build
echo '=== 1/5 lake build (aion/lean; dcare is a read-only path dependency) ==='
if ! (cd "$LANE/lean" && lake build) > "$TMP/build.log" 2>&1; then
  cat "$TMP/build.log"
  fail 'lake build'
fi
cat "$TMP/build.log"
if rg -n "declaration uses 'sorry'" "$TMP/build.log"; then
  fail "a declaration uses 'sorry'"
fi
[ -x "$BIN" ] || fail "guard-check was not produced at $BIN"

# ------------------------------------------------------- 2. sorry / axioms
echo '=== 2/5 sorry / axiom audit (no sorryAx, no native_decide) ==='
cat > "$TMP/Audit.lean" <<'LEAN'
import Aion.Guard
#print axioms Aion.whitelist_banned_disjoint
#print axioms Aion.feed_whitelisted
#print axioms Aion.checkDef_accept_iff
#print axioms Aion.check_passed
#print axioms Aion.accept_implies_knowerLinear
#print axioms Aion.accept_implies_feedOnEveryReturn
#print axioms Aion.accept_implies_noBannedRef
#print axioms Aion.accept_implies_noIllegalPrim
#print axioms Aion.accept_implies_noDupParam
#print axioms Aion.accept_implies_nameNotBanned
#print axioms Aion.bannedRef_none_refs
#print axioms Aion.illegalPrim_none
#print axioms Aion.care_violation_is_a_guarded_violation
#print axioms Aion.occurs_one_ne_zero
#print axioms Aion.occurs_one_not_cloned
#print axioms Aion.paramFails_none
#print axioms Aion.knowerLinear_param_used_once
#print axioms Aion.knower_conserved
#print axioms Aion.firstUnfed_none
#print axioms Aion.feedOnEveryReturn_path_fed
#print axioms Aion.dcare_knower_is_not_linear
#print axioms Aion.bridge_no_vanishing_restricted
#print axioms Aion.bridge_single_linear_use
#print axioms Aion.bridge_no_weakening_content
#print axioms Aion.bridge_no_contraction_content
#print axioms Aion.bridge_no_contraction_restricted
#print axioms Aion.bridge_armedSetup_shape
LEAN
if ! (cd "$LANE/lean" && lake env lean "$TMP/Audit.lean") > "$TMP/axioms.txt" 2>&1; then
  cat "$TMP/axioms.txt"
  fail 'the axiom audit did not elaborate'
fi
cat "$TMP/axioms.txt"
if rg -n 'sorryAx' "$TMP/axioms.txt"; then
  fail 'sorryAx in the guard'
fi
if rg -n 'Lean.ofReduceBool|Lean.trustCompiler' "$TMP/axioms.txt"; then
  fail 'native_decide (Lean.ofReduceBool) inside a guard proof'
fi
grep -q 'does not depend on any axioms' "$TMP/axioms.txt" \
  || fail 'the axiom audit printed no theorem lines (audit file wrong)'

# -------------------------------------------------- 3. binary smoke (identity)
echo '=== 3/5 binary smoke test (the exe is our checker, not a toolchain library) ==='
cat > "$TMP/smoke.in" <<'JSONL'
{"k":"defun","name":"relay-once","fn":{"k":"lam","params":[{"name":"K","tag":"knower"}],"ret":"knower","body":{"k":"prim","p":"feed","args":[{"k":"var","name":"K"}]}}}
{"k":"defun","name":"evil-set","fn":{"k":"lam","params":[],"ret":"plain","body":{"k":"prim","p":"set","args":[{"k":"lit","lit":{"t":"symbol","v":"x"}},{"k":"lit","lit":{"t":"int","v":1}}]}}}
JSONL
cat > "$TMP/smoke.expect" <<'JSONL'
{"accept":true,"reason":"ok"}
{"accept":false,"reason":"banned-primitive:set"}
JSONL
"$BIN" < "$TMP/smoke.in" > "$TMP/smoke.got" || fail "guard-check exited nonzero on well-formed units"
if ! python3 - "$TMP/smoke.expect" "$TMP/smoke.got" <<'PYS'
import sys
want = open(sys.argv[1], "rb").read()
got = open(sys.argv[2], "rb").read()
if want != got:
    print("expected:\n" + want.decode("utf-8", "replace"), file=sys.stderr)
    print("got:\n" + got.decode("utf-8", "replace"), file=sys.stderr)
    sys.exit(1)
PYS
then
  fail 'the binary is not answering with the guard verdicts'
fi
set +e
printf 'this is not json\n' | "$BIN" > "$TMP/proto.got" 2>/dev/null
RC=$?
set -e
[ "$RC" -eq 2 ] || fail "protocol error exit code was $RC, expected 2"
grep -q '"accept":false' "$TMP/proto.got" || fail 'no verdict line on a protocol error'
grep -q 'protocol:' "$TMP/proto.got" || fail 'protocol error verdict lacks the protocol: prefix'

# ------------------------------------------------------------- 4. fixtures
echo '=== 4/5 fixtures through the persistent bridge (confusion matrix) ==='
python3 "$LANE/tests/lean_guard/run_fixtures.py" || fail 'a fixture got the wrong verdict'

# --------------------------------------------------------------- 5. bridge
echo '=== 5/5 host bridge tests ==='
(cd "$LANE" && python3 tests/lean_guard/test_bridge.py -v) || fail 'bridge tests'

echo 'PASS: lean insertion guard — build, axioms, binary identity, fixtures, bridge'
