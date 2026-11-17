#!/bin/sh
# Aion lane gate — THE LIVE INSERTION GUARD (the ONE command this unit is proved by).
#
# What this proves, in order:
#   1. BOOTSTRAP-ONCE. The pinned shen-scheme source is materialized from its
#      tarball, the committed patch series (aion/aion/shenhost/patches/) applies, and
#      the fork builds with upstream's own Makefile on the Chez version upstream
#      NAMES (10.3.0, not this brief's 10.4.1 — see fork_notes.md §PINS and the
#      substitution's reason). FIRST RUN: ~6-12 min on this box (Chez compiles
#      from source); every later run is incremental and needs NO network, because
#      the tarball, the Chez build and the fork binary are all cached in
#      aion/.external (gitignored). The stamp carries a hash of the patch series,
#      so changing a patch re-bootstraps instead of silently testing an old tree.
#   2. T1-T8 against the BUILT FORK (aion/tests/shen/run_live.py): Shen boots with
#      the patch applied; a banned primitive is refused AT DEFUN TIME by the live
#      hook with the guard's reason; a clean agent defun installs and runs through
#      the host bridge; host primitives are absent from the agent namespace; the
#      committed klambda corpus gets the same verdicts through the live host as
#      through the gate that owns it (confusion matrix printed); the two
#      namespaces coexist after a refusal; and a NON-defun form through the door
#      is refused AT THE SEAM instead of being host-evaluated (T7: the host global
#      stays unbound and no port is opened, with the host's own `open` as the
#      control that the descriptor probe can see one; T8: no host value comes
#      back) — the fail-open hole review 191 measured, kept shut by tests that
#      would see it reopen.
#   3. The fork's primitive table equals Aion/Guard.lean's `whitelist` (a checked
#      copy, checked — aion/tests/shen/check_whitelist.py).
#
# The validator is NOT built here: it is the Lean `guard-check` binary, proved by
# aion/scripts/check-lean-guard.sh. This gate refuses to run without it.
#
# Usage (from the repo root): bash aion/scripts/check-shen.sh
#   AION_SHEN_EXTERNAL=<dir>   cache/bootstrap directory (default aion/.external)
set -eu

LANE=$(cd "$(dirname "$0")/.." && pwd)   # .../aion
REPO=$(cd "$LANE/.." && pwd)
EXTERNAL=${AION_SHEN_EXTERNAL:-$LANE/.external}
SHEN_SHA=c9ed732c3751f1c2232d78c85bc6a206bfe17442
SHEN_SHA12=c9ed732
CHEZ_VERSION=10.3.0
SRC=$EXTERNAL/tizoc-shen-scheme-$SHEN_SHA12
TARBALL=$EXTERNAL/shen-scheme-$SHEN_SHA.tar.gz
PATCHES=$LANE/aion/shenhost/patches
EXE=$SRC/_build/bin/shen-scheme
LIBDIR=$SRC/_build/lib/shen-scheme
GUARD=$LANE/lean/.lake/build/bin/guard-check

ulimit -n 16384 2>/dev/null || true

fail() {
  echo "FAIL: $*" >&2
  exit 1
}

[ -d "$PATCHES" ] || fail "the patch series is missing: $PATCHES"
[ -x "$GUARD" ] || fail "the Lean validator is not built: $GUARD (run aion/scripts/check-lean-guard.sh)"

PATCH_HASH=$(cat "$PATCHES"/*.patch | cksum | tr ' ' '-')
STAMP=$EXTERNAL/.built-shen-scheme-$SHEN_SHA12-chez$CHEZ_VERSION-$PATCH_HASH

# ---------------------------------------------------------------- 1. bootstrap
if [ -x "$EXE" ] && [ -f "$STAMP" ]; then
  echo "=== 1/3 bootstrap: cached ($SRC, Chez $CHEZ_VERSION, patches $PATCH_HASH) ==="
else
  echo "=== 1/3 bootstrap: pinned shen-scheme @$SHEN_SHA12 on Chez $CHEZ_VERSION ==="
  echo "    (first run builds Chez from source: 5-12 min on this box; later runs are incremental)"
  mkdir -p "$EXTERNAL"
  if [ ! -f "$TARBALL" ]; then
    echo "--- fetching the pinned tarball"
    curl -fsSL --retry 3 -o "$TARBALL" \
      "https://api.github.com/repos/tizoc/shen-scheme/tarball/$SHEN_SHA" \
      || fail "could not fetch the pinned shen-scheme tarball"
  fi
  echo "--- (re)materializing $SRC from $TARBALL"
  # The packaging directory's name is a GitHub detail (the short sha, today), not
  # our pin: extract into a scratch dir, find what actually came out, and move it
  # to the path the rest of this script uses rather than assuming the name.
  scratch=$EXTERNAL/.extract.$$
  rm -rf "$scratch" && mkdir -p "$scratch"
  tar xzf "$TARBALL" -C "$scratch" || { rm -rf "$scratch"; fail "could not extract $TARBALL"; }
  extracted=""
  for candidate in "$scratch"/*/; do
    [ -d "$candidate" ] || continue
    if [ -n "$extracted" ]; then
      rm -rf "$scratch"
      fail "the tarball extracted more than one top-level directory: $extracted and $candidate"
    fi
    extracted=${candidate%/}
  done
  if [ -z "$extracted" ]; then
    rm -rf "$scratch"
    fail "the tarball extracted no top-level directory"
  fi
  rm -rf "$SRC"
  mv "$extracted" "$SRC" || { rm -rf "$scratch"; fail "could not move $extracted to $SRC"; }
  rm -rf "$scratch"
  [ -d "$SRC" ] || fail "the tarball did not materialize to $SRC (pinned sha changed?)"
  [ -f "$SRC/Makefile" ] || fail "$SRC has no Makefile: not a shen-scheme checkout"

  echo "--- applying the patch series"
  for patch_file in "$PATCHES"/*.patch; do
    name=$(basename "$patch_file")
    printf '    %-38s ' "$name"
    if patch -p1 --batch --forward --silent -d "$SRC" < "$patch_file" >/dev/null 2>&1; then
      echo "applied"
    elif patch -p1 --batch --reverse --dry-run --silent -d "$SRC" < "$patch_file" >/dev/null 2>&1; then
      echo "already applied"
    else
      echo "FAILED"
      patch -p1 --dry-run -d "$SRC" < "$patch_file" || true
      fail "$name does not apply to the pinned tree"
    fi
  done

  echo "--- building the fork (upstream's own recipe: fetch-kernel, fetch-prebuilt,"
  echo "    precompile-with-prebuilt, make; Chez $CHEZ_VERSION comes from the Makefile's"
  echo "    pinned checksum)"
  ( cd "$SRC" && make fetch-kernel fetch-prebuilt precompile-with-prebuilt && make ) \
    > "$EXTERNAL/build-fork.log" 2>&1 \
    || { tail -40 "$EXTERNAL/build-fork.log" >&2; fail "the fork build failed (log: $EXTERNAL/build-fork.log)"; }
  [ -x "$EXE" ] || fail "the build produced no $EXE"
  touch "$STAMP"
  echo "--- built: $EXE"
fi

[ -d "$LIBDIR" ] || fail "the fork's runtime library is missing: $LIBDIR"
[ -x "$GUARD" ] || fail "the Lean validator disappeared: $GUARD"

# ------------------------------------------------------- 2. T1-T8 live tests
echo '=== 2/3 T1-T8 through the live fork (one persistent child) ==='
AION_SHEN_FORK=$SRC AION_SHEN_EXE=$EXE AION_SHEN_LIBDIR=$LIBDIR AION_GUARD_BIN=$GUARD \
  python3 "$LANE/tests/shen/run_live.py" || fail "T1-T8"

# --------------------------------------- 3. the table is a CHECKED copy of the whitelist
echo '=== 3/3 the fork'"'"'s primitive table vs Aion/Guard.lean'"'"'s whitelist ==='
AION_SHEN_FORK=$SRC AION_SHEN_EXE=$EXE AION_SHEN_LIBDIR=$LIBDIR AION_GUARD_BIN=$GUARD \
  python3 "$LANE/tests/shen/check_whitelist.py" || fail "the primitive table drifted from the Lean whitelist"

echo "PASS: live insertion guard — bootstrap, T1-T8, whitelist cross-check"
