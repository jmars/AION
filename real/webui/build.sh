#!/usr/bin/env bash
# aion/real/webui/build.sh — vendor the pinned browser assets (once) and compile
# the Elm client into static/elm.js.
#
# Two rules, both from the frozen schema node (handoff-aion-webui-ctx obs 3):
#
#   1. THE THREE ASSETS ARE PINNED BY SHA256. They are fetched only when the file
#      is absent or does not match its pin, and the fetched bytes are checked
#      BEFORE they land, so a corrupted download fails the build instead of
#      shipping. Once fetched they are committed (static/lib/), and every later
#      build is offline: no network, no npm, no CDN at run time.
#
#   2. ELM IS THE COMPILER THE ORCHESTRATOR PROVISIONED (0.19.1 at
#      /usr/local/bin/elm). `elm init` is NOT used: elm.json is committed, so the
#      build is deterministic and does not prompt (a bare `elm init` under a pipe
#      writes nothing — it asks a question).
#
# Usage: bash real/webui/build.sh   (from aion/, or from anywhere)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LIB="$HERE/static/lib"
STATIC="$HERE/static"

ELM="${ELM:-}"
if [ -z "$ELM" ]; then
  if [ -x /usr/local/bin/elm ]; then
    ELM=/usr/local/bin/elm
  else
    ELM="$(command -v elm || true)"
  fi
fi
if [ -z "$ELM" ] || [ ! -x "$ELM" ]; then
  echo "build.sh: no elm binary (looked at \$ELM, /usr/local/bin/elm, PATH)" >&2
  exit 2
fi

vendor() {
  local url="$1" out="$2" want="$3" name
  name="$(basename "$out")"
  mkdir -p "$LIB"
  if [ -f "$out" ] && [ "$(sha256sum "$out" | cut -d' ' -f1)" = "$want" ]; then
    echo "  vendored  $name  (pin ok, offline)"
    return 0
  fi
  echo "  fetching  $name"
  curl -fsSL --max-time 60 -o "$out.tmp" "$url"
  local got
  got="$(sha256sum "$out.tmp" | cut -d' ' -f1)"
  if [ "$got" != "$want" ]; then
    rm -f "$out.tmp"
    echo "build.sh: sha256 MISMATCH for $url" >&2
    echo "          want $want" >&2
    echo "          got  $got" >&2
    exit 1
  fi
  mv "$out.tmp" "$out"
  echo "  vendored  $name  (fetched + verified)"
}

echo "== [1/3] the pinned assets =="
vendor "https://cdn.jsdelivr.net/npm/@xterm/xterm@5.5.0/lib/xterm.js" \
       "$LIB/xterm.js" \
       "1f991ac3b4b283ebf96e60ae23a00a52765dd3a2e46fa6fdda9f1aab032f7495"
vendor "https://cdn.jsdelivr.net/npm/@xterm/xterm@5.5.0/css/xterm.css" \
       "$LIB/xterm.css" \
       "ba8e6985669488981ccf40c0cefe3aba80722cb6c92de7ad628b0bd717faf2b6"
vendor "https://cdn.jsdelivr.net/npm/@xterm/addon-fit@0.10.0/lib/addon-fit.js" \
       "$LIB/addon-fit.js" \
       "bdaefa370b1bfc42ee88d46fe6072400902a4d4b2d45cd93438dda9b23c97089"

echo "== [2/3] the Elm client =="
cd "$HERE/elm"
"$ELM" make src/Main.elm --output="$STATIC/elm.js" --optimize
if [ ! -s "$STATIC/elm.js" ]; then
  echo "build.sh: elm make produced no static/elm.js" >&2
  exit 1
fi

echo "== [3/3] the page =="
for asset in index.html elm.js lib/xterm.js lib/xterm.css lib/addon-fit.js; do
  if [ ! -s "$STATIC/$asset" ]; then
    echo "build.sh: static/$asset is missing or empty" >&2
    exit 1
  fi
done

echo "built: static/elm.js ($(wc -c < "$STATIC/elm.js") bytes), 3 pinned assets, index.html"
