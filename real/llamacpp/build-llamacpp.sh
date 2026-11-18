#!/usr/bin/env bash
# aion/real/llamacpp/build-llamacpp.sh — THE PINNED VULKAN BUILD (what the numbers came from)
#
# Why a source build and not the distribution package, MEASURED on this box:
#   * `pacman -S llama-cpp` (0.9.0) DOES install, but its binaries cannot run:
#     ldd shows libssl.so.4 / libcrypto.so.4 not found, because the repo has moved
#     to openssl 4.1.0 while this container carries 3.6.5. Fixing that means a full
#     pacman -Syu on a shared machine — refused as collateral damage.
#   * the source build links whatever libssl the box has and needs no openssl at
#     all with -DLLAMA_OPENSSL=OFF (the server's HTTPS path is unused here).
# The upside is the one the brief wanted anyway: an exact pin.
#
# PIN: ggml-org/llama.cpp tag v1.0.0 (2026-11-13), tarball
#   sha256 3f5f750e36326aea4d65c7623e7d597a33e395d65f4d76e5e0532171f252532b
#
# DEPENDENCIES the configure step found the hard way (Arch splits all of these out):
#   vulkan-radeon vulkan-tools vulkan-headers spirv-headers shaderc cmake gcc
#   (vulkan-headers and spirv-headers are NOT pulled in by vulkan-radeon: without
#   them the Vulkan backend fails configure with "Could NOT find Vulkan".)
#
# Usage: bash build-llamacpp.sh [--prefix /opt/llama.cpp-v1.0.0] [--jobs 32]
# Exits nonzero on any failure; the last line names the installed binary.
set -uo pipefail

PREFIX=/opt/llama.cpp-v1.0.0
JOBS=$(nproc 2>/dev/null || echo 8)
while [ $# -gt 0 ]; do
  case $1 in
    --prefix) PREFIX=$2; shift 2 ;;
    --jobs)   JOBS=$2;   shift 2 ;;
    *) echo "usage: $0 [--prefix DIR] [--jobs N]" >&2; exit 2 ;;
  esac
done

TAG=v1.0.0
SHA=3f5f750e36326aea4d65c7623e7d597a33e395d65f4d76e5e0532171f252532b
URL=https://github.com/ggml-org/llama.cpp/archive/refs/tags/$TAG.tar.gz
WORK=${WORK:-/tmp}

set -e
mkdir -p "$PREFIX"
if [ ! -s "$PREFIX/llama.cpp-$TAG.tar.gz" ]; then
  echo "== fetching $URL"
  curl -fsSL -o "$PREFIX/llama.cpp-$TAG.tar.gz" "$URL"
fi
echo "== verifying the pin"
echo "$SHA  $PREFIX/llama.cpp-$TAG.tar.gz" | sha256sum -c - || {
  echo "build-llamacpp: tarball does not match the pin — refusing" >&2; exit 4; }

echo "== extracting into $WORK"
cd "$WORK"
rm -rf "llama.cpp-${TAG#v}"
tar xzf "$PREFIX/llama.cpp-$TAG.tar.gz"
cd "llama.cpp-${TAG#v}"

echo "== configuring (Vulkan ON, native CPU, no openssl/curl, no web UI)"
# LLAMA_USE_PREBUILT_UI=OFF matters: with it ON the build downloads the web UI from
# an HF bucket and then fails ITS OWN asset validation (missing workbox bundle),
# which aborts llama-server before it links. The UI is irrelevant to serving.
cmake -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_VULKAN=ON -DGGML_NATIVE=ON \
  -DLLAMA_OPENSSL=OFF -DLLAMA_CURL=OFF \
  -DLLAMA_USE_PREBUILT_UI=OFF

echo "== building with -j$JOBS"
cmake --build build -j"$JOBS" --target llama-server llama-cli llama-mtmd-cli

echo "== installing binaries into $PREFIX/bin"
rm -rf "$PREFIX/bin"
cp -a build/bin "$PREFIX/bin"

echo "== devices"
"$PREFIX/bin/llama-server" --list-devices | grep -E 'Vulkan[0-9]' || {
  echo "build-llamacpp: llama-server sees no Vulkan device — the stack is incomplete" >&2; exit 5; }
echo "build-llamacpp: OK — $PREFIX/bin/llama-server (llama.cpp $TAG, Vulkan)"
