#!/bin/sh
# Build the native bridge and its matching C header in one invocation.
set -eu
root=$(CDPATH= cd -- "$(dirname "$0")/../.." && pwd -P)
# Accept --native from existing native builds.
if [ "${1:-}" = --native ]; then shift; fi
if [ "$#" -gt 1 ] || { [ "$#" -gt 0 ] && [ "${1#-}" != "$1" ]; }; then
    echo "usage: $0 [--native] [OUTPUT]" >&2
    exit 2
fi
out=${1:-"$root/build/coreai"}
mkdir -p "$out"
"${SWIFTC:-swiftc}" -swift-version 6 -parse-as-library -O -target arm64-apple-macos27.0 \
    -module-name DeepJITCoreAI -emit-library -emit-clang-header-path "$out/deep_jit_coreai.h" \
    -Xlinker -install_name -Xlinker @rpath/libdeep_jit_coreai.dylib \
    "$root"/csrc/coreai/*.swift -o "$out/libdeep_jit_coreai.dylib"
