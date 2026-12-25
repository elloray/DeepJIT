#!/bin/sh
# No model files are required for host and tensor checks. Optionally supply
# an executable add-graph author for cold and fresh-process cache checks.
set -eu
if [ "$#" -gt 1 ]; then echo "usage: $0 [AUTHOR]" >&2; exit 2; fi
root=$(CDPATH= cd -- "$(dirname "$0")/../.." && pwd -P)
out=$(mktemp -d "${TMPDIR:-/tmp}/deepjit-coreai.XXXXXXXX")
trap 'rm -rf "$out"' EXIT
export TEST_JIT_CACHE_DIR="$out/a:$out/b" TEST_JIT_DRY_RUN=0 DJ_DISABLE_CACHE_FALLBACK=0
export COREAI_JIT_CACHE_DIR="$out/assets" COREAI_JIT_DRY_RUN=0
os=$(uname -s)
lib=
if [ "$os" = Linux ]; then lib=-ldl; fi
"${CXX:-c++}" -std=c++20 -pthread -I"$root/include" "$root/tests/test_runtime.cpp" -o "$out/runtime" $lib
"$out/runtime" "$out"
echo "Shared runtime OK"
if [ "$os" != Darwin ] || [ "$(uname -m)" != arm64 ]; then
    echo "Skipping Core AI device tests (require Apple silicon and macOS 27)"
    exit 0
fi
"$root/csrc/coreai/build.sh" "$out"
for name in standalone cache; do
    "${CXX:-clang++}" -std=c++20 -O2 -DDJ_DISABLE_GIL=1 -mmacosx-version-min=27.0 \
        -I"$root/include" -I"$out" "$root/tests/test_coreai_proj/$name.cpp" \
        -L"$out" -ldeep_jit_coreai -Wl,-rpath,@loader_path -o "$out/$name"
done
"$out/standalone"
DJ_DISABLE_CACHE_FALLBACK=1 "$out/cache" --check-miss
if [ "$#" -eq 1 ]; then
    COREAI_JIT_DEVICE=gpu "$out/cache" "$1"
    COREAI_JIT_DEVICE=ane "$out/cache"
    COREAI_JIT_DEVICE=auto "$out/cache"
fi
