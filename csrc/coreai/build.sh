#!/bin/sh
# Build the Python-hosted backend independently of CUDA, Ascend and PyTorch.
set -eu
root=$(CDPATH= cd -- "$(dirname "$0")/../.." && pwd -P)
with_cache=0
if [ "${1:-}" = "--with-ane-cache" ]; then
    with_cache=1
    shift
fi
out=${1:-"$root/build/coreai"}
if [ "$#" -gt 1 ] || [ "${out#-}" != "$out" ]; then
    echo "Usage: $0 [--with-ane-cache] [output-directory]" >&2
    exit 2
fi
mkdir -p "$out"
python_include=$(python -c 'import sysconfig; print(sysconfig.get_path("include"))')
pybind_include=$(python -c 'import pybind11; print(pybind11.get_include())')
suffix=$(python -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
module="$out/_deep_jit_coreai$suffix"
set -- -std=c++20 -O2 -Wall -Wextra -fvisibility=hidden -fPIC \
    -mmacosx-version-min=27.0 -I"$root/include" -I"$python_include" -I"$pybind_include" \
    "$root/csrc/coreai/coreai.cpp"
if [ "$with_cache" = 1 ]; then
    "${CXX:-clang++}" "$@" -DDJ_COREAI_WITH_CACHE -c -o "$out/coreai.o"
    xcrun swiftc -parse-as-library -target arm64-apple-macosx27.0 -emit-library -O \
        -module-cache-path "$out/swift-modules" -Xlinker -undefined -Xlinker dynamic_lookup \
        -lc++ "$root/csrc/coreai/coreai_cache.swift" "$out/coreai.o" -o "$module"
else
    "${CXX:-clang++}" "$@" -bundle -Wl,-undefined,dynamic_lookup -o "$module"
fi
