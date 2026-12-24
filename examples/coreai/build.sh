#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
out=${1:-build/coreai}
mkdir -p "$out"
# shellcheck disable=SC2046
"${CXX:-clang++}" -std=c++20 -O2 -Wall -Wextra -fvisibility=hidden -c \
    -mmacosx-version-min=27.0 -Iinclude $(python -m pybind11 --includes) \
    csrc/coreai.cpp -o "$out/coreai.o"
xcrun swiftc -parse-as-library -target arm64-apple-macosx27.0 -emit-library -O \
    -module-cache-path "$out/swift-modules" -Xlinker -undefined -Xlinker dynamic_lookup \
    -lc++ csrc/coreai_cache.swift "$out/coreai.o" \
    -o "$out/_deep_jit_coreai$(python -c 'import sysconfig;print(sysconfig.get_config_var("EXT_SUFFIX"))')"
