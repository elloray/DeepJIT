#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
out=${1:-build/coreai}
mkdir -p "$out"
# shellcheck disable=SC2046
"${CXX:-clang++}" -std=c++20 -O2 -Wall -Wextra -fvisibility=hidden -bundle \
    -undefined dynamic_lookup -Iinclude $(python -m pybind11 --includes) \
    csrc/coreai.cpp -o "$out/_deep_jit_coreai$(python -c 'import sysconfig;print(sysconfig.get_config_var("EXT_SUFFIX"))')"
