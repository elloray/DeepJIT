#!/bin/sh
# Build the Python-hosted backend independently of CUDA, Ascend and PyTorch.
set -eu
root=$(CDPATH= cd -- "$(dirname "$0")/../.." && pwd -P)
out=${1:-"$root/build/coreai"}
mkdir -p "$out"
python_include=$(python -c 'import sysconfig; print(sysconfig.get_path("include"))')
pybind_include=$(python -c 'import pybind11; print(pybind11.get_include())')
suffix=$(python -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
"${CXX:-clang++}" -std=c++20 -O2 -Wall -Wextra -fvisibility=hidden -fPIC \
    -mmacosx-version-min=27.0 -I"$root/include" -I"$python_include" -I"$pybind_include" \
    -bundle -Wl,-undefined,dynamic_lookup "$root/csrc/coreai/coreai.cpp" \
    -o "$out/_deep_jit_coreai$suffix"
