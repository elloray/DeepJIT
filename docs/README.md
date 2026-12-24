# Optional DeepJIT extensions

## Apple Core AI

The [Core AI backend](../include/deep_jit/backend/coreai/backend.hpp) uses DeepJIT's C++20 runtime and caches to compile graphs into `.aimodel` bundles. The [Python bridge](../deep_jit/coreai/) loads device specializations and runs graph functions asynchronously.

On Apple silicon with macOS 27 or later, follow the [build and example guide](../examples/coreai/README.md) to build the extension with pybind11 and coreai-core. The guide also covers device routing, calibration and optional ANE cache recovery.

## Adaptive inference

Run `python -m deep_jit.adaptive --help` from the repository root to explore hardware profiling and local dense Qwen2 inference. For the Python API, import `Engine` from `deep_jit.adaptive.engine`. See [current capabilities](adaptive/PROGRESS.md) and [reproduction commands](adaptive/BENCHMARKS.md).
