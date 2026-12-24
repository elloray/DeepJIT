# Apple extensions for DeepJIT

This directory contains the optional Apple silicon implementation, experiments and evidence. Run the commands below from the repository root.

| Area | Entry points |
| --- | --- |
| Core AI runtime | [Python API and optimizations](deep_jit/coreai/), [C++ extension and Swift cache helper](csrc/), [build and usage](examples/coreai/README.md) |
| Adaptive inference | [Profiler and engine](deep_jit/adaptive/), [local model requirements](docs/adaptive/BENCHMARKS.md), [supported paths](docs/adaptive/PROGRESS.md) |
| Calibration and reports | [Core AI examples](examples/coreai/), [adaptive examples](examples/adaptive/), [measurement summaries](examples/coreai/measurements/), [adaptive evidence](docs/adaptive/evidence/) |
| Tests | [Core AI](tests/coreai/), [adaptive inference](tests/adaptive/) |

The public [Core AI backend header](../include/deep_jit/backend/coreai/backend.hpp) stays beside the other backends. It uses DeepJIT's shared C++ runtime and caches. CUDA and Ascend have no dependency on this directory. The adaptive engine also has a portable CPU path. Its GPU model path uses PyTorch MPS, and its Core AI probes run separately.

## Running the examples

Use a Git checkout that preserves relative symlinks. The repository's `deep_jit/{coreai,adaptive}` and `examples/{coreai,adaptive}` entries point here. Keep using the existing Python module names so the extension and clients share one module instance. The old shell entry points also work.

```sh
python -m deep_jit.adaptive --help
python -m examples.adaptive.report --out build/adaptive/report
```

For Apple silicon with macOS 27+ and the [Core AI prerequisites](examples/coreai/README.md#reproduce-from-the-repository-root), run the extension build, smoke tests and device checks together. Set `D` to a writable build area. Set `DEEPJIT_COREAI_VENV` to reuse an existing compatible environment.

```sh
apple/examples/coreai/run.sh --check-only
```

Use `from deep_jit.adaptive.engine import Engine` for model inference. The upstream package initializer is unchanged, so `deep_jit.Engine` is no longer exported.

In the [offline model environment](docs/adaptive/BENCHMARKS.md#offline-dense-model), run the adaptive tests and synthetic boundary checks separately.

```sh
python -m unittest discover -s apple/tests/adaptive -v
python -m examples.adaptive.validate --output build/adaptive/boundaries.json
```

Generated reports and caches stay in the configured build area. Historical replay reads original archive paths and Git revisions.
