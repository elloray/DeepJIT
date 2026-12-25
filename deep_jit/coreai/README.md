# Core AI graph backend

The optional [native extension](../../csrc/coreai/coreai.cpp) hosts
`deep_jit::Runtime<deep_jit::CoreAI>` in CPython. It uses the shared compiler
options, source hash, precompiler and memory and disk caches. Core AI compiles
a graph into a serialized program. The system specializes it for a device
preference at load time. An explicit preference does not prove operator placement.

## Build and test

Use Apple silicon, macOS 27 or later, Apple Clang with C++20 and Python 3.12.
The default build requires neither PyTorch nor Swift. Run from the repository
root in a dedicated shell. Use a private, writable cache directory.

```sh
uv venv --python 3.12 build/coreai-venv
. build/coreai-venv/bin/activate
uv pip install pybind11==3.1.0 coreai-core==1.0.0 numpy==2.5.5 pytest
csrc/coreai/build.sh
export PYTHONPATH="$PWD:$PWD/build/coreai"
export COREAI_JIT_CACHE_DIR="$PWD/build/coreai/cache"
unset USE_LOCAL_COREAI
export USE_OS_COREAI=1
python tests/test_coreai_proj/basic.py
python -m pytest -q tests/test_coreai.py tests/test_coreai_proj tests/test_executor.py
```

Set `USE_OS_COREAI` before the first SDK import. The package runtime in
coreai-core 1.0.0 lacks the system runtime's device preferences. Importing
`deep_jit.coreai` alone does not import the SDK. The [backend header](../../include/deep_jit/backend/coreai/backend.hpp)
requires a live Python host, pybind11 and the default GIL support.
The existing CUDA and Ascend build commands need no changes.

## Example

The [small graph](../../tests/test_coreai_proj/basic.py) adds a constant bias.
The builder receives a JSON-compatible specification, immutable NumPy weights
and effective graph options. It returns an authoring Module or AIProgram.

```python
import asyncio
import numpy as np
from deep_jit.coreai import Runtime
from tests.test_coreai_proj.basic import graph

async def run():
    runtime = Runtime(device="gpu", extra_signature="app-v1")
    g = graph().freeze()
    path, source = await runtime.compile_without_load(g)
    explicit = await runtime.load(path)
    kernel, source = await runtime.compile(g)
    x = np.arange(4, dtype=np.float32)
    result = await runtime.launch(kernel, {"x": x}, entry="main")
    np.testing.assert_array_equal(result["y"].numpy(), x + 1)

asyncio.run(run())
```

* Provide a stable graph ID, entry names, state schemas, input shapes, layouts,
  dtypes and builder dependency versions. Change the dependencies when external
  code or a captured constant changes. `freeze()` snapshots the actual bytes
  of each weight once. The cache stores no Python code. Only use trusted cache roots.
* `compile` returns the loaded kernel and `build`, `disk` or `memory`.
  `compile_without_load` returns the committed directory and its source.
  Explicit `load` verifies the manifest, toolchain and asset before opening the
  named functions. For offline inspection with the SDK installed, use
  `compiler_info()` for the toolchain identity and `verify_asset(path)` for
  the verified graph specification. A damaged entry raises an error. Use a
  fresh cache root to rebuild.
* `Graph.static_shapes` maps each dynamic entry to named input shapes.
  For example, `{"main": {"small": {"x": [1, 32]}}}` produces `main_small`.
  Check `runtime.entry_errors(kernel)` and `runtime.require(kernel, *names)`
  before allocating state. State descriptors are checked against the declared
  mapping from buffer name to `[dtype, *shape]` for each entry.
* Keep one runtime per device preference. Device selection is separate from
  graph identity. The runtime defaults to the `COREAI` environment prefix and
  supports `JIT_DEVICE`, `JIT_GRAPH_OPTIONS`, `JIT_ENTRY` and the shared JIT
  settings with the usual `DJ_` fallback. Per-call `options=` replaces the
  graph options. `extra_meta` is diagnostic and does not change the cache key.
* SDK work runs in the current Python process. Compilation is serialized per
  runtime and runs on a worker thread. The backend acquires the GIL for Python
  operations. `launch` returns an awaitable. Keep input buffers alive and
  unchanged through completion. Pass existing SDK NDArrays directly or use
  `runtime.bind` to prepare a repeated binding. Each request owns its
  `state=` mapping of NDArrays. Never share mutable buffers across sessions.
* Await outstanding calls before releasing tensors, kernels and then the
  runtime. Dry-run compilation returns `(None, "queued")`. Release the runtime
  before interpreter shutdown to drain its workers.

## Optional specialization recovery

The default build has no Swift bridge. To enable targeted invalidation of an
Apple Neural Engine specialization, run `csrc/coreai/build.sh --with-ane-cache`
with the macOS 27 SDK, then start a fresh process. To use it explicitly,
construct `Runtime(device="ane", invalidate_ane_cache=True)`. Requesting this
option in a default build raises a configuration error. Alternatively, either
build accepts `recovery_dir=path` to try a verified reopen in a child with a
private temporary home. Use an existing writable directory. The two options
are mutually exclusive and disabled by default.

Only a matching `Foundation._GenericObjCError` during ANE function lookup
qualifies for one retry under the asset lock. An entry family with a working
function is never evicted. Neither method deletes DeepJIT assets or retries
a launch. Inspect `kernel.recovered` and `runtime.load_recovery(kernel)` for the
original load outcome. `deep_jit.coreai.verify_asset(directory)` checks the
manifest, toolchain and asset before a diagnostic reopen.
