# Core AI graph backend

`deep_jit::Runtime<deep_jit::CoreAI>` caches one tensor program per graph key.
On a miss the application supplies the graph author. The native bridge
opens the resulting `.aimodel`, specializes it for the device and resolves
named functions. Each launch runs one of those functions. The
[Core AI runtime overview](https://developer.apple.com/videos/play/wwdc2026/326/)
describes specialization and state.

## Build and test

Use Apple silicon, macOS 27 or later, a Core AI SDK and Swift with `@c`
support. Tested with SDK 27.3, Apple Clang 21 and Swift 6.4.4. Run from
the repository root. No interpreter, model converter or other accelerator
toolchain is required to build the bridge or run an existing program.

```sh
csrc/coreai/build.sh build/coreai
clang++ -std=c++20 -O2 -mmacosx-version-min=27.0 -DDJ_DISABLE_GIL=1 \
  -Iinclude -Ibuild/coreai tests/test_coreai_proj/standalone.cpp \
  -Lbuild/coreai -ldeep_jit_coreai -Wl,-rpath,@loader_path \
  -o build/coreai/standalone
build/coreai/standalone
tests/test_coreai_proj/run.sh
```

Keep the generated `deep_jit_coreai.h` and `libdeep_jit_coreai.dylib`
together. Use the same `DJ_DISABLE_GIL` setting in every translation unit.
The [standalone client](../../tests/test_coreai_proj/standalone.cpp)
checks tensor storage without a model. It also accepts a trusted export
for a four-element float32 `main(x) -> y = x + 1` and an optional
two-entry accumulator export. It checks outputs, simultaneous callers
and independent session states.

The [test runner](../../tests/test_coreai_proj/run.sh) exercises both
the existing and extended backend interfaces. On Linux it runs only the
host test. On Apple silicon it builds both clients and checks tensor storage,
graph and option keys, author arguments and rollback after a failed build.
These checks use an isolated cache and require no prebuilt model.
For a cold build followed by two fresh-process disk hits, pass a trusted
author executable to `tests/test_coreai_proj/run.sh /path/to/author`.
The [cache client](../../tests/test_coreai_proj/cache.cpp) passes the
destination, graph JSON and options JSON as three arguments. The author
must write a float32 four-element `main(x) -> y = x + bias` program at
the destination, using the supplied bias. Only the producer receives the
author. Executing an external tool is a choice made by this test client.

## Open an existing model

```cpp
#include <deep_jit/backend/coreai/backend.hpp>

namespace ca = deep_jit::coreai;
using Jit = deep_jit::Runtime<deep_jit::CoreAI>;

void run(const std::filesystem::path& asset) {
    Jit jit(deep_jit::Config(std::filesystem::current_path(), "COREAI"));
    auto model = jit.backend.load_asset(asset);
    float data[] = {0, 1, 2, 3};
    ca::Tensors inputs{{"x", ca::Tensor("float32", {4}, data, sizeof(data))}};
    ca::Tensors state, outputs;
    jit.launch(model, {"main"}, inputs, state, &outputs);
    outputs.at("y").copy_to(data, sizeof(data));
}
```

* `load_asset(path)` accepts a trusted raw `.aimodel` file or directory.
  `load_export(directory)` validates a complete v5 export, including
  `.committed`, the manifest, program digests and any cache slot. Exports
  can come from another producer toolchain. Checksums detect corruption.
  Only use assets and cache directories controlled by trusted producers.
* `kernel->describe()` returns JSON with input, output and state descriptors
  per function and any isolated static-shape errors. A failed static variant
  is unavailable even if a sibling loads. Validate all required entries
  before starting a session.

## Author a graph on a cache miss

```cpp
auto compile_graph(Jit& jit, const std::string& canonical_graph, Jit::CompilerOptions::Author author) {
    Jit::CompilerOptions options;
    options.builder = std::move(author);
    options.flags = R"({"bias":2})";
    auto dir = jit.compile_without_load("coreai", canonical_graph, options);
    auto explicit_load = jit.backend.load(dir, jit.env, jit.disk_cache);
    return jit.compile("coreai", canonical_graph, options);
}
```

The builder takes a destination `std::filesystem::path`, graph JSON and
effective options JSON. Write the program there and throw on failure.
A missing builder is an error only on a miss. The cache stores data only.
Use a stable graph description such as the following example.

```json
{"id":"add","dependencies":{"author":1},"inputs":{"x":{"dtype":"float32","shape":[4]}},"entries":{"main":{}}}
```

* Include the author and dependency versions, weight content digests,
  shapes, scalar types, layout, constraints and all captured constants.
  The caller owns this identity. Use canonical Core AI scalar names and
  stable JSON serialization. Each declared input must match at least one
  function. A dimension of `null` or `-1` is a wildcard. An entry maps each
  state name to `[dtype, ...dimensions]`. For a static family, list the
  actual entry names and provide `static_shapes` as
  `{"main":{"small":{"x":[4]}}}` for the entry `main_small`.
* Graph source, effective flags, compiler identity and application signature
  contribute to the key. Diagnostic `extra_meta` does not. DeepJIT writes to
  a temporary directory, seals the manifest and atomically publishes it.
  `compile_without_load` verifies a committed entry without specializing it.
  `compile` also loads it and caches the result in memory. A failed verification
  can try the next cache root unless `DJ_DISABLE_CACHE_FALLBACK=1`. Explicit
  `backend.load` checks the current compiler identity at the requested path.
* Use one Runtime per preference. Do not mutate its device after the first
  compilation. `COREAI_JIT_DEVICE` accepts `auto` or
  `default` for system selection, `cpu` for CPU only, and `ane` or `gpu` for
  a preference. A preference does not establish per-operator placement.
  Preferences share serialized graphs. Loaded functions stay with their
  Runtime. `COREAI_JIT_ENTRY` defaults to `main`. `COREAI_JIT_GRAPH_OPTIONS`
  is a JSON object replaced by per-call flags. Standard prefix and `DJ_`
  fallback rules apply.
* Serialize compilation submissions to each Runtime as required by its
  single-producer precompiler and memory cache. In dry-run mode `compile`
  queues work and returns null. Launch is skipped. Builders must own their
  captures until workers finish. Queued failures are fatal on shutdown.
  Concurrent writers may do duplicate work before a single publication.

## Execution and ownership

* `Tensor` copies packed native-endian host bytes into owned storage. Copies
  share an array. `copy_to` checks the destination size and gathers strided
  results. Packed sub-byte types and interleaved host exports are unsupported.
* The synchronous C ABI joins asynchronous work. Call from a host thread
  that can block. Retained handles use RAII. Results survive the model.
  Each session exclusively owns its mutable tensors. Never alias them with
  inputs or reuse a session after a failed state update.
* Opening a cached program locks its publication marker during specialization
  and function lookup. `DJ_FS_TIMEOUT_MS` limits the lock wait, with zero
  meaning no deadline. It cannot interrupt SDK calls. Inference serializes
  per loaded model because overlapping runs produced intermittent zeros on
  macOS 27.0.1. Independent loads may run concurrently.
