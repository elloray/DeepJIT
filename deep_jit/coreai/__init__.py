"""Optional Core AI graph backend. Importing the package does not load the SDK."""
import asyncio
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import threading
from types import MappingProxyType


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass
class Graph:
    """Builder(spec, weights, flags) returns an ai.Module or an ai.AIProgram."""
    id: str
    builder: object
    dependencies: dict
    inputs: dict
    entries: dict
    weights: dict
    constraints: dict | None = None
    static_shapes: dict | None = None

    def snapshot(self):
        return self.freeze().snapshot()

    def freeze(self):
        """Freeze content once. Builders must still declare versions for external code."""
        import numpy as np
        if not self.id or not self.entries or not self.dependencies:
            raise ValueError("provide stable graph ID, entry schemas and builder dependencies")
        tensors, manifest = [], {}
        for name, value in self.weights.items():
            a = np.asarray(value)
            if a.dtype.hasobject or a.dtype.fields is not None:
                raise TypeError("weights need plain scalar dtypes")
            data = a.tobytes(order="C")
            tensors.append((name, data, a.dtype, a.shape))
            manifest[name] = dict(shape=a.shape, dtype=a.dtype.str,
                                  sha256=hashlib.sha256(data).hexdigest())
            if a.dtype.kind == "V":
                # Several ml_dtypes scalar formats share a void storage code.
                manifest[name]["scalar"] = a.dtype.name
        spec = dict(id=self.id, dependencies=self.dependencies, inputs=self.inputs,
                    entries=self.entries, weights=manifest)
        if self.constraints:
            spec["constraints"] = self.constraints
        if self.static_shapes:
            spec["static_shapes"] = self.static_shapes
            spec["entries"] = specialized_entries(self.entries, self.inputs, self.static_shapes)
        return FrozenGraph(canonical(spec), self.builder, tuple(tensors))


@dataclass(frozen=True, repr=False)
class FrozenGraph:
    """Immutable bytes and canonical signature, cheap fresh views on each compile."""
    source: str
    builder: object
    _tensors: tuple

    def snapshot(self):
        import numpy as np
        return self.source, MappingProxyType({
            k: np.frombuffer(data, dtype=dtype).reshape(shape)
            for k, data, dtype, shape in self._tensors
        })


def specialized_entries(entries, inputs, configs):
    result = dict(entries)
    schemas = {}
    for entry, shapes in configs.items():
        if entry not in entries or not shapes:
            raise ValueError(f"unknown or empty specialization {entry}")
        schemas[entry] = result.pop(entry)
    for entry, shapes in configs.items():
        names = set(next(iter(shapes.values())))
        for tag, args in shapes.items():
            name = f"{entry}_{tag}"
            if not re.fullmatch(r"[a-zA-Z_][a-zA-Z_0-9]*", tag) or name in entries or name in result:
                raise ValueError(f"bad or duplicate entry {name}")
            if not args or set(args) != names:
                raise ValueError("supply the same inputs to every shape")
            for key, dims in args.items():
                expected = inputs.get(key, {}).get("shape")
                if expected is None or len(dims) != len(expected) or any(
                        type(d) is not int or d < 1 or e not in (-1, None, d)
                        for d, e in zip(dims, expected)):
                    raise ValueError(f"incompatible specialization of {key}")
            result[name] = schemas[entry]
    return result


def compiler_info():
    """Return a fresh JSON-compatible SDK and runtime identity."""
    from . import _bridge
    return json.loads(_bridge.compiler_info())


def verify_asset(directory):
    """Check a committed program against this toolchain without opening a device."""
    from . import _bridge
    return _bridge.verify(directory, _bridge.compiler_info())


class Runtime:
    """One C++ Runtime and memory cache per device preference, shared graph storage."""
    def __init__(self, *, prefix="COREAI", extra_signature="", device=None,
                 recovery_dir=None, invalidate_ane_cache=False):
        if not isinstance(invalidate_ane_cache, bool):
            raise TypeError("invalidate_ane_cache must be a bool")
        if invalidate_ane_cache and recovery_dir is not None:
            raise ValueError("choose either recovery_dir or invalidate_ane_cache")
        self._invalidate_ane_cache = invalidate_ane_cache
        import _deep_jit_coreai
        if invalidate_ane_cache and not hasattr(_deep_jit_coreai, "_invalidate_ane_specialization"):
            raise RuntimeError("ANE cache invalidation requires rebuilding with --with-ane-cache")
        if device not in (None, "auto", "default", "cpu", "ane", "gpu"):
            raise ValueError("invalid device")
        self._native = _deep_jit_coreai.Runtime(str(Path(__file__).resolve().parent),
                                               prefix, extra_signature, device or "")
        self._recovery_dir = Path(recovery_dir).resolve() if recovery_dir is not None else None
        self._lock = threading.Lock()
        self.compiler_info = json.loads(self._native.compiler_info)

    def _compile(self, graph, options, extra_meta, load):
        source, weights = graph.snapshot()
        built = False
        builder = graph.builder

        def build(spec, flags):
            nonlocal built
            built = True
            return builder(spec, weights, flags)

        from .recovery import scope
        with self._lock, scope(self._recovery_dir, invalidate=self._invalidate_ane_cache):
            result, hit = self._native.compile(source, build,
                                               None if options is None else canonical(options),
                                               load, canonical(extra_meta))
        origin = "queued" if result is None else "memory" if hit else "build" if built else "disk"
        return result if load else Path(result), origin

    async def compile(self, graph, *, options=None, extra_meta=None):
        return await asyncio.to_thread(self._compile, graph, options, extra_meta, True)

    async def compile_without_load(self, graph, *, options=None, extra_meta=None):
        return await asyncio.to_thread(self._compile, graph, options, extra_meta, False)

    async def load(self, directory):
        from .recovery import scope
        with scope(self._recovery_dir, invalidate=self._invalidate_ane_cache):
            return await asyncio.to_thread(self._native.load, str(directory))

    def load_recovery(self, kernel):
        """Diagnostics from the kernel's original load, including on memory hits."""
        record = kernel._executable.recovery
        return dict(record) if record is not None else None

    def require(self, kernel, *entries):
        """Check the whole operation before allocating mutable request state."""
        for entry in entries:
            try:
                kernel._executable.function(entry)
            except KeyError as exc:
                raise RuntimeError(f"missing required entry {entry}") from exc

    def entry_errors(self, kernel):
        return dict(kernel._executable.errors)

    def bind(self, kernel, inputs, *, entry="main", mode="bytes"):
        """Return named Binding records. Pass their values to launch for repeated inputs."""
        from .layout import bind
        desc = kernel._executable.function(entry).desc
        return {k: bind(v, desc.input_descriptor(k), mode=mode) for k, v in inputs.items()}

    def launch(self, kernel, inputs, *, entry=None, state=None):
        return self._native.launch(kernel, entry, inputs, state)
