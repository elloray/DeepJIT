"""Optional Core AI graph backend. Importing the package does not load the SDK."""
import asyncio
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import threading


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

    def snapshot(self):
        import numpy as np
        if not self.id or not self.entries or not self.dependencies:
            raise ValueError("provide stable graph ID, entry schemas and builder dependencies")
        tensors, manifest = {}, {}
        for name, value in self.weights.items():
            a = np.array(value, copy=True, order="C")
            if a.dtype.hasobject:
                raise TypeError("object weights cannot be hashed")
            a.flags.writeable = False
            tensors[name] = a
            manifest[name] = dict(shape=a.shape, dtype=a.dtype.str,
                                  sha256=hashlib.sha256(a.tobytes()).hexdigest())
        spec = dict(id=self.id, dependencies=self.dependencies, inputs=self.inputs,
                    entries=self.entries, weights=manifest)
        if self.constraints:
            spec["constraints"] = self.constraints
        return canonical(spec), tensors


class Runtime:
    """One C++ Runtime and memory cache per device preference, shared graph storage."""
    def __init__(self, *, prefix="COREAI", extra_signature="", device=None):
        import _deep_jit_coreai
        if device not in (None, "auto", "ane", "gpu"):
            raise ValueError("invalid device")
        self._native = _deep_jit_coreai.Runtime(str(Path(__file__).resolve().parent),
                                               prefix, extra_signature, device or "")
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

        with self._lock:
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
        return await asyncio.to_thread(self._native.load, str(directory))

    def bind(self, kernel, inputs, *, entry="main", mode="bytes"):
        """Return named Binding records. Pass their values to launch for repeated inputs."""
        from .layout import bind
        desc = kernel._executable.functions[entry].desc
        return {k: bind(v, desc.input_descriptor(k), mode=mode) for k, v in inputs.items()}

    def launch(self, kernel, inputs, *, entry=None, state=None):
        return self._native.launch(kernel, entry, inputs, state)
