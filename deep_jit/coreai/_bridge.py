"""The only SDK-dependent part of the generic backend. No deserialized callables."""
import asyncio
import fcntl
from functools import cache
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

from coreai import authoring as ai, runtime as rt
from .recovery import FunctionLoadError, open_functions
import numpy as np


@cache
def compiler_info():
    return json.dumps(dict(
        bridge=3, coreai=version("coreai-core"), numpy=np.__version__,
        runtime=rt.ComputeUnitKind.__module__, system=platform.mac_ver()[0],
        build=platform.version(), arch=platform.machine(),
        sdk=subprocess.check_output(["xcrun", "--show-sdk-version"], text=True).strip(),
    ), sort_keys=True)


def checksums(root):
    files = {}
    if root.is_symlink() or not root.exists():
        raise ValueError(f"missing or invalid Core AI asset {root}")
    for path in sorted(root.rglob("*")) if root.is_dir() else [root]:
        if path.is_symlink():
            raise ValueError(f"unexpected symlink {path}")
        if path.is_file():
            with path.open("rb") as stream:
                files[str(path.relative_to(root.parent))] = hashlib.file_digest(stream, "sha256").hexdigest()
    if not files:
        raise ValueError(f"empty asset {root}")
    return files


def save(directory, source, builder, meta, debug):
    start = time.perf_counter()
    directory = Path(directory)
    metadata = json.loads(meta)
    spec = json.loads(source)
    flags = json.loads(metadata["compiler_options"])
    if not isinstance(flags, dict):
        raise ValueError("JIT_GRAPH_OPTIONS must be a JSON object")
    program = builder(spec, flags)
    path = directory / "model.aimodel"
    if isinstance(program, ai.Module):
        program = ai.AIProgram(program)
    if not isinstance(program, ai.AIProgram):
        raise TypeError("builder must return an authoring.Module or AIProgram")
    for entry, shapes in spec.get("static_shapes", {}).items():
        program.set_static_shape_config(entry, {
            tag: {name: tuple(dims) for name, dims in cfg.items()}
            for tag, cfg in shapes.items()
        })
    if spec.get("constraints"):
        from .layout import constrain
        for entry, tensors in spec["constraints"].items():
            if entry not in spec["entries"]:
                raise ValueError(f"unknown constrained function {entry}")
            constrain(program, entry, tensors)
    program.save_asset(path)
    if isinstance(metadata["extra"], str):
        metadata["extra"] = json.loads(metadata["extra"])
    metadata.update(graph=spec, files=checksums(path))
    payload = json.dumps(metadata, sort_keys=True).encode()
    (directory / "meta.json").write_bytes(payload)
    (directory / "meta.sha256").write_text(hashlib.sha256(payload).hexdigest())
    if debug:
        print("Core AI built", spec["id"], time.perf_counter() - start, "s", file=sys.stderr)


def verify(directory, toolchain):
    root = Path(directory)
    if not (root / ".committed").is_file():
        raise ValueError(f"uncommitted Core AI cache entry {root}")
    payload = (root / "meta.json").read_bytes()
    if hashlib.sha256(payload).hexdigest() != (root / "meta.sha256").read_text():
        raise ValueError(f"corrupt Core AI manifest at {root}")
    meta = json.loads(payload)
    if meta["compiler_info"] != toolchain:
        raise ValueError(f"incompatible Core AI toolchain at {root}")
    if checksums(root / "model.aimodel") != meta["files"]:
        raise ValueError(f"corrupt Core AI asset at {root}")
    return meta["graph"]


class Executable:
    def __init__(self, model, graph, device):
        self.model = model
        self.device = device
        self.recovery = None
        self.recovered = False
        self.functions = {}
        self.errors = {}
        recoverable = {}
        for name, states in graph["entries"].items():
            try:
                try:
                    fn = model.load_function(name)
                except RuntimeError as err:
                    raise FunctionLoadError(name, err) from err
                if set(fn.desc.state_names) != set(states):
                    raise ValueError(f"{name} state descriptor mismatch: {fn.desc.state_names} vs {states}")
                for key, schema in states.items():
                    desc = fn.desc.state_descriptor(key)
                    if [desc.dtype, *desc.shape] != schema:
                        raise ValueError(f"{name}/{key} state type mismatch")
                self.functions[name] = fn
            except (RuntimeError, ValueError, KeyError) as exc:
                # A partially successful shape family can still serve its other lengths.
                if not graph.get("static_shapes"):
                    raise
                self.errors[name] = str(exc)
                if isinstance(exc, FunctionLoadError) and exc.recoverable:
                    recoverable[name] = exc.sdk_error
        if not self.functions:
            # One bad shape must never evict a usable sibling. Only a uniform
            # SDK lookup failure for the entire family permits recovery.
            if recoverable and len(recoverable) == len(self.errors):
                raise FunctionLoadError(*next(iter(recoverable.items())))
            raise RuntimeError(f"no usable entries: {self.errors}")

    def function(self, entry):
        if entry in self.errors:
            raise RuntimeError(f"failed to load {entry}: {self.errors[entry]}")
        return self.functions[entry]

    async def invoke(self, entry, inputs, state):
        fn = self.function(entry)
        bound = {k: rt.NDArray(np.require(v, requirements=["C", "A"])) if isinstance(v, np.ndarray) else v for k, v in inputs.items()}
        return await fn(bound, state=state)


def _load_locked(path, options, graph, device):
    def open_model():
        return Executable(asyncio.run(rt.AIModel.load(path, options)), graph, device)

    result, record = open_functions(device, path.parent, open_model)
    result.recovery = record
    result.recovered = record is not None
    if record:
        print(f"Core AI recovered ANE specialization via {record['method']} for {path}"
              f" after {record['original_error']}", file=sys.stderr)
    return result


def load(directory, device, toolchain, debug):
    graph = verify(directory, toolchain)
    start = time.perf_counter()
    options = None
    if device not in ("auto", "default"):
        if not rt.SpecializationOptions.is_supported():
            raise RuntimeError("device preferences require USE_OS_COREAI=1 before importing coreai")
        if device == "cpu":
            options = rt.SpecializationOptions.cpu_only()
        else:
            kind = {"gpu": rt.ComputeUnitKind.gpu, "ane": rt.ComputeUnitKind.neural_engine}[device]()
            options = rt.SpecializationOptions.from_preferred_compute_unit_kind(kind)
    # macOS 27.0 can race when two callers concurrently publish the same
    # specialization in Apple's cache. Lock the shared, immutable marker
    # only while opening the model. Inference requires no filesystem lock.
    with (Path(directory) / ".committed").open("rb") as marker:
        fcntl.flock(marker, fcntl.LOCK_EX)
        result = _load_locked(Path(directory) / "model.aimodel", options, graph, device)
    if debug:
        print("Core AI loaded", directory, device, time.perf_counter() - start, "s", file=sys.stderr)
    return result
