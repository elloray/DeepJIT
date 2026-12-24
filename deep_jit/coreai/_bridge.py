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
import numpy as np


@cache
def compiler_info():
    return json.dumps(dict(
        bridge=2, coreai=version("coreai-core"), numpy=np.__version__,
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


class _ANEFunctionError(RuntimeError):
    """Entry lookup failed after the OS successfully opened a verified model."""


class Executable:
    def __init__(self, model, graph, device):
        self.model = model
        self.device = device
        self.recovered = False
        self.functions = {}
        for name, states in graph["entries"].items():
            try:
                fn = model.load_function(name)
            except RuntimeError as exc:
                # The localized wrapper has no structured error code in coreai-core 1.0.
                if device != "ane" or "Foundation._GenericObjCError" not in str(exc):
                    raise
                raise _ANEFunctionError(f"{name}: {exc}") from exc
            if set(fn.desc.state_names) != set(states):
                raise ValueError(f"{name} state descriptor mismatch: {fn.desc.state_names} vs {states}")
            self.functions[name] = fn

    async def invoke(self, entry, inputs, state):
        fn = self.functions[entry]
        bound = {k: rt.NDArray(v) if isinstance(v, np.ndarray) else v for k, v in inputs.items()}
        return await fn(bound, state=state)


def _open(path, options, graph, device):
    return Executable(asyncio.run(rt.AIModel.load(path, options)), graph, device)


def _load_locked(path, options, graph, device):
    try:
        return _open(path, options, graph, device)
    except _ANEFunctionError as exc:
        # Drop the traceback (including any partially opened model) before
        # invalidating this specialization. Never retry a stateful launch.
        original = str(exc)
    from _deep_jit_coreai import _invalidate_ane_specialization

    status = _invalidate_ane_specialization(str(path))
    if status:
        raise RuntimeError(f"ANE entry failed ({original}), cache invalidation failed: {status}")
    try:
        result = _open(path, options, graph, device)
    except Exception as exc:
        raise RuntimeError(f"ANE entry failed ({original}), re-specialization failed: {exc}") from exc
    result.recovered = True
    print(f"Core AI recovered ANE specialization for {path} after {original}", file=sys.stderr)
    return result


def load(directory, device, toolchain, debug):
    graph = verify(directory, toolchain)
    start = time.perf_counter()
    options = None
    if device != "auto":
        if not rt.SpecializationOptions.is_supported():
            raise RuntimeError("device preferences require USE_OS_COREAI=1 before importing coreai")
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
