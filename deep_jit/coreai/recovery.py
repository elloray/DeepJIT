"""One opt-in ANE function-load recovery before any state allocation or inference."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


@dataclass
class _Attempt:
    directory: Path | None
    used: bool = False


_attempt = ContextVar("coreai_load_recovery", default=None)


@contextmanager
def scope(directory, *, invalidate=False):
    """Isolate retries across concurrent top-level compile and load requests."""
    if invalidate and directory is not None:
        raise ValueError("choose only one recovery policy")
    token = _attempt.set(_Attempt(directory) if invalidate or directory is not None else None)
    try:
        yield
    finally:
        _attempt.reset(token)


class FunctionLoadError(RuntimeError):
    def __init__(self, entry, error):
        self.entry = entry
        self.sdk_error = str(error)
        self.recoverable = "Foundation._GenericObjCError" in self.sdk_error
        super().__init__(f"load_function({entry}): {error}")


def _prime(asset, scratch):
    # The calling loader owns the committed marker throughout this operation.
    # This child must never take it again or launch an inference.
    with tempfile.TemporaryDirectory(dir=scratch, prefix="ane-prime-") as home:
        (Path(home) / "Library/Caches").mkdir(parents=True)
        env = dict(os.environ, HOME=home, CFFIXED_USER_HOME=home, TMPDIR=home,
                   XDG_CACHE_HOME=str(Path(home) / ".cache"), PYTHONDONTWRITEBYTECODE="1")
        proc = subprocess.run([sys.executable, "-m", "deep_jit.coreai.recovery", str(asset)],
                              capture_output=True, timeout=60, env=env, text=True)
        if proc.returncode:
            raise RuntimeError(f"prime exit {proc.returncode}: {proc.stderr[-600:]}")


def _invalidate(asset):
    from _deep_jit_coreai import _invalidate_ane_specialization

    status = _invalidate_ane_specialization(str(Path(asset) / "model.aimodel"))
    if status:
        raise RuntimeError(f"cache invalidation failed: {status}")


def open_functions(device, asset, load):
    """Only intercept SDK function errors. Model, integrity and launch errors propagate."""
    try:
        return load(), None
    except FunctionLoadError as exc:
        request = _attempt.get()
        if request is None or request.used or device != "ane" or not exc.recoverable:
            raise
        request.used = True
        diagnostic = dict(entry=exc.entry, original_error=str(exc))
    # Drop the failed model and traceback before trying the same verified asset.
    start = time.monotonic()
    invalidate = request.directory is None
    diagnostic["method"] = "invalidate" if invalidate else "prime"
    try:
        if invalidate:
            _invalidate(asset)
        else:
            _prime(asset, request.directory)
        result = load()
    except Exception as err:
        action = "re-specialization" if invalidate else "ANE reopen"
        raise RuntimeError(f"{diagnostic['original_error']}, {action} failed: {err}") from err
    diagnostic["recovery_ms"] = 1000*(time.monotonic()-start)
    return result, diagnostic


if __name__ == "__main__":
    import asyncio
    from coreai import runtime as rt
    from ._bridge import verify, compiler_info, Executable

    path = Path(sys.argv[1])
    graph = verify(path, compiler_info())
    options = rt.SpecializationOptions.from_preferred_compute_unit_kind(rt.ComputeUnitKind.neural_engine())
    model = asyncio.run(rt.AIModel.load(path / "model.aimodel", options))
    Executable(model, graph, "ane")
