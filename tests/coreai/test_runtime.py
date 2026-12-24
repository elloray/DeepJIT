import asyncio
from dataclasses import replace
import json
import os
import subprocess
import sys

import pytest

pytest.importorskip("_deep_jit_coreai")
import numpy as np
from deep_jit.coreai import Runtime
from examples.coreai.basic import graph


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("COREAI_JIT_CACHE_DIR", str(tmp_path))


def test_cache(tmp_path):
    async def run():
        g = graph()
        jit = Runtime(extra_signature="test")
        path, origin = await jit.compile_without_load(g, extra_meta={"task": 1})
        assert origin == "build"
        assert json.loads((path / "meta.json").read_text())["extra"]["task"] == 1
        loaded = await jit.load(path)
        kernel, origin = await jit.compile(g)
        assert origin == "disk" and kernel.path == loaded.path
        assert await jit.compile(g) == (kernel, "memory")
        for k in (loaded, kernel):
            x = np.arange(4, dtype=np.float32)
            y = (await jit.launch(k, {"x": x}))["y"].numpy()
            np.testing.assert_array_equal(y, x + 1)
        with pytest.raises(KeyError):
            await jit.launch(kernel, {"x": x}, entry="missing")
        paths = {path}
        for change in (graph(8), graph(bias=2), replace(g, id="new"),
                       replace(g, dependencies={"version": "2"})):
            paths.add((await jit.compile_without_load(change))[0])
        paths.add((await jit.compile_without_load(g, options={"scale": 3}))[0])
        paths.add((await Runtime().compile_without_load(g))[0])
        assert len(paths) == 7
        (path / "model.aimodel" / "main.mlirb").write_bytes(b"bad")
        with pytest.raises(ValueError, match="corrupt"):
            await jit.load(path)
        with pytest.raises(ValueError, match="corrupt"):
            await jit.compile_without_load(g)

    asyncio.run(run())


def test_preferences():
    async def run():
        gpu = Runtime(device="gpu")
        ane = Runtime(device="ane")
        a, b = await asyncio.gather(gpu.compile(graph()), ane.compile(graph()))
        assert a[0].device == "gpu" and b[0].device == "ane"
        assert a[0].path == b[0].path and a[0] is not b[0]
    asyncio.run(run())


def test_failure_then_concurrent_retry(tmp_path):
    async def run():
        jit, g = Runtime(), graph()
        with pytest.raises(TypeError, match="builder"):
            await jit.compile(replace(g, builder=lambda *_: None))
        assert not list(tmp_path.rglob(".committed"))
        kernels = await asyncio.gather(*(jit.compile(g) for _ in range(8)))
        assert len({k.path for k, _ in kernels}) == 1
        assert sorted(s for _, s in kernels) == ["build"] + ["memory"] * 7
    asyncio.run(run())


def test_restart_and_process_race(tmp_path):
    code = """
import asyncio
import os
from examples.coreai.basic import Runtime, graph
async def run():
    g = graph()
    if os.getenv("NO_BUILD"):
        g.builder = None
    kernel, source = await Runtime().compile(g)
    print(source)
asyncio.run(run())
"""
    args = [sys.executable, "-c", code]
    workers = [subprocess.Popen(args, stdout=subprocess.PIPE) for _ in range(2)]
    for p in workers:
        p.communicate(timeout=60)
        assert p.returncode == 0
    assert len(list(tmp_path.rglob(".committed"))) == 1
    assert subprocess.check_output(args, timeout=60, env={**os.environ, "NO_BUILD": "1"}).strip() == b"disk"


def test_dry_run(tmp_path):
    code = """
import asyncio
from examples.coreai.basic import Runtime, graph
async def run():
    jit = Runtime()
    assert await jit.compile(graph()) == (None, "queued")
    del jit
asyncio.run(run())
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=30,
                   env={**os.environ, "COREAI_JIT_DRY_RUN": "1", "COREAI_JIT_COMPILE_THREADS": "1"})
    assert len(list(tmp_path.rglob(".committed"))) == 1


def test_options_and_metadata(monkeypatch):
    monkeypatch.setenv("COREAI_JIT_GRAPH_OPTIONS", '{"scale":2}')
    monkeypatch.setenv("COREAI_JIT_DEVICE", "gpu")

    async def run():
        jit, g = Runtime(), graph()
        k, _ = await jit.compile(g)
        assert k.device == "gpu"
        x = np.arange(4, dtype=np.float32)
        np.testing.assert_array_equal((await jit.launch(k, {"x": x}))["y"].numpy(), x + 2)
        b, _ = await jit.compile(g, options={"scale": 3})
        np.testing.assert_array_equal((await jit.launch(b, {"x": x}))["y"].numpy(), x + 3)
        assert k.path != b.path
        path, origin = await jit.compile_without_load(g)
        assert origin == "disk"
        (path / "meta.json").write_text("{}")
        with pytest.raises(ValueError, match="manifest"):
            await jit.load(path)

    asyncio.run(run())


def test_ane_recovery_is_scoped_and_bounded(monkeypatch, tmp_path):
    import _deep_jit_coreai as extension
    from deep_jit.coreai import _bridge as bridge

    path = tmp_path / "model.aimodel"
    entries = {"entries": {"main": {}}}
    events = []
    options = object()

    class Model:
        def load_function(self, name):
            events.append(("resolve", name))
            raise RuntimeError("Foundation._GenericObjCError 0")

    async def open_model(source, opts):
        events.append(("open", source, opts))
        return Model()

    def invalidate(source):
        events.append(("invalidate", source))
        return 0

    monkeypatch.setattr(extension, "_invalidate_ane_specialization", invalidate)
    monkeypatch.setattr(bridge.rt.AIModel, "load", open_model)
    with pytest.raises(RuntimeError, match="re-specialization failed"):
        bridge._load_locked(path, options, entries, "ane")
    attempt = [("open", path, options), ("resolve", "main")]
    assert events == attempt + [("invalidate", str(path))] + attempt

    for device in ("gpu", "auto"):
        events.clear()
        with pytest.raises(RuntimeError, match="GenericObjCError"):
            bridge._load_locked(path, options, entries, device)
        assert events == attempt

    monkeypatch.setattr(extension, "_invalidate_ane_specialization", lambda _: 9)
    events.clear()
    with pytest.raises(RuntimeError, match="invalidation failed: 9"):
        bridge._load_locked(path, options, entries, "ane")
    assert events == attempt


@pytest.mark.parametrize("stage", ["open", "missing", "state", "unrelated"])
def test_other_load_errors_do_not_invalidate(monkeypatch, tmp_path, stage):
    import _deep_jit_coreai as extension
    from deep_jit.coreai import _bridge as bridge
    from types import SimpleNamespace

    class Model:
        def load_function(self, name):
            if stage == "missing":
                raise KeyError(name)
            if stage == "state":
                return SimpleNamespace(desc=SimpleNamespace(state_names=["kv"]))
            raise RuntimeError("different engine failure")

    async def open_model(*args):
        if stage == "open":
            raise RuntimeError("Foundation._GenericObjCError 0")
        return Model()

    monkeypatch.setattr(extension, "_invalidate_ane_specialization", lambda _: pytest.fail("unexpected eviction"))
    monkeypatch.setattr(bridge.rt.AIModel, "load", open_model)
    with pytest.raises({"missing": KeyError, "state": ValueError}.get(stage, RuntimeError)):
        bridge._load_locked(tmp_path, None, {"entries": {"main": {}}}, "ane")


def test_recover_verified_entry_then_memory_hit(monkeypatch):
    from deep_jit.coreai import _bridge as bridge

    original = bridge.rt.AIModel.load_function
    calls = []

    def fail_once(model, name):
        calls.append(name)
        if len(calls) == 1:
            raise RuntimeError("Foundation._GenericObjCError 0")
        return original(model, name)

    monkeypatch.setattr(bridge.rt.AIModel, "load_function", fail_once)

    async def run():
        g = graph(n=9, bias=17)
        jit = Runtime(device="ane")
        directory, _ = await jit.compile_without_load(g)
        g.builder = None
        k, origin = await jit.compile(g)
        assert k.recovered and k.device == "ane" and origin == "disk"
        assert await jit.compile(g) == (k, "memory")
        x = np.arange(9, dtype=np.float32)
        np.testing.assert_array_equal((await jit.launch(k, {"x": x}))["y"].numpy(), x + 17)
        assert not (await jit.load(directory)).recovered
        assert calls == ["main", "main", "main"]

    asyncio.run(run())
