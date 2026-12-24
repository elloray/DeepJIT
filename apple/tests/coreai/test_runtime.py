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


def test_partial_shape_family_and_descriptor():
    from examples.coreai.probes import graph as probe_graph

    async def run():
        j = Runtime(device="gpu")
        shape = lambda n: (1, 32, 1, n)
        g = probe_graph("twice", shape(-1), static_shapes={
            "main": {f"s{n}": {"x": shape(n)} for n in (31, 33)}})
        # Fault injection at the SDK boundary. The asset lacks this declared entry.
        g.entries["absent"] = {}
        k, _ = await j.compile(g.freeze())
        assert set(j.entry_errors(k)) == {"absent"}
        with pytest.raises(RuntimeError, match="absent"):
            j.require(k, "main_s31", "absent")
        j.require(k, "main_s31", "main_s33")
        for n in (31, 33):
            name = f"main_s{n}"
            x = np.arange(64*n, dtype=np.int16).reshape(shape(2*n)).astype(np.float16)[..., ::-2]
            b = j.bind(k, {"x": x}, mode="descriptor", entry=name)["x"]
            assert b.packed
            out = await j.launch(k, {"x": b.value}, entry=name)
            np.testing.assert_array_equal(out["y"].numpy(), x+x)

    asyncio.run(run())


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
        jit = Runtime(device="ane", invalidate_ane_cache=True)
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
