import asyncio
import subprocess
import sys
from types import SimpleNamespace

import pytest

from deep_jit.coreai import recovery as r


def fail():
    raise r.FunctionLoadError("decode", "Foundation._GenericObjCError code 0")


def test_retry_limit_and_gate(monkeypatch, tmp_path):
    primes = []
    monkeypatch.setattr(r, "_prime", lambda path, scratch: primes.append((path, scratch)))
    with pytest.raises(r.FunctionLoadError):
        r.open_functions("ane", "k", fail)
    with r.scope(tmp_path):
        for d in ("default", "cpu", "gpu", "auto"):
            with pytest.raises(r.FunctionLoadError):
                r.open_functions(d, "k", fail)
        with pytest.raises(RuntimeError, match="ANE reopen failed"):
            r.open_functions("ane", "k", fail)
        with pytest.raises(r.FunctionLoadError):
            r.open_functions("ane", "k", fail)
    assert primes == [("k", tmp_path)]


def test_reopen_in_caller_context(monkeypatch, tmp_path):
    primes = []
    monkeypatch.setattr(r, "_prime", lambda a, b: primes.append(a))

    async def open_one(name):
        calls = iter((False, True))

        def load():
            return name if next(calls) else fail()

        with r.scope(tmp_path):
            kernel, info = await asyncio.to_thread(r.open_functions, "ane", name, load)
            assert kernel == name and info["entry"] == "decode" and info["recovery_ms"] >= 0

    async def run():
        await asyncio.gather(open_one("a"), open_one("b"))

    asyncio.run(run())
    assert sorted(primes) == ["a", "b"]


def test_ordinary_errors_and_helper_timeout(monkeypatch, tmp_path):
    def timeout(*args):
        raise subprocess.TimeoutExpired("prime", 60)

    monkeypatch.setattr(r, "_prime", timeout)
    with r.scope(tmp_path):
        for error in [ValueError("asset"), RuntimeError("model"), r.FunctionLoadError("main", "no memory")]:
            def bad():
                raise error
            with pytest.raises(type(error)) as e:
                r.open_functions("ane", "k", bad)
            assert e.value is error
        with pytest.raises(RuntimeError, match="timed out"):
            r.open_functions("ane", "k", fail)


@pytest.fixture
def mock_bridge(monkeypatch):
    pytest.importorskip("coreai")
    from deep_jit.coreai import _bridge

    extension = SimpleNamespace(_invalidate_ane_specialization=None)
    monkeypatch.setitem(sys.modules, "_deep_jit_coreai", extension)
    return _bridge, extension


def test_ane_recovery_is_scoped_and_bounded(monkeypatch, tmp_path, mock_bridge):
    bridge, extension = mock_bridge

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
    with pytest.raises(RuntimeError, match="GenericObjCError"):
        bridge._load_locked(path, options, entries, "ane")
    assert events == [("open", path, options), ("resolve", "main")]
    events.clear()
    with r.scope(None, invalidate=True), pytest.raises(RuntimeError, match="re-specialization failed"):
        bridge._load_locked(path, options, entries, "ane")
    attempt = [("open", path, options), ("resolve", "main")]
    assert events == attempt + [("invalidate", str(path))] + attempt

    for device in ("gpu", "auto", "default", "cpu"):
        events.clear()
        with r.scope(None, invalidate=True), pytest.raises(RuntimeError, match="GenericObjCError"):
            bridge._load_locked(path, options, entries, device)
        assert events == attempt

    monkeypatch.setattr(extension, "_invalidate_ane_specialization", lambda _: 9)
    events.clear()
    with r.scope(None, invalidate=True), pytest.raises(RuntimeError, match="invalidation failed: 9"):
        bridge._load_locked(path, options, entries, "ane")
    assert events == attempt


@pytest.mark.parametrize("stage", ["open", "missing", "state", "unrelated"])
def test_other_load_errors_do_not_invalidate(monkeypatch, tmp_path, stage, mock_bridge):
    bridge, extension = mock_bridge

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
    expected = {"missing": KeyError, "state": ValueError}.get(stage, RuntimeError)
    with r.scope(None, invalidate=True), pytest.raises(expected):
        bridge._load_locked(tmp_path, None, {"entries": {"main": {}}}, "ane")


def test_recovery_modes_are_exclusive(tmp_path):
    from deep_jit.coreai import Runtime
    with pytest.raises(ValueError, match="either"):
        Runtime(device="ane", recovery_dir=tmp_path, invalidate_ane_cache=True)
    with pytest.raises(TypeError):
        Runtime(device="ane", invalidate_ane_cache="false")


def test_targeted_retry_once_per_top_level_request(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(r, "_invalidate", seen.append)
    monkeypatch.setattr(r, "_prime", lambda *_: pytest.fail("unexpected prime"))
    calls = iter((False, True))
    with r.scope(None, invalidate=True):
        result, record = r.open_functions("ane", tmp_path, lambda: "ok" if next(calls) else fail())
        assert result == "ok" and record["method"] == "invalidate" and record["entry"] == "decode"
        with pytest.raises(r.FunctionLoadError):
            r.open_functions("ane", tmp_path, fail)
    assert seen == [tmp_path]


@pytest.mark.parametrize("method", ["prime", "invalidate"])
def test_recovery_record_and_entry_isolation(tmp_path, monkeypatch, mock_bridge, method):
    bridge, extension = mock_bridge
    path = tmp_path / "model.aimodel"
    attempts = []
    actions = []
    function = SimpleNamespace(desc=SimpleNamespace(state_names=[]))

    def resolve(name):
        attempts.append(name)
        if len(attempts) == 1 or name == "bad":
            raise RuntimeError("Foundation._GenericObjCError")
        return function

    async def open_model(*args):
        return SimpleNamespace(load_function=resolve)

    monkeypatch.setattr(bridge.rt.AIModel, "load", open_model)
    monkeypatch.setattr(r, "_prime", lambda *_: actions.append("prime"))
    extension._invalidate_ane_specialization = lambda _: actions.append("invalidate") or 0
    scratch = tmp_path if method == "prime" else None
    with r.scope(scratch, invalidate=method == "invalidate"):
        kernel = bridge._load_locked(path, None, {"entries": {"main": {}}}, "ane")
        assert kernel.recovered and kernel.recovery["method"] == method
        assert kernel.function("main") is function
    with r.scope(scratch, invalidate=method == "invalidate"):
        family = {"entries": {"bad": {}, "ok": {}}, "static_shapes": {"main": {}}}
        kernel = bridge._load_locked(path, None, family, "ane")
        assert not kernel.recovered and kernel.recovery is None
        assert "bad" in kernel.errors and kernel.function("ok") is function
    assert actions == [method]
    assert attempts == ["main", "main", "bad", "ok"]


@pytest.mark.parametrize("mixed", [False, True])
def test_whole_shape_family_requires_matching_errors(tmp_path, monkeypatch, mock_bridge, mixed):
    bridge, extension = mock_bridge
    calls = []

    def resolve(name):
        if mixed and name == "other":
            raise KeyError(name)
        raise RuntimeError("Foundation._GenericObjCError")

    async def open_model(*args):
        return SimpleNamespace(load_function=resolve)

    monkeypatch.setattr(bridge.rt.AIModel, "load", open_model)
    extension._invalidate_ane_specialization = lambda p: calls.append(p) or 0
    family = {"entries": {"bad": {}, "other": {}}, "static_shapes": {"main": {}}}
    path = tmp_path / "model.aimodel"
    with r.scope(None, invalidate=True), pytest.raises(RuntimeError):
        bridge._load_locked(path, None, family, "ane")
    assert calls == ([] if mixed else [str(path)])
