import asyncio
import subprocess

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
