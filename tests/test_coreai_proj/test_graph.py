import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from deep_jit.coreai import Graph

np = pytest.importorskip("numpy")


def example():
    return Graph("add", None, {"rev": 1}, {"x": {"shape": [1, -1]}},
                 {"main": {}}, {"w": np.arange(6).reshape(2, 3).T},
                 static_shapes={"main": {"a": {"x": [1, 4]}, "b": {"x": [1, 5]}}})


def test_frozen():
    g = example()
    frozen = g.freeze()
    source, w = frozen.snapshot()
    assert set(json.loads(source)["entries"]) == {"main_a", "main_b"}
    with pytest.raises(ValueError):
        w["w"].flags.writeable = True
    with pytest.raises(TypeError):
        w["w"] = np.ones(3)
    g.weights["w"][:] = 0
    g.dependencies["rev"] += 1
    assert w["w"].reshape(6).shape == (6,)
    src, again = frozen.snapshot()
    assert src == source and src != g.snapshot()[0]
    assert np.shares_memory(again["w"], w["w"])
    np.testing.assert_array_equal(again["w"], np.arange(6).reshape(2, 3).T)


@pytest.mark.parametrize("cfg", [{"wrong": {}}, {"main": {}}, {"main": {"bogus!": {"x": [1, 3]}}},
                                {"main": {"a": {"x": [1, 0]}}}, {"main": {"a": {"x": [2, 3]}}}])
def test_bad_shapes(cfg):
    with pytest.raises(ValueError):
        replace(example(), static_shapes=cfg).freeze()


def test_entry_isolation():
    pytest.importorskip("coreai")
    from deep_jit.coreai._bridge import Executable
    def load(name):
        if name == "main_b":
            raise RuntimeError("unavailable")
        return SimpleNamespace(desc=SimpleNamespace(state_names=[]))
    e = Executable(SimpleNamespace(load_function=load), json.loads(example().snapshot()[0]), "auto")
    assert e.function("main_a")
    with pytest.raises(RuntimeError, match="unavailable"):
        e.function("main_b")


def test_scalar_type_identity():
    ml = pytest.importorskip("ml_dtypes")
    def source(dtype):
        return replace(example(), weights={"w": np.zeros(2, dtype)}).snapshot()[0]
    assert source(ml.int4) != source(ml.uint4)
