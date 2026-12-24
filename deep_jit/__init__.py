"""DeepJIT optional Python frontends."""


def __getattr__(name):
    if name == "Engine":
        from .adaptive.engine import Engine
        return Engine
    raise AttributeError(name)
