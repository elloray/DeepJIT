"""Standalone SDK probe. Run save and run in separate processes."""
import asyncio
from pathlib import Path
import sys
from typing import Annotated

import numpy as np
from coreai import authoring as ai, runtime as rt


def save(path):
    with ai.Module.create() as module:
        @ai.graph
        def main(x: Annotated[ai.Value, ai.TensorType((4,), np.float32)]
                 ) -> Annotated[ai.Value, ai.TensorType((4,), np.float32, name="y")]:
            return ai.add(x, x)

    ai.AIProgram(module).save_asset(path)


async def run(path):
    model = await rt.AIModel.load(path)
    fn = model.load_function("main")
    x = np.arange(4, dtype=np.float32)
    y = (await fn({"x": rt.NDArray(x)}))["y"].numpy()
    np.testing.assert_array_equal(y, 2 * x)
    print("main", y)


if __name__ == "__main__":
    path = Path(sys.argv[2])
    if sys.argv[1] == "save":
        save(path)
    else:
        asyncio.run(run(path))
