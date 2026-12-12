from __future__ import annotations
import time
from contextlib import contextmanager
import numpy as np


@contextmanager
def timer():
    t = {"s": 0.0}
    t0 = time.perf_counter()
    try:
        yield t
    finally:
        t["s"] = time.perf_counter() - t0


def to_rgb(frame_bgr: np.ndarray) -> np.ndarray:
    return frame_bgr[..., ::-1]
