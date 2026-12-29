"""Lazy model loading with one heavy model group resident at a time."""
import gc
import threading
import time

import torch

from . import config

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
lock = threading.RLock()  # MPS is not safe for concurrent inference here
_loaded = {}
load_seconds = {}
timings = {}
errors = {}


def release(keep=()):
    for name in [n for n in _loaded if n not in keep]:
        del _loaded[name]
    gc.collect()
    if DEVICE == "mps":
        torch.mps.empty_cache()
    try:
        import mlx.core as mx
        mx.clear_cache()
    except Exception:
        pass


def get(name, loader, group=None):
    """Return a cached model, unloading models that are not in the same group."""
    if name not in _loaded:
        release(keep=group or ())
        start = time.perf_counter()
        try:
            _loaded[name] = loader()
        except Exception as error:
            errors[name] = f"{type(error).__name__}: {error}"[:300]
            raise RuntimeError(f"Model '{name}' ({config.MODELS.get(name, name)}) could not load: {errors[name]}. "
                               "Run scripts/install_models.py.") from error
        errors.pop(name, None)
        load_seconds[name] = round(time.perf_counter() - start, 2)
    return _loaded[name]


class timed:
    def __init__(self, key, frames=1):
        self.key, self.frames = key, frames

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        if DEVICE == "mps":
            torch.mps.synchronize()
        self.seconds = time.perf_counter() - self.start
        timings[self.key] = {"seconds": round(self.seconds, 3), "frames": self.frames,
                             "ms_per_frame": round(1000 * self.seconds / max(self.frames, 1), 1)}


def stats():
    memory = {}
    if DEVICE == "mps":
        memory = {"allocated_gb": round(torch.mps.current_allocated_memory() / 1e9, 2),
                  "driver_gb": round(torch.mps.driver_allocated_memory() / 1e9, 2),
                  "recommended_max_gb": round(torch.mps.recommended_max_memory() / 1e9, 2)}
    return {"device": DEVICE, "loaded": list(_loaded), "load_seconds": load_seconds,
            "timings": timings, "errors": errors, "memory": memory}
