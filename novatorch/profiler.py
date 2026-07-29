"""Profiling helpers.

    with nt.profiler.profile():
        loss = model(x)
        loss.backward()
    nt.profiler.report()

Kernel timings come from NOVATORCH_PROFILE scopes inside the C++ layer; training
metrics are pushed with record_step() and read back by the dashboard.
"""
import contextlib
import json
import time

from . import _novatorch_C as _C

__all__ = [
    "get_profiler", "profile", "report", "to_dict", "step_records",
    "record_step", "reset", "gpu_stats", "timer",
]


def get_profiler():
    """The global profiler singleton."""
    return _C.Profiler.instance()


@contextlib.contextmanager
def profile():
    """Enable kernel profiling inside the block."""
    p = _C.Profiler.instance()
    p.enable()
    try:
        yield p
    finally:
        p.disable()


@contextlib.contextmanager
def timer(label="block", sync=True):
    """Wall-clock timing of a block, with an optional device sync first."""
    if sync:
        _C.synchronize()
    start = time.perf_counter()
    yield
    if sync:
        _C.synchronize()
    print(f"[novatorch] {label}: {(time.perf_counter() - start) * 1e3:.3f} ms")


def report():
    _C.Profiler.instance().print_report()


def to_dict() -> dict:
    return json.loads(_C.Profiler.instance().to_json())


def step_records() -> list:
    return _C.Profiler.instance().step_records()


def record_step(loss, lr, throughput=0.0):
    _C.Profiler.instance().record_step(float(loss), float(lr), float(throughput))


def reset():
    _C.Profiler.instance().reset()


def gpu_stats(device: int = 0) -> dict:
    """VRAM usage and device metadata for the dashboard."""
    sample = _C.Profiler.instance().sample_gpu(device)
    sample.update(_C.device_properties(device))
    sample.update(_C.cuda_memory_stats(device))
    return sample
