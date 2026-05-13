"""Python-level profiler wrapper with context manager and reporting utilities."""
import contextlib
import json

try:
    from . import _novatorch_C as _C

    def get_profiler():
        """Return the global Profiler singleton."""
        return _C.Profiler.instance()

    @contextlib.contextmanager
    def profile(name: str = ""):
        """Context manager: enable profiling for a block, disable after.

        Example:
            with tc.profiler.profile():
                loss = model(x)
                loss.backward()
            tc.profiler.report()
        """
        p = _C.Profiler.instance()
        p.enable()
        try:
            yield p
        finally:
            p.disable()

    def report():
        """Print the profiler report to stdout."""
        _C.Profiler.instance().print_report()

    def to_dict() -> dict:
        """Return profiler data as a Python dict (parsed from JSON)."""
        return json.loads(_C.Profiler.instance().to_json())

    def step_records() -> list:
        """Return recorded training steps as a list of dicts."""
        return _C.Profiler.instance().step_records()

    def reset():
        """Clear all profiling records."""
        _C.Profiler.instance().reset()

    __all__ = [
        "get_profiler", "profile", "report",
        "to_dict", "step_records", "reset",
    ]

except (ImportError, Exception):
    pass
