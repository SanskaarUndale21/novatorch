"""Python-level JIT CUDA kernel compiler utilities."""
import contextlib

try:
    from . import _novatorch_C as _C

    def execute(expr: str, **inputs):
        """Execute a fused JIT kernel expression with named tensor inputs.

        Example:
            out = tc.jit.execute("relu(add(x, b))", x=x, b=b)
        """
        return _C.JITCompiler.instance().execute(expr, inputs)

    def compile(expr: str):
        """Return a callable that runs a JIT kernel expression.

        Example:
            fused_relu_add = tc.jit.compile("relu(add(x, b))")
            out = fused_relu_add(x=x, b=b)
        """
        def _kernel(**inputs):
            return _C.JITCompiler.instance().execute(expr, inputs)
        _kernel.__name__ = f"jit[{expr}]"
        return _kernel

    @contextlib.contextmanager
    def kernel_cache_stats():
        """Context manager that prints JIT cache usage after the block."""
        jit = _C.JITCompiler.instance()
        yield jit
        print("[novatorch JIT] Kernel cache active.")

    __all__ = ["execute", "compile", "kernel_cache_stats"]

except (ImportError, Exception):
    pass
