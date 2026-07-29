"""JIT-compiled fused elementwise kernels.

An expression string is parsed into an AST, lowered to CUDA C, compiled with
NVRTC and cached by expression text:

    out = nt.jit.execute("relu(add(mul(x, w), b))", x=x, w=w, b=b)

Supported calls: add, sub, mul, div, max, min (binary) and
relu, gelu, silu, sigmoid, tanh, exp, log, sqrt, abs, neg (unary).
All inputs must be float32, contiguous, on the GPU and the same size.
JIT kernels run forward only: they do not build an autograd graph.
"""
from . import _novatorch_C as _C

__all__ = ["execute", "compile", "clear_cache", "compiler"]


def compiler():
    """The process-wide JIT compiler instance."""
    return _C.JITCompiler.instance()


def execute(expr: str, **inputs):
    """Compile (or reuse) `expr` and run it over the named tensors."""
    return _C.JITCompiler.instance().execute(expr, inputs)


def compile(expr: str):
    """Return a callable that evaluates `expr` for the given named tensors."""
    def _kernel(**inputs):
        return _C.JITCompiler.instance().execute(expr, inputs)

    _kernel.__name__ = "jit_" + "".join(c if c.isalnum() else "_" for c in expr)
    _kernel.__doc__ = f"JIT kernel for: {expr}"
    return _kernel


def clear_cache():
    """Drop every compiled kernel and unload its module."""
    _C.JITCompiler.instance().clear_cache()
