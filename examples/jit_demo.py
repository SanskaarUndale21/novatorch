"""
JIT-compiled fused elementwise kernels.

    python examples/jit_demo.py

An expression string is parsed, lowered to CUDA C, compiled with NVRTC and
cached. Fusing a chain of elementwise ops into one kernel removes the
intermediate round trips to global memory.
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import novatorch as nt


def timed(fn, iters=100, warmup=20):
    for _ in range(warmup):
        fn()
    nt.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    nt.synchronize()
    return (time.perf_counter() - start) / iters


def main():
    if not nt.cuda_available():
        print("This example needs a CUDA GPU.")
        return 1

    n = 1 << 24
    x = nt.randn(n)
    y = nt.randn(n)
    b = nt.randn(n)

    print(f"novatorch {nt.__version__} JIT demo, {n:,} elements\n")

    # ---- correctness ----
    fused = nt.jit.execute("relu(add(mul(x, y), b))", x=x, y=y, b=b)
    eager = nt.relu(x * y + b)
    diff = (fused - eager).abs().max().item()
    print(f"max |jit - eager| = {diff:.3e}")

    # ---- speed ----
    kernel = nt.jit.compile("relu(add(mul(x, y), b))")
    t_jit = timed(lambda: kernel(x=x, y=y, b=b))
    t_eager = timed(lambda: nt.relu(x * y + b))
    bytes_moved = 4 * n * 4  # 3 reads + 1 write
    print(f"\neager  (3 kernels): {t_eager * 1e3:7.3f} ms  "
          f"{bytes_moved / t_eager / 1e9:6.1f} GB/s")
    print(f"fused  (1 kernel):  {t_jit * 1e3:7.3f} ms  "
          f"{bytes_moved / t_jit / 1e9:6.1f} GB/s")
    print(f"speedup: {t_eager / t_jit:.2f}x")

    # ---- a few more expressions ----
    print("\nother expressions:")
    for expr, reference in [
        ("gelu(x)", lambda: nt.gelu(x)),
        ("mul(sigmoid(x), y)", lambda: nt.sigmoid(x) * y),
        ("add(mul(x, x), mul(y, y))", lambda: x * x + y * y),
        ("max(x, y)", lambda: x.maximum(y)),
    ]:
        out = nt.jit.execute(expr, x=x, y=y)
        err = (out - reference()).abs().max().item()
        print(f"  {expr:<28} max error {err:.3e}")

    print("\nkernels are cached by expression text; the second call is a hash lookup.")
    nt.jit.clear_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())
