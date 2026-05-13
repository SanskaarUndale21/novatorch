"""
Demonstrate JIT CUDA kernel compilation.

Usage:
    python examples/jit_demo.py
"""
import sys
sys.path.insert(0, ".")

import novatorch as tc


def main():
    print("=" * 60)
    print("novatorch JIT Kernel Compiler Demo")
    print("=" * 60)

    if not tc.cuda_available():
        print("CUDA not available - JIT demo requires GPU")
        return

    jit = tc.JITCompiler.instance()

    # Create test tensors
    n = 1024 * 1024
    x = tc.Tensor.randn([n])
    b = tc.Tensor.ones([n]) * 0.5

    print("\n1. Fused relu(add(x, b))")
    result1 = jit.execute("relu(add(x, b))", {"x": x, "b": b})
    print(f"   Input  x: mean={x.mean().item():.4f}")
    print(f"   Input  b: mean={b.mean().item():.4f}")
    print(f"   Output:   mean={result1.mean().item():.4f}")

    print("\n2. Fused gelu(mul(x, 2.0))")
    result2 = jit.execute("gelu(mul(x, 2.0))", {"x": x})
    print(f"   Output:   mean={result2.mean().item():.4f}")

    print("\n3. Fused sigmoid(add(x, b))")
    result3 = jit.execute("sigmoid(add(x, b))", {"x": x, "b": b})
    print(f"   Output:   mean={result3.mean().item():.4f}")

    print("\n4. Complex: relu(add(mul(x, 2.0), b))")
    result4 = jit.execute("relu(add(mul(x, 2.0), b))", {"x": x, "b": b})
    print(f"   Output:   mean={result4.mean().item():.4f}")

    print("\nJIT compilation cache: kernels compiled and cached for reuse")
    print("\nAll JIT kernels compiled and executed successfully!")


if __name__ == "__main__":
    main()
