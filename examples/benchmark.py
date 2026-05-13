"""
TitanCore Benchmark Suite
Compares TitanCore vs PyTorch on key ops.

Usage:
    python examples/benchmark.py
"""
import sys, time
sys.path.insert(0, ".")

import numpy as np

def bench_titancore():
    """Benchmark TitanCore tensor ops."""
    import titancore as tc

    results = {}
    WARMUP  = 5
    RUNS    = 20

    print("Benchmarking TitanCore...")

    # MatMul 1024x1024
    M, N, K = 1024, 1024, 1024
    A = tc.Tensor.randn([M, K])
    B = tc.Tensor.randn([K, N])
    for _ in range(WARMUP):
        C = A.matmul(B)
        tc.synchronize()

    t0 = time.perf_counter()
    for _ in range(RUNS):
        C = A.matmul(B)
    tc.synchronize()
    dt = (time.perf_counter() - t0) / RUNS
    flops = 2 * M * N * K
    results["matmul_1024"] = {"ms": dt * 1000, "TFLOPS": flops / dt / 1e12}

    # Softmax
    x = tc.Tensor.randn([1024, 4096])
    for _ in range(WARMUP):
        y = tc.functional.softmax(x, -1)
        tc.synchronize()

    t0 = time.perf_counter()
    for _ in range(RUNS):
        y = tc.functional.softmax(x, -1)
    tc.synchronize()
    dt = (time.perf_counter() - t0) / RUNS
    results["softmax_1024x4096"] = {"ms": dt * 1000}

    # FlashAttention
    B_fa, H, S, D = 4, 8, 512, 64
    Q = tc.Tensor.randn([B_fa, H, S, D])
    K_t = tc.Tensor.randn([B_fa, H, S, D])
    V = tc.Tensor.randn([B_fa, H, S, D])
    mha = tc.MultiHeadAttention(H * D, H, use_flash=True)
    mha.cuda()
    x_mha = tc.Tensor.randn([B_fa, S, H * D])
    for _ in range(WARMUP):
        out = mha(x_mha)
        tc.synchronize()

    t0 = time.perf_counter()
    for _ in range(RUNS):
        out = mha(x_mha)
    tc.synchronize()
    dt = (time.perf_counter() - t0) / RUNS
    results[f"flash_attn_{S}seq_{H}heads"] = {"ms": dt * 1000}

    return results


def bench_pytorch():
    """Benchmark PyTorch for comparison."""
    try:
        import torch
        import torch.nn as torchnn
    except ImportError:
        print("PyTorch not installed - skipping comparison")
        return {}

    results = {}
    WARMUP, RUNS = 5, 20
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("Benchmarking PyTorch...")

    # MatMul
    M, N, K = 1024, 1024, 1024
    A = torch.randn(M, K, device=device)
    B = torch.randn(K, N, device=device)
    for _ in range(WARMUP):
        C = torch.mm(A, B)
        if device == "cuda": torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(RUNS):
        C = torch.mm(A, B)
    if device == "cuda": torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / RUNS
    flops = 2 * M * N * K
    results["matmul_1024"] = {"ms": dt * 1000, "TFLOPS": flops / dt / 1e12}

    # Softmax
    x = torch.randn(1024, 4096, device=device)
    for _ in range(WARMUP):
        y = torch.nn.functional.softmax(x, -1)
        if device == "cuda": torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(RUNS):
        y = torch.nn.functional.softmax(x, -1)
    if device == "cuda": torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / RUNS
    results["softmax_1024x4096"] = {"ms": dt * 1000}

    # Multi-Head Attention
    B_fa, H, S, D = 4, 8, 512, 64
    mha_pt = torchnn.MultiheadAttention(H * D, H, batch_first=True).to(device)
    x_mha  = torch.randn(B_fa, S, H * D, device=device)
    for _ in range(WARMUP):
        out, _ = mha_pt(x_mha, x_mha, x_mha)
        if device == "cuda": torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(RUNS):
        out, _ = mha_pt(x_mha, x_mha, x_mha)
    if device == "cuda": torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / RUNS
    results[f"flash_attn_{S}seq_{H}heads"] = {"ms": dt * 1000}

    return results


def print_comparison(tc_res, pt_res):
    print("\n" + "=" * 70)
    print("Benchmark Results: TitanCore vs PyTorch")
    print("=" * 70)
    print(f"{'Operation':<35} {'TitanCore':>12} {'PyTorch':>12} {'Speedup':>10}")
    print("-" * 70)

    for key in tc_res:
        tc_ms = tc_res[key]["ms"]
        pt_ms = pt_res.get(key, {}).get("ms", None)
        speedup = pt_ms / tc_ms if pt_ms else float("nan")
        tflops  = tc_res[key].get("TFLOPS", "")
        tflops_str = f" ({tflops:.2f}T)" if tflops else ""

        pt_str = f"{pt_ms:.3f}ms" if pt_ms else "N/A"
        print(f"{key:<35} {tc_ms:>10.3f}ms {pt_str:>12} {speedup:>8.2f}x")

    print("=" * 70)


if __name__ == "__main__":
    print("TitanCore Benchmark Suite")
    print("-" * 40)

    try:
        tc_results = bench_titancore()
    except Exception as e:
        print(f"TitanCore benchmark failed: {e}")
        tc_results = {}

    pt_results = bench_pytorch()

    if tc_results:
        print_comparison(tc_results, pt_results)
    else:
        print("\nBuild TitanCore first to run benchmarks.")
        print("See README.md for build instructions.")
