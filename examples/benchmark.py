"""
Micro-benchmarks for the novatorch kernels.

    python examples/benchmark.py
    python examples/benchmark.py --compare-torch     # if PyTorch is installed

Reports achieved GFLOP/s or GB/s per op. Timings exclude a warm-up pass and
synchronize the device around each measurement.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import novatorch as nt


def bench(fn, iters=50, warmup=10):
    """Return the median wall-clock time per iteration in seconds."""
    for _ in range(warmup):
        fn()
    nt.synchronize()
    samples = []
    for _ in range(iters):
        start = time.perf_counter()
        fn()
        nt.synchronize()
        samples.append(time.perf_counter() - start)
    return float(np.median(samples))


def measure_allocation(fn):
    """Bytes still held by the tensors `fn` produces (including saved activations)."""
    nt.synchronize()
    nt.empty_cache()
    before = nt.cuda_memory_stats(0)["current_bytes"]
    result = fn()          # noqa: F841 - kept alive on purpose
    nt.synchronize()
    used = nt.cuda_memory_stats(0)["current_bytes"] - before
    del result
    return max(used, 0)


def row(label, seconds, flops=None, bytes_moved=None):
    rate = ""
    if flops:
        rate = f"{flops / seconds / 1e9:10.1f} GFLOP/s"
    elif bytes_moved:
        rate = f"{bytes_moved / seconds / 1e9:10.1f} GB/s"
    print(f"  {label:<38} {seconds * 1e3:9.3f} ms {rate}")


def benchmark_gemm():
    print("\nmatmul (float32)")
    for n in (256, 512, 1024, 2048):
        a, b = nt.randn(n, n), nt.randn(n, n)
        seconds = bench(lambda: a @ b, iters=20)
        row(f"{n}x{n} @ {n}x{n}", seconds, flops=2.0 * n ** 3)


def benchmark_elementwise():
    print("\nelementwise (float32)")
    n = 1 << 24
    x, y = nt.randn(n), nt.randn(n)
    row("add    2^24", bench(lambda: x + y), bytes_moved=3 * 4 * n)
    row("mul    2^24", bench(lambda: x * y), bytes_moved=3 * 4 * n)
    row("gelu   2^24", bench(lambda: nt.gelu(x)), bytes_moved=2 * 4 * n)
    row("sum    2^24", bench(lambda: x.sum()), bytes_moved=4 * n)


def benchmark_softmax():
    print("\nsoftmax (rows x 4096)")
    for rows in (1024, 4096):
        x = nt.randn(rows, 4096)
        row(f"{rows}x4096", bench(lambda: nt.softmax(x, 1)), bytes_moved=2 * 4 * rows * 4096)


def benchmark_conv():
    print("\nconv2d 3x3")
    for batch, channels, size in ((32, 32, 32), (64, 64, 16)):
        x = nt.randn(batch, channels, size, size)
        w = nt.randn(channels, channels, 3, 3)
        flops = 2.0 * batch * channels * channels * 9 * size * size
        row(f"[{batch},{channels},{size},{size}] k3",
            bench(lambda: nt.functional.conv2d(x, w, None, 1, 1), iters=20), flops=flops)


def benchmark_attention():
    """Composed path (differentiable) vs the fused inference kernel.

    The fused kernel never materializes the seq x seq score matrix, so its
    memory footprint is flat in the sequence length; the composed path is
    faster here because it runs on the tiled GEMM, but allocates O(seq^2).
    """
    print("\ncausal attention [2, 8, seq, 64]")
    for seq in (128, 512, 1024):
        q, k, v = (nt.randn(2, 8, seq, 64) for _ in range(3))
        flops = 4.0 * 2 * 8 * seq * seq * 64

        # requires_grad forces the matmul + softmax path that autograd needs
        qg = q.clone()
        qg.requires_grad = True
        with nt.no_grad():
            row(f"flash (inference) seq={seq}",
                bench(lambda: nt.functional.flash_attention(q, k, v, True), iters=20),
                flops=flops)
        row(f"composed (autograd) seq={seq}",
            bench(lambda: nt.functional.scaled_dot_product_attention(qg, k, v, True), iters=20),
            flops=flops)

        flash_mem = measure_allocation(
            lambda: nt.functional.flash_attention(q, k, v, True))
        composed_mem = measure_allocation(
            lambda: nt.functional.scaled_dot_product_attention(qg, k, v, True))
        print(f"  {'  live memory: flash ' + f'{flash_mem / 1e6:.1f} MB':<38} "
              f"composed {composed_mem / 1e6:.1f} MB")


def benchmark_training_step():
    print("\ntraining step (MLP 1024-1024-1024, batch 256)")
    model = nt.nn.Sequential(nt.Linear(1024, 1024), nt.ReLU(), nt.Linear(1024, 1024))
    opt = nt.Adam(model.parameters(), lr=1e-3)
    loss_fn = nt.CrossEntropyLoss()
    x = nt.randn(256, 1024)
    y = nt.randint(0, 1024, [256])

    def step():
        loss = loss_fn(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()

    seconds = bench(step, iters=30)
    row("forward + backward + update", seconds)
    print(f"  {'throughput':<38} {256 / seconds:9.0f} samples/s")


def compare_torch():
    try:
        import torch
    except ImportError:
        print("\nPyTorch is not installed, skipping comparison")
        return
    print("\nnovatorch vs PyTorch (matmul, float32)")
    for n in (512, 1024, 2048):
        a, b = nt.randn(n, n), nt.randn(n, n)
        ours = bench(lambda: a @ b, iters=20)

        ta = torch.randn(n, n, device="cuda")
        tb = torch.randn(n, n, device="cuda")

        def torch_step():
            torch.mm(ta, tb)
            torch.cuda.synchronize()

        for _ in range(10):
            torch_step()
        samples = []
        for _ in range(20):
            start = time.perf_counter()
            torch_step()
            samples.append(time.perf_counter() - start)
        theirs = float(np.median(samples))
        flops = 2.0 * n ** 3
        print(f"  {n:5d}: novatorch {flops / ours / 1e9:8.1f} GFLOP/s   "
              f"torch {flops / theirs / 1e9:8.1f} GFLOP/s   "
              f"ratio {theirs / ours:.2f}x")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare-torch", action="store_true")
    args = parser.parse_args()

    if not nt.cuda_available():
        print("This benchmark needs a CUDA GPU.")
        return 1

    props = nt.device_properties(0)
    print(f"novatorch {nt.__version__}  device: {props['name']}  "
          f"sm_{props['compute_capability']}  {props['sm_count']} SMs  "
          f"{props['total_memory'] / 1e9:.1f} GB")

    benchmark_gemm()
    benchmark_elementwise()
    benchmark_softmax()
    benchmark_conv()
    benchmark_attention()
    benchmark_training_step()
    if args.compare_torch:
        compare_torch()

    print(f"\npeak GPU memory: {nt.cuda_memory_stats(0)['peak_bytes'] / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
