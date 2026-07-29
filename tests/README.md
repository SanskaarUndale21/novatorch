# tests/

Two suites: one in C++ against the core engine, one in Python against the whole
stack. Both are self-contained and exit non-zero on failure.

## Files

### `test_tensor_cpp.cpp`
Links directly against `novatorch_cuda`, so it tests the engine without going
through pybind11.

```bash
cmake --build build --config Release --target test_tensor
./build/Release/test_tensor.exe        # Linux: ./build/test_tensor
```

Covers: tensor creation and shapes, strided views (`transpose`, `slice`,
`expand`, `cat`), broadcasting, GEMM against a CPU reference (including the
128x128 blocked path), autograd (accumulation, diamond graphs, matmul
gradients), and numeric gradient checks for ~20 ops including conv2d, pooling,
attention, layer norm and the losses.

The gradient checks compare analytic gradients with central differences
(`f(x+h) - f(x-h)) / 2h`) and fail if any element differs by more than the
tolerance.

### `test_framework.py`
The Python suite, 25 groups:

```bash
python tests/test_framework.py       # standalone runner
pytest tests/test_framework.py -v    # or via pytest
```

- tensor creation, ops, broadcasting, views, reductions, matmul (2-D, batched,
  N-D)
- autograd basics and numeric gradient checks for the elementwise ops, the
  normalizations and every loss
- layer behaviour: `Linear` against an explicit `x @ W.T + b`, `Conv2d` against a
  four-loop numpy convolution, pooling against hand-computed values, the
  normalizations' output statistics, embedding scatter gradients, dropout
  keep-rate
- **convergence**: every optimizer must fit `y = 2x + 1` to a loss below `1e-3`,
  and an MLP must reach >98% accuracy on two separated gaussian blobs
- schedulers, gradient clipping, save/load round trips, the data loader, the JIT
  compiler, flash attention against the reference implementation, and a GPT that
  has to overfit a single batch

## Adding a test

Add a `test_*` function to `test_framework.py`; the runner picks it up
automatically. Prefer asserting against an independent reference (numpy, a
closed-form value, or a numeric gradient) rather than against the framework's
own output.

## Requirements

A CUDA GPU. The ops are GPU-only by design, so there is no CPU-only test path;
`pytest` will error rather than silently skip if no device is present.
