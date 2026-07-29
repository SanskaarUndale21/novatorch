# novatorch - agent guide

Context for AI coding agents working on this repository. Every directory also
has a README describing its files; read the one next to the code you are
changing.

## Project

A from-scratch CUDA deep learning framework. C++17/CUDA backend, Python
frontend, pybind11 in between.

**Hard constraint:** any change to a `.cpp`, `.cu`, `.cuh` or `.h` file needs a
rebuild before Python sees it:

```bash
cmake --build build --config Release --parallel
```

## Language map

| Python symbol | Implementation |
| --- | --- |
| `nt.Tensor` | `core/tensor.h`, `core/tensor.cu` (storage/views), `core/ops.cu` (math + autograd) |
| `nt.functional.*` | `core/ops.h`, `core/functional.cu` |
| `nt.Linear`, `nt.Conv2d`, ... | `nn/layers/*.h` |
| `nt.ReLU`, `nt.GELU`, ... | `nn/activations/activations.h` |
| `nt.CrossEntropyLoss`, ... | `nn/loss/loss.h` |
| `nt.AdamW`, `nt.SGD`, ... | `nn/optimizers/optimizer.{h,cu}` |
| `nt.MultiHeadAttention`, `nt.GPT` | `transformer/attention.h`, `transformer/gpt.h` |
| `nt.jit.*` | `compiler/jit.h` |
| `nt.profiler.*` | `profiler/profiler.h` |
| backward functions | `autograd/functions.h` |
| backward engine | `autograd/engine.cpp` |
| all bindings | `bindings/python_bindings.cpp` |
| Python-side model base, schedulers, data, save/load | `novatorch/` |

## Kernels

| File | Contents |
| --- | --- |
| `cuda/kernels/common.cuh` | launch config, `DimArray`, warp/block reductions |
| `cuda/kernels/elementwise.cuh` | unary/binary functors, broadcasting, strided copy, RNG, dropout |
| `cuda/kernels/reduction.cuh` | full and per-dim reductions, softmax, NLL loss |
| `cuda/kernels/matmul.cuh` | tiled and register-blocked GEMM, batched GEMM, WMMA |
| `cuda/kernels/conv.cuh` | im2col/col2im, max/avg pooling |
| `cuda/kernels/indexing.cuh` | embedding, index_select, one_hot |
| `cuda/kernels/optim.cuh` | fused SGD/Adam/RMSprop steps, grad clipping |
| `cuda/kernels/flash_attention.cuh` | FlashAttention-2 style forward kernel |

## Invariants

- `Tensor` is a handle around `shared_ptr<TensorImpl>`; ops return new tensors
  and never mutate their inputs. The `*_` methods are in-place and deliberately
  invisible to autograd (they exist for parameters and buffers).
- Views share storage. Kernels that need dense memory call
  `detail::materialize()`; elementwise binary ops instead read the operand
  strides directly (stride 0 = broadcast), so they handle views with no copy.
- Autograd is attached in the op, not in the layer:
  `if (any_requires_grad({a, b})) attach_grad_fn(out, node, {a, b});`
- A backward node's returned gradients line up with `next_edges()`, one per
  input, and must already be reduced to each input's shape (`reduce_to`).
- The backward pass runs under `NoGradGuard`: no double backward.
- `dim = -1` on a reduction means "all dimensions".
- Compute is float32; int32 is for indices and labels. Anything else must throw
  a clear error rather than compute garbage.
- Rank limit is `kMaxDims` (8), matching `DimArray`.

## Adding an op

1. kernel in `cuda/kernels/*.cuh` (grid-stride, `__restrict__`, `int64_t` counts)
2. forward launcher in `core/ops.cu` (tensor method) or `core/functional.cu`
   (`ops::` function), ending with `CUDA_CHECK_LAST()`
3. backward node in `autograd/functions.h`, saving only what it needs
4. attach it with `attach_grad_fn`
5. expose it in `bindings/python_bindings.cpp`
6. add a numeric gradient check to `tests/test_framework.py` (and
   `tests/test_tensor_cpp.cpp` if it is core)
7. rebuild, run both suites

## Adding a layer

1. header in `nn/layers/` (or `nn/activations/`, `nn/loss/`) that registers
   parameters and calls an `ops::` function
2. bind it in `bindings/python_bindings.cpp` with a `std::shared_ptr` holder and
   `nn::Module` as its base
3. re-export it in `novatorch/__init__.py` and `novatorch/nn/__init__.py`
4. test shapes, gradients and (where it makes sense) values against numpy

## Testing

```bash
python tests/test_framework.py                            # 25 groups
cmake --build build --config Release --target test_tensor
./build/Release/test_tensor.exe                           # 49 checks
```

Prefer asserting against an independent reference: numpy, a closed-form value,
or a central-difference gradient. Never assert that the framework agrees with
itself.

## Debugging

- Kernel launches are checked with `CUDA_CHECK_LAST()`; a CUDA error surfaces as
  a C++ exception and then a Python `RuntimeError`.
- Call `nt.synchronize()` before timing or before reading results in a
  benchmark.
- `nt.cuda_memory_stats(0)` reports live/peak/reserved bytes and allocation
  count; a growing `current_bytes` in a training loop means tensors are being
  retained (often a saved graph).
- `print(tensor)` shows shape, dtype, device, `requires_grad` and `grad_fn`.
- Use `compute-sanitizer` for suspected out-of-bounds writes.

## Style

- C++: 4 spaces, `snake_case`, `#pragma once`, trailing-underscore members.
- CUDA: `__restrict__` pointers, grid-stride loops, `static __global__` in
  headers.
- Python: PEP 8, no type annotations required, numpy is the only dependency.
- Comments explain why, not what. Do not add comments that restate the code.

## Do not edit

`build/`, `novatorch/_novatorch_C.*` (generated), `__pycache__/`.
