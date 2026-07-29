# Architecture

## Layers

```
Python          novatorch/            package, schedulers, data, save/load
                                      |
Bindings        bindings/             pybind11 -> _novatorch_C
                                      |
Models          transformer/          attention, GPT
Layers          nn/                   Module, layers, losses, optimizers
                                      |
Ops             core/ops.h            differentiable functional API
Autograd        autograd/             nodes + reverse-mode engine
Tensor          core/tensor.h         shapes, strides, storage, views
                                      |
Kernels         cuda/kernels/         GEMM, elementwise, reductions, conv,
                                      attention, optimizers
Runtime         cuda/                 caching allocator, streams, events
```

Each layer only depends on the one below it. A layer such as `nn::Linear` is a
few lines: it owns parameters and calls `ops::linear`, which launches the kernel
and attaches the backward node.

## Tensor

`Tensor` is a handle around a `shared_ptr<TensorImpl>`:

```
Tensor  ->  TensorImpl { shape, strides, dtype, device, offset,
                         requires_grad, grad, grad_fn, output_nr }
                 ->  Storage { void* data, nbytes, device }
```

Copying a `Tensor` copies a pointer. Views share the same `Storage` with
different shape/stride/offset, so `transpose`, `permute`, `slice`, `expand`,
`squeeze`, `unsqueeze` and contiguous `reshape` allocate nothing.

Kernels that need dense memory call `detail::materialize()`, which runs a
strided gather. Elementwise binary ops skip even that: they read the operand
strides directly, with stride 0 for broadcast dimensions, so
`a + b.transpose(0,1)` is a single kernel with no temporary.

## Autograd

The graph is built during the forward pass. Each differentiable op does:

```cpp
Tensor out = forward_kernel(a, b);
if (any_requires_grad({a, b})) {
    auto node = std::make_shared<MulBackward>(a, b);   // saves what it needs
    attach_grad_fn(out, node, {a, b});                 // edges to a and b
}
```

An edge points at the producing node, or at the input's `AccumulateGrad` node
when it is a leaf. `backward()` then:

1. seeds the root gradient,
2. counts in-edges per node and keeps the reachable graph alive,
3. runs nodes in descending `sequence_nr` order (a valid reverse topological
   order), summing gradients that arrive at the same slot,
4. calls `AccumulateGrad` for leaves, which adds into `tensor.grad`,
5. releases saved tensors unless `retain_graph` is set.

Broadcasting is handled in backward by `reduce_to()`, which sums a gradient back
to the operand's original shape.

The pass runs under `NoGradGuard`, so backward is not itself recorded: this
engine does first-order gradients only.

## Memory

The caching allocator holds freed blocks in a size-keyed free list, so a steady
training loop performs zero `cudaMalloc` calls after the first iteration.
`nt.cuda_memory_stats()` exposes live bytes, peak bytes, reserved bytes and the
allocation count; `nt.empty_cache()` returns cached blocks to the driver.

## Kernel strategy

| Op | Implementation |
| --- | --- |
| GEMM | 128x128 block tile, 8x8 register tile, 256 threads; transpose flags avoid materializing transposed operands |
| Batched GEMM | 16x16 tile with per-operand batch strides (stride 0 broadcasts an operand) |
| Elementwise | grid-stride loops, one functor per op, fused activation gradients |
| Broadcasting | one kernel with per-input stride arrays passed by value |
| Reductions | warp shuffles + block reduction; two-stage for full reductions (deterministic) |
| Softmax | one block per row, max-subtracted, shared with log-softmax |
| Conv2d | im2col + batched GEMM; col2im for the backward pass |
| Attention | fused FlashAttention for inference, composed matmul/softmax for training |
| Optimizers | one fused kernel per parameter tensor |

## Precision

Compute is float32. Int32 is used for indices and class labels; fp16 and bf16
are supported as storage with conversion kernels, and there is a WMMA Tensor
Core GEMM for fp16 inputs. Mixed-precision training (loss scaling, autocast) is
not implemented.

## Threading

`GradMode` is thread-local. The allocator is mutex-protected. Kernels are issued
on the default stream; the `Stream` and `Event` wrappers in `cuda/streams.h`
exist for the profiler and for user code that wants overlap.

## Extending

Adding an op end to end:

1. kernel in `cuda/kernels/*.cuh`
2. forward launcher in `core/ops.cu` or `core/functional.cu`
3. backward node in `autograd/functions.h`
4. attach it with `attach_grad_fn` when any input requires grad
5. expose it in `bindings/python_bindings.cpp`
6. add a gradient check to `tests/test_framework.py`

Adding a layer is usually just steps 2, 5 and 6 plus a small `nn/` header.
