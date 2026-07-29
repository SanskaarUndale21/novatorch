# core/

The tensor engine: memory, shapes, dtypes, and every differentiable operation.
Everything else in the framework is built on this directory.

## Design in one paragraph

A `Tensor` is a cheap handle (`shared_ptr<TensorImpl>`) holding a shape, a
stride vector, a dtype, a device and an offset into a reference-counted
`Storage`. Views (`transpose`, `permute`, `slice`, `expand`, `reshape`) share
storage and only change shape/strides, so they are free. Kernels that need a
dense buffer call `detail::materialize()`, which runs a strided gather kernel.
Autograd is attached at the op level: when any input requires a gradient, the op
allocates a backward node, wires its edges to the inputs' nodes and stores it as
the output's `grad_fn`.

## Files

### `tensor.h`
The public tensor API.

- `Storage` - owns a raw allocation (GPU memory comes from the caching
  allocator in `cuda/memory_pool.h`, host memory from `malloc`/`cudaMallocHost`).
- `TensorImpl` - shape, strides, dtype, device, storage offset, plus the
  autograd fields: `requires_grad`, `grad`, `grad_fn`, `output_nr` and a weak
  pointer to the leaf gradient accumulator.
- `Tensor` - the value type users hold. Declares factories (`zeros`, `randn`,
  `arange`, `from_data`, ...), views, device/dtype conversion, in-place ops,
  arithmetic, matmuls, reductions and host access (`item`, `to_vector`).
- Free helpers: `broadcast_shapes`, `contiguous_strides`, `normalize_dim`,
  `numel_of`, `shape_to_string`.
- `kMaxDims` (8) is the rank limit, matching the fixed-size `DimArray` the
  strided kernels take by value.

### `tensor.cu`
Non-differentiable plumbing:

- `Storage` / `TensorImpl` constructors and `is_contiguous` (size-1 dimensions
  are ignored, so `[N,1,C]` views stay contiguous).
- Factories, including the GPU RNG paths (`uniform_`, `normal_`, `randint`).
- `to(Device)` and `to(DType)` including fp16/bf16 casts.
- In-place ops used by optimizers and initializers: `fill_`, `zero_`, `copy_`,
  `add_`, `mul_`.
- Host access and pretty printing.
- `detail::materialize`, `detail::raw_copy`, `detail::to_dim_array` and the RNG
  seed helper used across the rest of the core.

### `ops.cu`
Every differentiable `Tensor` method plus the `detail::` primitives the backward
nodes call.

- Launch helpers: `unary_apply`, `binary_apply` (full NumPy broadcasting via a
  stride-0 trick, with a fast path when both operands are dense and equal
  shaped), `split_dims` (turns a reduction into `[outer, D, inner]`).
- `detail::` implementations: activation backwards, softmax forward/backward,
  dropout, embedding, index-select, im2col/col2im, pooling, dim reductions with
  indices, NLL loss, `reduce_grad_to_shape` (undoes broadcasting in backward).
- Views, reductions, matmul (2-D, batched, and the N-D folding rules), and the
  elementwise math. Each op attaches its node from `autograd/functions.h`.

### `functional.cu`
The `ops::` namespace, which is what the `nn` layers are written against:
activations, `linear` (fused, with its own backward node so no transposed copy
of the weight is materialized), `conv2d` (im2col + batched GEMM), pooling,
`layer_norm`, `rms_norm`, `batch_norm`, the losses, attention
(`scaled_dot_product_attention` picks the fused FlashAttention kernel when no
gradient is required) and helpers such as `one_hot`, `accuracy` and
`clip_grad_norm`.

### `ops.h`
Declarations for the `ops::` namespace and the `nn::functional` alias used by
the Python bindings.

### `internal.h`
Declarations shared between `tensor.cu`, `ops.cu` and `functional.cu`. Not part
of the public API.

### `device.h`
`Device` (CPU/CUDA + index), the `CUDA_CHECK` / `CUDA_CHECK_LAST` macros that
turn CUDA errors into C++ exceptions, and `DeviceManager` for device counts,
properties, free/total memory and synchronization.

### `dtype.h`
The `DType` enum, element sizes, names, and a compile-time traits table mapping
each dtype to its C++ type.

## Conventions

- Ops run on CUDA float32. Int32 is supported for indices and class labels;
  fp16/bf16 are supported for storage and casts. Anything else raises a clear
  `std::runtime_error` rather than silently producing garbage.
- `dim = -1` on a reduction means "reduce every dimension". Pass an explicit
  index (`sum(1)`) to reduce a single axis.
- Ops never mutate their inputs. The in-place methods are for parameters and
  buffers and are deliberately invisible to autograd.
