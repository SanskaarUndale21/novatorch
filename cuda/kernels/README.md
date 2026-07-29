# cuda/kernels/

All CUDA kernels, as headers. They are included by the `.cu` files in `core/`
and `nn/optimizers/`; each is `static __global__` (or a template) so multiple
translation units can include the same header safely.

Every kernel is float32 unless stated otherwise, takes `__restrict__` pointers,
and uses a grid-stride loop so one launch covers any element count.

## Files

### `common.cuh`
Shared infrastructure:
- `kBlockSize` (256), `kWarpSize`, `grid1d(n)` for launch configuration.
- `DimArray` - fixed 8-element array passed to kernels by value, so strided
  kernels need no device-side allocation.
- `offset_from_linear` - linear index to strided offset.
- `warp_reduce_sum/max/min` (shuffle based) and `block_reduce_sum/max`.

### `elementwise.cuh`
- Functors for every unary and binary op (`AddOp`, `MulOp`, `GeluOp`,
  `SigmoidOp`, `ClampOp`, `LeakyReluOp`, ... plus the gradient functors
  `GeluGradOp`, `SiluGradOp`, `MaskMulOp`, `ClampGradOp`).
- `unary_kernel` / `binary_kernel` - dense elementwise application.
- `broadcast_binary_kernel` - full NumPy broadcasting. The host passes per-input
  stride arrays where broadcast dimensions have stride 0; this also handles
  non-contiguous views without materializing them first.
- `strided_copy_kernel` / `strided_scatter_kernel` - gather an arbitrary view
  into a dense buffer and the reverse (used by `contiguous()`, `cat`, and
  `SliceBackward`).
- `cast_kernel` and the explicit fp16/bf16 conversion kernels.
- `fill_kernel`, `uniform_random_kernel`, `normal_random_kernel`,
  `randint_kernel` (Philox counter-based RNG).
- `dropout_kernel` - writes the pre-scaled mask alongside the output so the
  backward pass is a single multiply.
- `where_kernel`, `causal_mask_kernel` (additive `-inf` mask for attention).

### `reduction.cuh`
- `reduce_sum_partial` / `reduce_max_partial` / `reduce_min_partial` /
  `reduce_prod_partial` - two-stage full reductions (one partial per block, then
  a single block over the partials, which keeps the result deterministic).
- `reduce_dim_sum`, `reduce_dim_sum_block` - reduce the middle axis of a
  `[outer, D, inner]` view; the block variant is used when `D` is large and
  `inner` is small.
- `reduce_dim_max` - max/min with optional index output (backs `argmax`/`argmin`
  and saves the arg positions for the backward pass).
- `reduce_dim_max_backward`, `expand_dim_backward` - the matching backward
  scatters.
- `softmax_kernel` / `softmax_backward_kernel` - row-wise, numerically stable
  (subtract the row max), with a `log_mode` flag that switches between softmax
  and log-softmax in the same kernel.
- `nll_loss_kernel` / `nll_loss_backward_kernel` - negative log likelihood over
  log-probabilities with `ignore_index` and label smoothing.
- `count_valid_targets`, `count_correct_kernel` - helpers for loss
  normalization and accuracy.

### `matmul.cuh`
- `sgemm_tiled<TA, TB>` - 16x16 shared-memory tile; the small-matrix path and
  the correctness reference.
- `sgemm_blocked<TA, TB>` - 128x128 block tile, 8x8 register tile per thread,
  256 threads per block. This is the main GEMM (about 2.7 TFLOP/s on an RTX
  4050 laptop at 2048^3).
- `bgemm_tiled<TA, TB>` - batched GEMM with per-operand batch strides, so a
  stride of 0 broadcasts one operand across the batch (used by `conv2d` and
  attention).
- `hgemm_wmma` - fp16 Tensor Core path via WMMA fragments, fp32 accumulate.
  Requires M, N, K to be multiples of 16.
- `launch_gemm` / `launch_batched_gemm` / `launch_hgemm_tensor_core` - host
  dispatch. The transpose flags mean no operand ever has to be materialized in
  transposed form; the backward pass of `linear` relies on this.

### `conv.cuh`
- `im2col_kernel` / `col2im_kernel` - the lowering that turns a convolution into
  a GEMM, and its scatter-add adjoint. Supports stride, padding and dilation.
- `maxpool2d_kernel` (+ argmax output) and `maxpool2d_backward_kernel`.
- `avgpool2d_kernel` and `avgpool2d_backward_kernel` (both divide by the count
  of in-bounds elements, so padded borders are handled correctly).

### `indexing.cuh`
- `embedding_forward_kernel` / `embedding_backward_kernel` - row gather and the
  atomic scatter-add that accumulates duplicate indices.
- `index_select_kernel` / `index_select_backward_kernel` - the same along an
  arbitrary dimension.
- `one_hot_kernel`.

### `optim.cuh`
Fused optimizer updates: `sgd_step_kernel` (momentum, dampening, Nesterov,
weight decay), `adam_step_kernel` (Adam and AdamW via a `decoupled` flag, plus
AMSGrad), `rmsprop_step_kernel`, and the gradient-clipping helpers
`sum_of_squares_kernel` / `scale_kernel`. One kernel launch per parameter
tensor, no temporaries.

### `flash_attention.cuh`
FlashAttention-2 style forward kernel. Walks the key/value blocks keeping a
running max and sum-of-exponentials per query row, rescaling the accumulated
output as those statistics change, so the seq x seq score matrix never reaches
HBM.

- Tiles: 32 queries x 32 keys, 128 threads, `head_dim <= 64` (the shared-memory
  budget). `launch_flash_attention` returns false for unsupported shapes so the
  caller can fall back.
- Forward only: it is used for inference. Training goes through the composed
  matmul/softmax path, which is differentiable.
- Trade-off measured by `examples/benchmark.py` at seq=1024: 4.2 MB live memory
  versus 138 MB for the composed path, at roughly 1.35x the time.
