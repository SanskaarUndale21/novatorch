# nn/layers/

Parameterized layers. Each one registers its parameters in the constructor and
forwards to a function in `ops::`, so the backward pass comes from the autograd
graph rather than hand-written per-layer code.

## Files

### `linear.h`
- `Linear(in_features, out_features, bias = true)` - `y = x @ W^T + b` with
  `W: [out, in]`. Accepts any input rank; the leading dimensions are folded into
  the row dimension. Weights use Kaiming-uniform init, the bias uses
  `U(-1/sqrt(fan_in), 1/sqrt(fan_in))`. The forward call goes to `ops::linear`,
  which uses a fused GEMM with a transposed B operand (no copy of `W`) and a
  dedicated backward node computing `dx`, `dW` and `db` in three GEMM/reduce
  launches.
- `Flatten(start_dim = 1, end_dim = -1)` - reshape helper for the boundary
  between convolutional and fully connected parts of a network.
- `Lambda(fn)` - wraps an arbitrary callable so it can sit inside a
  `Sequential`.

### `conv.h`
- `Conv2d(in_channels, out_channels, kernel_size, stride = 1, padding = 0,
  dilation = 1, groups = 1, bias = true)` - implemented as im2col followed by a
  batched GEMM (`ops::conv2d`). Grouped convolutions are handled by slicing the
  input and weight per group and concatenating the results, which keeps them
  differentiable with no extra kernels. Weight shape is
  `[out_channels, in_channels / groups, k, k]`.
- `MaxPool2d(kernel_size, stride = kernel_size, padding = 0)` - saves the argmax
  index per output element so the backward pass is a scatter.
- `AvgPool2d(kernel_size, stride = kernel_size, padding = 0)` - divides by the
  number of in-bounds elements, so padded borders are not biased.
- `AdaptiveAvgPool2d(1)` - global average pooling over the spatial dimensions.

Output size: `floor((H + 2*padding - dilation*(k-1) - 1) / stride) + 1`.

### `normalization.h`
- `LayerNorm(normalized_shape | dim, eps = 1e-5, elementwise_affine = true)` -
  normalizes over the trailing dimensions. Composed from mean/variance ops, so
  its gradient falls out of autograd exactly.
- `RMSNorm(dim, eps = 1e-6)` - scales by the root mean square without
  subtracting the mean; a learned gain, no bias.
- `BatchNorm2d(num_features, eps, momentum, affine, track_running_stats)` -
  normalizes over N, H, W per channel. In training mode it uses batch
  statistics and updates the `running_mean` / `running_var` buffers (with the
  unbiased variance, as PyTorch does); in eval mode it uses the running
  statistics. The running-stat update happens under a no-grad guard.

### `embedding.h`
- `Embedding(num_embeddings, embedding_dim, padding_idx = -1, max_norm = 0)` -
  int32 indices of any shape in, `[..., embedding_dim]` out. The backward pass
  is an atomic scatter-add, so repeated indices accumulate correctly, and
  `padding_idx` is both zero-initialized and excluded from gradient updates.
