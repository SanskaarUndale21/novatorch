#pragma once
// Internal helpers shared between tensor.cu and ops.cu. Not part of the public API.
#include "tensor.h"
#include "../cuda/kernels/common.cuh"

namespace novatorch {
namespace detail {

kernels::DimArray to_dim_array(const std::vector<int64_t>& v);

// Build a view over the same storage
Tensor make_view(const Tensor& src, const Shape& shape, const Strides& strides, int64_t offset);

// Copy an arbitrarily strided tensor into a fresh contiguous one
Tensor materialize(const Tensor& src);

// Raw memcpy between contiguous tensors of equal size
void raw_copy(const Tensor& dst, const Tensor& src);

void check_cuda(const Tensor& t, const char* op);
void check_float(const Tensor& t, const char* op);

unsigned long long rng_seed();
void manual_seed(unsigned long long seed);

// ---------------------------------------------------------------
// Non-differentiable primitives used by forward ops and by the
// backward nodes in autograd/functions.h
// ---------------------------------------------------------------

// Sum `grad` down to `shape` (undoes broadcasting)
Tensor reduce_grad_to_shape(const Tensor& grad, const Shape& shape);

// Activation backward passes
Tensor relu_backward(const Tensor& grad, const Tensor& input);
Tensor gelu_backward(const Tensor& grad, const Tensor& input);
Tensor silu_backward(const Tensor& grad, const Tensor& input);
Tensor leaky_relu_backward(const Tensor& grad, const Tensor& input, float slope);
Tensor clamp_backward(const Tensor& grad, const Tensor& input, float lo, float hi);

// Row-wise softmax over the last dim of a 2-D view
Tensor softmax_forward(const Tensor& x, int dim, bool log_mode);
Tensor softmax_backward(const Tensor& grad, const Tensor& out, int dim, bool log_mode);

// Dropout: returns the output and writes the (already scaled) mask
Tensor dropout_forward(const Tensor& x, float p, Tensor& mask_out);

// Embedding / index select
Tensor embedding_forward(const Tensor& table, const Tensor& indices);
Tensor embedding_backward(const Tensor& grad, const Tensor& indices,
                          int64_t num_rows, int padding_idx);
Tensor index_select_forward(const Tensor& src, int dim, const Tensor& index);
Tensor index_select_backward(const Tensor& grad, int dim, const Tensor& index,
                             const Shape& input_shape);

// Convolution helpers
Tensor im2col(const Tensor& input, int KH, int KW, int stride_h, int stride_w,
              int pad_h, int pad_w, int dil_h, int dil_w, int OH, int OW);
Tensor col2im(const Tensor& col, const Shape& input_shape, int KH, int KW,
              int stride_h, int stride_w, int pad_h, int pad_w,
              int dil_h, int dil_w, int OH, int OW);

// Pooling
Tensor max_pool2d_forward(const Tensor& x, int KH, int KW, int stride_h, int stride_w,
                          int pad_h, int pad_w, Tensor& argmax_out);
Tensor max_pool2d_backward(const Tensor& grad, const Tensor& argmax, const Shape& input_shape);
Tensor avg_pool2d_forward(const Tensor& x, int KH, int KW, int stride_h, int stride_w,
                          int pad_h, int pad_w);
Tensor avg_pool2d_backward(const Tensor& grad, const Shape& input_shape, int KH, int KW,
                           int stride_h, int stride_w, int pad_h, int pad_w);

// Reductions with indices
Tensor reduce_dim_arg(const Tensor& x, int dim, bool is_min, Tensor* values_out);
Tensor scatter_dim_grad(const Tensor& grad, const Tensor& arg, const Shape& input_shape, int dim);
Tensor expand_dim_grad(const Tensor& grad, const Shape& input_shape, int dim, float scale);

// Negative log likelihood (targets are int32 class ids)
Tensor nll_loss_forward(const Tensor& log_probs, const Tensor& targets,
                        int ignore_index, float label_smoothing, bool mean_reduction,
                        float& out_norm);
Tensor nll_loss_backward(const Tensor& grad, const Tensor& targets, const Shape& lp_shape,
                         int ignore_index, float label_smoothing, float norm);

// Fills `dst` (a strided view) from a contiguous `src`
void scatter_into_view(const Tensor& dst_view, const Tensor& src);

} // namespace detail
} // namespace novatorch
