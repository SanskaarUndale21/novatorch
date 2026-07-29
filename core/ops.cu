// Differentiable operations. Every Tensor method that participates in
// autograd is implemented here: the forward kernel launch plus the node that
// records how to compute the backward pass.
#include "tensor.h"
#include "internal.h"
#include "ops.h"
#include "../cuda/kernels/common.cuh"
#include "../cuda/kernels/elementwise.cuh"
#include "../cuda/kernels/reduction.cuh"
#include "../cuda/kernels/matmul.cuh"
#include "../cuda/kernels/conv.cuh"
#include "../cuda/kernels/indexing.cuh"
#include "../autograd/node.h"
#include "../autograd/functions.h"
#include "../autograd/engine.h"

#include <algorithm>
#include <stdexcept>
#include <numeric>

namespace novatorch {

using autograd::attach_grad_fn;
using autograd::any_requires_grad;

// ===============================================================
// Launch helpers
// ===============================================================
namespace {

int grid_for(int64_t n) { return kernels::grid1d(n); }

Tensor ensure_dense(const Tensor& t) {
    return t.is_contiguous() ? t : detail::materialize(t);
}

void check_same_device(const Tensor& a, const Tensor& b, const char* op) {
    if (a.device() != b.device())
        throw std::runtime_error(std::string(op) + ": tensors are on different devices (" +
                                 a.device().str() + " and " + b.device().str() + ")");
}

template<typename Op>
Tensor unary_apply(const Tensor& x, Op op, const char* name) {
    detail::check_cuda(x, name);
    detail::check_float(x, name);
    Tensor src = ensure_dense(x);
    Tensor out = Tensor::empty(x.shape(), x.dtype(), x.device());
    int64_t n = out.numel();
    if (n == 0) return out;
    kernels::unary_kernel<Op><<<grid_for(n), kernels::kBlockSize>>>(
        out.data<float>(), src.data<float>(), n, op);
    CUDA_CHECK_LAST();
    return out;
}

// Elementwise binary with NumPy broadcasting. Handles strided inputs directly.
template<typename Op>
Tensor binary_apply(const Tensor& a, const Tensor& b, Op op, const char* name) {
    detail::check_cuda(a, name);
    detail::check_cuda(b, name);
    detail::check_float(a, name);
    detail::check_float(b, name);
    check_same_device(a, b, name);

    Shape out_shape = broadcast_shapes(a.shape(), b.shape());
    Tensor out = Tensor::empty(out_shape, DType::Float32, a.device());
    int64_t n = out.numel();
    if (n == 0) return out;

    const bool fast = a.is_contiguous() && b.is_contiguous() &&
                      a.shape() == out_shape && b.shape() == out_shape;
    if (fast) {
        kernels::binary_kernel<Op><<<grid_for(n), kernels::kBlockSize>>>(
            out.data<float>(), a.data<float>(), b.data<float>(), n, op);
        CUDA_CHECK_LAST();
        return out;
    }

    int nd = static_cast<int>(out_shape.size());
    if (nd > kMaxDims) throw std::runtime_error(std::string(name) + ": too many dimensions");

    std::vector<int64_t> as(nd, 0), bs(nd, 0);
    int off_a = nd - static_cast<int>(a.ndim());
    int off_b = nd - static_cast<int>(b.ndim());
    for (int d = 0; d < nd; ++d) {
        int ja = d - off_a, jb = d - off_b;
        as[d] = (ja < 0 || a.shape()[ja] == 1) ? 0 : a.strides()[ja];
        bs[d] = (jb < 0 || b.shape()[jb] == 1) ? 0 : b.strides()[jb];
    }
    kernels::broadcast_binary_kernel<Op><<<grid_for(n), kernels::kBlockSize>>>(
        out.data<float>(), a.data<float>(), b.data<float>(),
        detail::to_dim_array(out_shape), detail::to_dim_array(as), detail::to_dim_array(bs),
        nd, n, op);
    CUDA_CHECK_LAST();
    return out;
}

// Split a shape into [outer, D, inner] around `dim`
void split_dims(const Shape& shape, int dim, int64_t& outer, int64_t& D, int64_t& inner) {
    outer = 1; inner = 1;
    D = shape[dim];
    for (int i = 0; i < dim; ++i) outer *= shape[i];
    for (int i = dim + 1; i < static_cast<int>(shape.size()); ++i) inner *= shape[i];
}

} // namespace

// ===============================================================
// detail:: non-differentiable primitives
// ===============================================================
namespace detail {

void scatter_into_view(const Tensor& dst_view, const Tensor& src) {
    Tensor s = ensure_dense(src);
    int64_t n = dst_view.numel();
    if (n == 0) return;
    if (n != s.numel())
        throw std::runtime_error("scatter_into_view: size mismatch");
    kernels::strided_scatter_kernel<float><<<grid_for(n), kernels::kBlockSize>>>(
        static_cast<float*>(dst_view.data_ptr()), s.data<float>(),
        to_dim_array(dst_view.shape()), to_dim_array(dst_view.strides()),
        static_cast<int>(dst_view.ndim()), n);
    CUDA_CHECK_LAST();
}

Tensor reduce_grad_to_shape(const Tensor& grad, const Shape& shape) {
    if (grad.shape() == shape) return grad;
    Tensor g = grad;
    // Sum away leading dims that the input does not have
    while (static_cast<int>(g.ndim()) > static_cast<int>(shape.size()))
        g = g.sum(0, false);
    // Sum (keeping the dim) wherever the input had size 1
    for (int d = 0; d < static_cast<int>(shape.size()); ++d) {
        if (shape[d] == 1 && g.size(d) != 1) g = g.sum(d, true);
    }
    if (g.shape() != shape) g = g.reshape(shape);
    return g;
}

Tensor relu_backward(const Tensor& grad, const Tensor& x) {
    Tensor g = ensure_dense(grad), i = ensure_dense(x);
    Tensor out = Tensor::empty(x.shape(), DType::Float32, x.device());
    int64_t n = out.numel();
    kernels::binary_kernel<kernels::MaskMulOp><<<grid_for(n), kernels::kBlockSize>>>(
        out.data<float>(), g.data<float>(), i.data<float>(), n, kernels::MaskMulOp{});
    CUDA_CHECK_LAST();
    return out;
}

Tensor gelu_backward(const Tensor& grad, const Tensor& x) {
    Tensor g = ensure_dense(grad), i = ensure_dense(x);
    Tensor out = Tensor::empty(x.shape(), DType::Float32, x.device());
    int64_t n = out.numel();
    kernels::binary_kernel<kernels::GeluGradOp><<<grid_for(n), kernels::kBlockSize>>>(
        out.data<float>(), g.data<float>(), i.data<float>(), n, kernels::GeluGradOp{});
    CUDA_CHECK_LAST();
    return out;
}

Tensor silu_backward(const Tensor& grad, const Tensor& x) {
    Tensor g = ensure_dense(grad), i = ensure_dense(x);
    Tensor out = Tensor::empty(x.shape(), DType::Float32, x.device());
    int64_t n = out.numel();
    kernels::binary_kernel<kernels::SiluGradOp><<<grid_for(n), kernels::kBlockSize>>>(
        out.data<float>(), g.data<float>(), i.data<float>(), n, kernels::SiluGradOp{});
    CUDA_CHECK_LAST();
    return out;
}

Tensor leaky_relu_backward(const Tensor& grad, const Tensor& x, float slope) {
    Tensor g = ensure_dense(grad), i = ensure_dense(x);
    Tensor out = Tensor::empty(x.shape(), DType::Float32, x.device());
    int64_t n = out.numel();
    kernels::binary_kernel<kernels::LeakyReluGradOp><<<grid_for(n), kernels::kBlockSize>>>(
        out.data<float>(), g.data<float>(), i.data<float>(), n, kernels::LeakyReluGradOp{slope});
    CUDA_CHECK_LAST();
    return out;
}

Tensor clamp_backward(const Tensor& grad, const Tensor& x, float lo, float hi) {
    Tensor g = ensure_dense(grad), i = ensure_dense(x);
    Tensor out = Tensor::empty(x.shape(), DType::Float32, x.device());
    int64_t n = out.numel();
    kernels::binary_kernel<kernels::ClampGradOp><<<grid_for(n), kernels::kBlockSize>>>(
        out.data<float>(), g.data<float>(), i.data<float>(), n, kernels::ClampGradOp{lo, hi});
    CUDA_CHECK_LAST();
    return out;
}

// softmax over `dim`: the tensor is permuted so that `dim` is last
static Tensor move_dim_last(const Tensor& x, int dim, bool& moved) {
    int nd = static_cast<int>(x.ndim());
    moved = (dim != nd - 1);
    if (!moved) return x;
    std::vector<int> perm;
    for (int i = 0; i < nd; ++i) if (i != dim) perm.push_back(i);
    perm.push_back(dim);
    return x.permute(perm);
}

static Tensor move_last_back(const Tensor& x, int dim) {
    int nd = static_cast<int>(x.ndim());
    // inverse of move_dim_last
    std::vector<int> perm(nd);
    int j = 0;
    for (int i = 0; i < nd; ++i) {
        if (i == dim) { perm[i] = nd - 1; continue; }
        perm[i] = j++;
    }
    return x.permute(perm);
}

Tensor softmax_forward(const Tensor& x, int dim, bool log_mode) {
    detail::check_cuda(x, "softmax");
    detail::check_float(x, "softmax");
    int d = normalize_dim(dim, x.ndim());
    bool moved = false;
    Tensor xt = ensure_dense(move_dim_last(x, d, moved));
    int64_t cols = xt.size(-1);
    int64_t rows = xt.numel() / std::max<int64_t>(cols, 1);

    Tensor out = Tensor::empty(xt.shape(), DType::Float32, x.device());
    if (rows > 0 && cols > 0) {
        kernels::softmax_kernel<<<static_cast<int>(rows), kernels::kBlockSize>>>(
            out.data<float>(), xt.data<float>(), cols, log_mode);
        CUDA_CHECK_LAST();
    }
    if (moved) out = ensure_dense(move_last_back(out, d));
    return out;
}

Tensor softmax_backward(const Tensor& grad, const Tensor& out, int dim, bool log_mode) {
    int d = normalize_dim(dim, out.ndim());
    bool moved = false;
    Tensor gt = ensure_dense(move_dim_last(grad, d, moved));
    Tensor yt = ensure_dense(move_dim_last(out,  d, moved));
    int64_t cols = yt.size(-1);
    int64_t rows = yt.numel() / std::max<int64_t>(cols, 1);

    Tensor gi = Tensor::empty(yt.shape(), DType::Float32, out.device());
    if (rows > 0 && cols > 0) {
        kernels::softmax_backward_kernel<<<static_cast<int>(rows), kernels::kBlockSize>>>(
            gi.data<float>(), gt.data<float>(), yt.data<float>(), cols, log_mode);
        CUDA_CHECK_LAST();
    }
    if (moved) gi = ensure_dense(move_last_back(gi, d));
    return gi;
}

Tensor dropout_forward(const Tensor& x, float p, Tensor& mask_out) {
    Tensor src = ensure_dense(x);
    Tensor out = Tensor::empty(x.shape(), DType::Float32, x.device());
    mask_out   = Tensor::empty(x.shape(), DType::Float32, x.device());
    int64_t n = out.numel();
    if (n == 0) return out;
    kernels::dropout_kernel<<<grid_for(n), kernels::kBlockSize>>>(
        out.data<float>(), mask_out.data<float>(), src.data<float>(), p, n, rng_seed());
    CUDA_CHECK_LAST();
    return out;
}

Tensor embedding_forward(const Tensor& table, const Tensor& indices) {
    detail::check_cuda(table, "embedding");
    if (indices.dtype() != DType::Int32)
        throw std::runtime_error("embedding: indices must be int32");
    Tensor tab = ensure_dense(table);
    Tensor idx = ensure_dense(indices);
    int64_t rows = idx.numel();
    int64_t dim  = tab.size(1);
    Shape out_shape = idx.shape();
    out_shape.push_back(dim);

    Tensor out = Tensor::empty(out_shape, DType::Float32, table.device());
    int64_t n = out.numel();
    if (n == 0) return out;
    kernels::embedding_forward_kernel<<<grid_for(n), kernels::kBlockSize>>>(
        out.data<float>(), tab.data<float>(), idx.data<int32_t>(), rows, dim, tab.size(0));
    CUDA_CHECK_LAST();
    return out;
}

Tensor embedding_backward(const Tensor& grad, const Tensor& indices,
                          int64_t num_rows, int padding_idx) {
    Tensor g   = ensure_dense(grad);
    Tensor idx = ensure_dense(indices);
    int64_t rows = idx.numel();
    int64_t dim  = g.numel() / std::max<int64_t>(rows, 1);
    Tensor gt = Tensor::zeros({num_rows, dim}, DType::Float32, grad.device());
    int64_t n = g.numel();
    if (n == 0) return gt;
    kernels::embedding_backward_kernel<<<grid_for(n), kernels::kBlockSize>>>(
        gt.data<float>(), g.data<float>(), idx.data<int32_t>(), rows, dim, num_rows, padding_idx);
    CUDA_CHECK_LAST();
    return gt;
}

Tensor index_select_forward(const Tensor& src, int dim, const Tensor& index) {
    int d = normalize_dim(dim, src.ndim());
    Tensor s   = ensure_dense(src);
    Tensor idx = ensure_dense(index);
    if (idx.dtype() != DType::Int32)
        throw std::runtime_error("index_select: index must be int32");
    int64_t outer, D, inner;
    split_dims(s.shape(), d, outer, D, inner);
    int64_t L = idx.numel();

    Shape out_shape = s.shape();
    out_shape[d] = L;
    Tensor out = Tensor::empty(out_shape, DType::Float32, src.device());
    int64_t n = out.numel();
    if (n == 0) return out;
    kernels::index_select_kernel<<<grid_for(n), kernels::kBlockSize>>>(
        out.data<float>(), s.data<float>(), idx.data<int32_t>(), outer, D, inner, L);
    CUDA_CHECK_LAST();
    return out;
}

Tensor index_select_backward(const Tensor& grad, int dim, const Tensor& index,
                             const Shape& input_shape) {
    int d = normalize_dim(dim, static_cast<int64_t>(input_shape.size()));
    Tensor g   = ensure_dense(grad);
    Tensor idx = ensure_dense(index);
    int64_t outer, D, inner;
    split_dims(input_shape, d, outer, D, inner);
    int64_t L = idx.numel();
    Tensor gi = Tensor::zeros(input_shape, DType::Float32, grad.device());
    int64_t n = g.numel();
    if (n == 0) return gi;
    kernels::index_select_backward_kernel<<<grid_for(n), kernels::kBlockSize>>>(
        gi.data<float>(), g.data<float>(), idx.data<int32_t>(), outer, D, inner, L);
    CUDA_CHECK_LAST();
    return gi;
}

Tensor im2col(const Tensor& input, int KH, int KW, int sh, int sw,
              int ph, int pw, int dh, int dw, int OH, int OW) {
    Tensor x = ensure_dense(input);
    int N = static_cast<int>(x.size(0)), C = static_cast<int>(x.size(1));
    int H = static_cast<int>(x.size(2)), W = static_cast<int>(x.size(3));
    Tensor col = Tensor::empty({N, static_cast<int64_t>(C) * KH * KW,
                                static_cast<int64_t>(OH) * OW}, DType::Float32, x.device());
    int64_t n = col.numel();
    if (n == 0) return col;
    kernels::im2col_kernel<<<grid_for(n), kernels::kBlockSize>>>(
        col.data<float>(), x.data<float>(), N, C, H, W, KH, KW, OH, OW, sh, sw, ph, pw, dh, dw);
    CUDA_CHECK_LAST();
    return col;
}

Tensor col2im(const Tensor& col, const Shape& input_shape, int KH, int KW,
              int sh, int sw, int ph, int pw, int dh, int dw, int OH, int OW) {
    Tensor c = ensure_dense(col);
    int N = static_cast<int>(input_shape[0]), C = static_cast<int>(input_shape[1]);
    int H = static_cast<int>(input_shape[2]), W = static_cast<int>(input_shape[3]);
    Tensor im = Tensor::zeros(input_shape, DType::Float32, col.device());
    int64_t n = c.numel();
    if (n == 0) return im;
    kernels::col2im_kernel<<<grid_for(n), kernels::kBlockSize>>>(
        im.data<float>(), c.data<float>(), N, C, H, W, KH, KW, OH, OW, sh, sw, ph, pw, dh, dw);
    CUDA_CHECK_LAST();
    return im;
}

Tensor max_pool2d_forward(const Tensor& x, int KH, int KW, int sh, int sw,
                          int ph, int pw, Tensor& argmax_out) {
    Tensor in = ensure_dense(x);
    int N = static_cast<int>(in.size(0)), C = static_cast<int>(in.size(1));
    int H = static_cast<int>(in.size(2)), W = static_cast<int>(in.size(3));
    int OH = (H + 2 * ph - KH) / sh + 1;
    int OW = (W + 2 * pw - KW) / sw + 1;
    Tensor out = Tensor::empty({N, C, OH, OW}, DType::Float32, x.device());
    argmax_out = Tensor::empty({N, C, OH, OW}, DType::Int32, x.device());
    int64_t n = out.numel();
    if (n == 0) return out;
    kernels::maxpool2d_kernel<<<grid_for(n), kernels::kBlockSize>>>(
        out.data<float>(), argmax_out.data<int32_t>(), in.data<float>(),
        N, C, H, W, KH, KW, OH, OW, sh, sw, ph, pw);
    CUDA_CHECK_LAST();
    return out;
}

Tensor max_pool2d_backward(const Tensor& grad, const Tensor& argmax, const Shape& input_shape) {
    Tensor g = ensure_dense(grad);
    Tensor a = ensure_dense(argmax);
    Tensor gi = Tensor::zeros(input_shape, DType::Float32, grad.device());
    int H = static_cast<int>(input_shape[2]), W = static_cast<int>(input_shape[3]);
    int OH = static_cast<int>(g.size(2)), OW = static_cast<int>(g.size(3));
    int64_t n = g.numel();
    if (n == 0) return gi;
    kernels::maxpool2d_backward_kernel<<<grid_for(n), kernels::kBlockSize>>>(
        gi.data<float>(), g.data<float>(), a.data<int32_t>(), H, W, OH, OW, n);
    CUDA_CHECK_LAST();
    return gi;
}

Tensor avg_pool2d_forward(const Tensor& x, int KH, int KW, int sh, int sw, int ph, int pw) {
    Tensor in = ensure_dense(x);
    int N = static_cast<int>(in.size(0)), C = static_cast<int>(in.size(1));
    int H = static_cast<int>(in.size(2)), W = static_cast<int>(in.size(3));
    int OH = (H + 2 * ph - KH) / sh + 1;
    int OW = (W + 2 * pw - KW) / sw + 1;
    Tensor out = Tensor::empty({N, C, OH, OW}, DType::Float32, x.device());
    int64_t n = out.numel();
    if (n == 0) return out;
    kernels::avgpool2d_kernel<<<grid_for(n), kernels::kBlockSize>>>(
        out.data<float>(), in.data<float>(), H, W, KH, KW, OH, OW, sh, sw, ph, pw, n);
    CUDA_CHECK_LAST();
    return out;
}

Tensor avg_pool2d_backward(const Tensor& grad, const Shape& input_shape, int KH, int KW,
                           int sh, int sw, int ph, int pw) {
    Tensor g = ensure_dense(grad);
    Tensor gi = Tensor::zeros(input_shape, DType::Float32, grad.device());
    int H = static_cast<int>(input_shape[2]), W = static_cast<int>(input_shape[3]);
    int OH = static_cast<int>(g.size(2)), OW = static_cast<int>(g.size(3));
    int64_t n = g.numel();
    if (n == 0) return gi;
    kernels::avgpool2d_backward_kernel<<<grid_for(n), kernels::kBlockSize>>>(
        gi.data<float>(), g.data<float>(), H, W, KH, KW, OH, OW, sh, sw, ph, pw, n);
    CUDA_CHECK_LAST();
    return gi;
}

Tensor reduce_dim_arg(const Tensor& x, int dim, bool is_min, Tensor* values_out) {
    int d = normalize_dim(dim, x.ndim());
    Tensor src = ensure_dense(x);
    int64_t outer, D, inner;
    split_dims(src.shape(), d, outer, D, inner);
    Shape out_shape = src.shape();
    out_shape[d] = 1;

    Tensor arg = Tensor::empty(out_shape, DType::Int32, x.device());
    Tensor val = Tensor::empty(out_shape, DType::Float32, x.device());
    int64_t n = outer * inner;
    if (n > 0) {
        kernels::reduce_dim_max<<<grid_for(n), kernels::kBlockSize>>>(
            val.data<float>(), arg.data<int32_t>(), src.data<float>(), outer, D, inner, is_min);
        CUDA_CHECK_LAST();
    }
    if (values_out) *values_out = val;
    return arg;
}

Tensor scatter_dim_grad(const Tensor& grad, const Tensor& arg, const Shape& input_shape, int dim) {
    int d = normalize_dim(dim, static_cast<int64_t>(input_shape.size()));
    Tensor g = ensure_dense(grad);
    Tensor a = ensure_dense(arg);
    int64_t outer, D, inner;
    split_dims(input_shape, d, outer, D, inner);
    Tensor gi = Tensor::zeros(input_shape, DType::Float32, grad.device());
    int64_t n = outer * inner;
    if (n == 0) return gi;
    kernels::reduce_dim_max_backward<<<grid_for(n), kernels::kBlockSize>>>(
        gi.data<float>(), g.data<float>(), a.data<int32_t>(), outer, D, inner);
    CUDA_CHECK_LAST();
    return gi;
}

Tensor expand_dim_grad(const Tensor& grad, const Shape& input_shape, int dim, float scale) {
    Tensor g = ensure_dense(grad);
    Tensor gi = Tensor::empty(input_shape, DType::Float32, grad.device());
    int64_t total = gi.numel();
    if (total == 0) return gi;
    int64_t D = total, inner = 1;
    if (dim >= 0) {
        int d = normalize_dim(dim, static_cast<int64_t>(input_shape.size()));
        int64_t outer;
        split_dims(input_shape, d, outer, D, inner);
    }
    kernels::expand_dim_backward<<<grid_for(total), kernels::kBlockSize>>>(
        gi.data<float>(), g.data<float>(), D, inner, total, scale);
    CUDA_CHECK_LAST();
    return gi;
}

Tensor nll_loss_forward(const Tensor& log_probs, const Tensor& targets,
                        int ignore_index, float label_smoothing, bool mean_reduction,
                        float& out_norm) {
    Tensor lp = ensure_dense(log_probs);
    Tensor tg = ensure_dense(targets);
    if (tg.dtype() != DType::Int32)
        throw std::runtime_error("nll_loss: targets must be int32");
    int64_t cols = lp.size(-1);
    int64_t rows = lp.numel() / std::max<int64_t>(cols, 1);
    if (tg.numel() != rows)
        throw std::runtime_error("nll_loss: expected " + std::to_string(rows) +
                                 " targets, got " + std::to_string(tg.numel()));

    Tensor per_row = Tensor::empty({rows}, DType::Float32, lp.device());
    kernels::nll_loss_kernel<<<grid_for(rows), kernels::kBlockSize>>>(
        per_row.data<float>(), lp.data<float>(), tg.data<int32_t>(),
        rows, cols, ignore_index, label_smoothing);
    CUDA_CHECK_LAST();

    int64_t valid = rows;
    if (ignore_index >= 0) {
        Tensor count = Tensor::zeros({1}, DType::Int32, lp.device());
        kernels::count_valid_targets<<<grid_for(rows), kernels::kBlockSize>>>(
            count.data<int32_t>(), tg.data<int32_t>(), rows, ignore_index);
        CUDA_CHECK_LAST();
        valid = static_cast<int64_t>(count.item());
        if (valid <= 0) valid = 1;
    }
    out_norm = mean_reduction ? 1.f / static_cast<float>(valid) : 1.f;
    Tensor total = per_row.sum(-1, false);
    return mean_reduction ? total.mul_scalar(out_norm) : total;
}

Tensor nll_loss_backward(const Tensor& grad, const Tensor& targets, const Shape& lp_shape,
                         int ignore_index, float label_smoothing, float norm) {
    Tensor g  = ensure_dense(grad);
    Tensor tg = ensure_dense(targets);
    int64_t cols = lp_shape.back();
    int64_t rows = numel_of(lp_shape) / std::max<int64_t>(cols, 1);
    Tensor gi = Tensor::empty(lp_shape, DType::Float32, grad.device());
    kernels::nll_loss_backward_kernel<<<grid_for(rows * cols), kernels::kBlockSize>>>(
        gi.data<float>(), g.data<float>(), tg.data<int32_t>(),
        rows, cols, ignore_index, label_smoothing, norm);
    CUDA_CHECK_LAST();
    return gi;
}

} // namespace detail

// ===============================================================
// Views and shape manipulation (differentiable)
// ===============================================================
Tensor Tensor::contiguous() const {
    if (is_contiguous()) return *this;
    Tensor out = detail::materialize(*this);
    if (any_requires_grad({*this})) {
        auto node = std::make_shared<autograd::IdentityBackward>("ContiguousBackward");
        attach_grad_fn(out, node, {*this});
    }
    return out;
}

Tensor Tensor::clone() const {
    Tensor out = detail::materialize(*this);
    if (any_requires_grad({*this})) {
        auto node = std::make_shared<autograd::IdentityBackward>("CloneBackward");
        attach_grad_fn(out, node, {*this});
    } else {
        out.impl()->requires_grad = impl_->requires_grad;
    }
    return out;
}

Tensor Tensor::reshape(const Shape& new_shape) const {
    int64_t total = numel();
    Shape actual = new_shape;
    int infer = -1;
    int64_t known = 1;
    for (int i = 0; i < static_cast<int>(actual.size()); ++i) {
        if (actual[i] == -1) {
            if (infer >= 0) throw std::runtime_error("reshape: only one dimension can be -1");
            infer = i;
        } else {
            known *= actual[i];
        }
    }
    if (infer >= 0) {
        if (known == 0 || total % known != 0)
            throw std::runtime_error("reshape: cannot infer dimension for " +
                                     shape_to_string(new_shape));
        actual[infer] = total / known;
        known *= actual[infer];
    }
    if (known != total)
        throw std::runtime_error("reshape: cannot reshape " + shape_to_string(shape()) +
                                 " (" + std::to_string(total) + " elements) into " +
                                 shape_to_string(actual));

    Tensor src = is_contiguous() ? *this : detail::materialize(*this);
    Tensor out = detail::make_view(src, actual, contiguous_strides(actual),
                                   src.impl()->storage_offset());
    if (any_requires_grad({*this})) {
        auto node = std::make_shared<autograd::ReshapeBackward>(shape());
        attach_grad_fn(out, node, {*this});
    }
    return out;
}

Tensor Tensor::view(const Shape& shape) const { return reshape(shape); }

Tensor Tensor::transpose(int dim0, int dim1) const {
    int d0 = normalize_dim(dim0, ndim());
    int d1 = normalize_dim(dim1, ndim());
    Shape   s = shape();
    Strides st = strides();
    std::swap(s[d0], s[d1]);
    std::swap(st[d0], st[d1]);
    Tensor out = detail::make_view(*this, s, st, impl_->storage_offset());
    if (any_requires_grad({*this})) {
        auto node = std::make_shared<autograd::TransposeBackward>(d0, d1);
        attach_grad_fn(out, node, {*this});
    }
    return out;
}

Tensor Tensor::permute(const std::vector<int>& dims) const {
    if (static_cast<int>(dims.size()) != static_cast<int>(ndim()))
        throw std::runtime_error("permute: expected " + std::to_string(ndim()) + " dimensions");
    Shape   s(dims.size());
    Strides st(dims.size());
    std::vector<int> norm(dims.size());
    for (size_t i = 0; i < dims.size(); ++i) {
        norm[i] = normalize_dim(dims[i], ndim());
        s[i]  = shape()[norm[i]];
        st[i] = strides()[norm[i]];
    }
    Tensor out = detail::make_view(*this, s, st, impl_->storage_offset());
    if (any_requires_grad({*this})) {
        auto node = std::make_shared<autograd::PermuteBackward>(norm);
        attach_grad_fn(out, node, {*this});
    }
    return out;
}

Tensor Tensor::unsqueeze(int dim) const {
    int nd = static_cast<int>(ndim());
    int d = dim < 0 ? dim + nd + 1 : dim;
    if (d < 0 || d > nd) throw std::runtime_error("unsqueeze: dimension out of range");
    Shape   s  = shape();
    Strides st = strides();
    int64_t stride = (d < nd) ? st[d] * s[d] : 1;
    s.insert(s.begin() + d, 1);
    st.insert(st.begin() + d, stride);
    Tensor out = detail::make_view(*this, s, st, impl_->storage_offset());
    if (any_requires_grad({*this})) {
        auto node = std::make_shared<autograd::ReshapeBackward>(shape());
        attach_grad_fn(out, node, {*this});
    }
    return out;
}

Tensor Tensor::squeeze(int dim) const {
    Shape   s;
    Strides st;
    if (dim >= 0) {
        int d = normalize_dim(dim, ndim());
        for (int i = 0; i < static_cast<int>(ndim()); ++i) {
            if (i == d && shape()[i] == 1) continue;
            s.push_back(shape()[i]);
            st.push_back(strides()[i]);
        }
    } else {
        for (int i = 0; i < static_cast<int>(ndim()); ++i) {
            if (shape()[i] == 1) continue;
            s.push_back(shape()[i]);
            st.push_back(strides()[i]);
        }
    }
    if (s.empty()) { s.push_back(1); st.push_back(1); }
    Tensor out = detail::make_view(*this, s, st, impl_->storage_offset());
    if (any_requires_grad({*this})) {
        auto node = std::make_shared<autograd::ReshapeBackward>(shape());
        attach_grad_fn(out, node, {*this});
    }
    return out;
}

Tensor Tensor::flatten(int start, int end) const {
    int nd = static_cast<int>(ndim());
    int s = normalize_dim(start, nd);
    int e = normalize_dim(end, nd);
    if (s > e) throw std::runtime_error("flatten: start dim is after end dim");
    Shape out_shape;
    for (int i = 0; i < s; ++i) out_shape.push_back(shape()[i]);
    int64_t flat = 1;
    for (int i = s; i <= e; ++i) flat *= shape()[i];
    out_shape.push_back(flat);
    for (int i = e + 1; i < nd; ++i) out_shape.push_back(shape()[i]);
    return reshape(out_shape);
}

Tensor Tensor::expand(const Shape& new_shape) const {
    int nd_new = static_cast<int>(new_shape.size());
    int nd_src = static_cast<int>(ndim());
    if (nd_new < nd_src) throw std::runtime_error("expand: cannot reduce rank");
    Strides st(nd_new, 0);
    Shape   s = new_shape;
    for (int i = 0; i < nd_new; ++i) {
        int j = i - (nd_new - nd_src);
        if (j < 0) { st[i] = 0; continue; }
        if (s[i] == -1) s[i] = shape()[j];
        if (shape()[j] == 1)      st[i] = 0;
        else if (shape()[j] == s[i]) st[i] = strides()[j];
        else throw std::runtime_error("expand: cannot expand dimension " + std::to_string(j) +
                                      " from " + std::to_string(shape()[j]) + " to " +
                                      std::to_string(s[i]));
    }
    Tensor out = detail::make_view(*this, s, st, impl_->storage_offset());
    if (any_requires_grad({*this})) {
        auto node = std::make_shared<autograd::ExpandBackward>(shape());
        attach_grad_fn(out, node, {*this});
    }
    return out;
}

Tensor Tensor::slice(int dim, int64_t start, int64_t end, int64_t step) const {
    int d = normalize_dim(dim, ndim());
    int64_t n = shape()[d];
    if (start < 0) start += n;
    if (end   < 0) end   += n;
    start = std::max<int64_t>(0, std::min(start, n));
    end   = std::max<int64_t>(start, std::min(end, n));
    if (step <= 0) throw std::runtime_error("slice: step must be positive");

    Shape   s  = shape();
    Strides st = strides();
    s[d]  = (end - start + step - 1) / step;
    st[d] = strides()[d] * step;
    int64_t offset = impl_->storage_offset() + start * strides()[d];

    Tensor out = detail::make_view(*this, s, st, offset);
    if (any_requires_grad({*this})) {
        auto node = std::make_shared<autograd::SliceBackward>(shape(), d, start, end, step);
        attach_grad_fn(out, node, {*this});
    }
    return out;
}

Tensor Tensor::narrow(int dim, int64_t start, int64_t length) const {
    return slice(dim, start, start + length, 1);
}

Tensor Tensor::select(int dim, int64_t idx) const {
    int d = normalize_dim(dim, ndim());
    Tensor s = slice(d, idx, idx + 1, 1);
    Shape out_shape;
    for (int i = 0; i < static_cast<int>(ndim()); ++i)
        if (i != d) out_shape.push_back(shape()[i]);
    if (out_shape.empty()) out_shape.push_back(1);
    return s.reshape(out_shape);
}

Tensor Tensor::index_select(int dim, const Tensor& index) const {
    int d = normalize_dim(dim, ndim());
    Tensor out = detail::index_select_forward(*this, d, index);
    if (any_requires_grad({*this})) {
        auto node = std::make_shared<autograd::IndexSelectBackward>(shape(), d, index);
        attach_grad_fn(out, node, {*this});
    }
    return out;
}

Tensor Tensor::cat(const std::vector<Tensor>& tensors, int dim) {
    if (tensors.empty()) throw std::runtime_error("cat: empty tensor list");
    int nd = static_cast<int>(tensors[0].ndim());
    int d = normalize_dim(dim, nd);

    Shape out_shape = tensors[0].shape();
    int64_t total = 0;
    std::vector<int64_t> sizes;
    for (const auto& t : tensors) {
        if (static_cast<int>(t.ndim()) != nd)
            throw std::runtime_error("cat: tensors must have the same rank");
        for (int i = 0; i < nd; ++i)
            if (i != d && t.shape()[i] != out_shape[i])
                throw std::runtime_error("cat: sizes must match except along dim " +
                                         std::to_string(d));
        sizes.push_back(t.shape()[d]);
        total += t.shape()[d];
    }
    out_shape[d] = total;

    Tensor out = Tensor::empty(out_shape, tensors[0].dtype(), tensors[0].device());
    int64_t offset = 0;
    for (const auto& t : tensors) {
        Tensor view = out.detach().narrow(d, offset, t.shape()[d]);
        detail::scatter_into_view(view, t.detach());
        offset += t.shape()[d];
    }
    if (any_requires_grad(tensors)) {
        auto node = std::make_shared<autograd::CatBackward>(sizes, d);
        attach_grad_fn(out, node, tensors);
    }
    return out;
}

Tensor Tensor::stack(const std::vector<Tensor>& tensors, int dim) {
    std::vector<Tensor> expanded;
    expanded.reserve(tensors.size());
    for (const auto& t : tensors) expanded.push_back(t.unsqueeze(dim));
    return cat(expanded, dim);
}

// ===============================================================
// Elementwise arithmetic
// ===============================================================
Tensor Tensor::add(const Tensor& o, float alpha) const {
    Tensor out = (alpha == 1.f)
        ? binary_apply(*this, o, kernels::AddOp{}, "add")
        : binary_apply(*this, o, kernels::AxpbyOp{1.f, alpha}, "add");
    if (any_requires_grad({*this, o})) {
        auto node = std::make_shared<autograd::AddBackward>(shape(), o.shape(), alpha);
        attach_grad_fn(out, node, {*this, o});
    }
    return out;
}

Tensor Tensor::sub(const Tensor& o, float alpha) const { return add(o, -alpha); }

Tensor Tensor::mul(const Tensor& o) const {
    Tensor out = binary_apply(*this, o, kernels::MulOp{}, "mul");
    if (any_requires_grad({*this, o})) {
        auto node = std::make_shared<autograd::MulBackward>(*this, o);
        attach_grad_fn(out, node, {*this, o});
    }
    return out;
}

Tensor Tensor::div(const Tensor& o) const {
    Tensor out = binary_apply(*this, o, kernels::DivOp{}, "div");
    if (any_requires_grad({*this, o})) {
        auto node = std::make_shared<autograd::DivBackward>(*this, o);
        attach_grad_fn(out, node, {*this, o});
    }
    return out;
}

Tensor Tensor::maximum(const Tensor& o) const {
    Tensor out = binary_apply(*this, o, kernels::MaxBinOp{}, "maximum");
    if (any_requires_grad({*this, o})) {
        auto node = std::make_shared<autograd::MaximumBackward>(*this, o, false);
        attach_grad_fn(out, node, {*this, o});
    }
    return out;
}

Tensor Tensor::minimum(const Tensor& o) const {
    Tensor out = binary_apply(*this, o, kernels::MinBinOp{}, "minimum");
    if (any_requires_grad({*this, o})) {
        auto node = std::make_shared<autograd::MaximumBackward>(*this, o, true);
        attach_grad_fn(out, node, {*this, o});
    }
    return out;
}

Tensor Tensor::add_scalar(float s) const {
    Tensor out = unary_apply(*this, kernels::AddScalarOp{s}, "add_scalar");
    if (any_requires_grad({*this})) {
        auto node = std::make_shared<autograd::IdentityBackward>("AddScalarBackward");
        attach_grad_fn(out, node, {*this});
    }
    return out;
}

Tensor Tensor::mul_scalar(float s) const {
    Tensor out = unary_apply(*this, kernels::MulScalarOp{s}, "mul_scalar");
    if (any_requires_grad({*this})) {
        auto node = std::make_shared<autograd::ScalarMulBackward>(s);
        attach_grad_fn(out, node, {*this});
    }
    return out;
}

Tensor Tensor::rsub(float s) const {
    Tensor out = unary_apply(*this, kernels::RsubOp{s}, "rsub");
    if (any_requires_grad({*this})) {
        auto node = std::make_shared<autograd::ScalarMulBackward>(-1.f);
        attach_grad_fn(out, node, {*this});
    }
    return out;
}

Tensor Tensor::rdiv(float s) const {
    // s / x  =  s * (1/x)
    return reciprocal().mul_scalar(s);
}

Tensor Tensor::neg() const {
    Tensor out = unary_apply(*this, kernels::NegOp{}, "neg");
    if (any_requires_grad({*this})) {
        auto node = std::make_shared<autograd::NegBackward>();
        attach_grad_fn(out, node, {*this});
    }
    return out;
}

Tensor Tensor::pow(float e) const {
    Tensor out = unary_apply(*this, kernels::PowOp{e}, "pow");
    if (any_requires_grad({*this})) {
        auto node = std::make_shared<autograd::PowBackward>(*this, e);
        attach_grad_fn(out, node, {*this});
    }
    return out;
}

Tensor Tensor::sqrt() const {
    Tensor out = unary_apply(*this, kernels::SqrtOp{}, "sqrt");
    if (any_requires_grad({*this})) {
        auto node = std::make_shared<autograd::SqrtBackward>(out);
        attach_grad_fn(out, node, {*this});
    }
    return out;
}

Tensor Tensor::rsqrt() const {
    Tensor out = unary_apply(*this, kernels::RsqrtOp{}, "rsqrt");
    if (any_requires_grad({*this})) {
        auto node = std::make_shared<autograd::RsqrtBackward>(out);
        attach_grad_fn(out, node, {*this});
    }
    return out;
}

Tensor Tensor::exp() const {
    Tensor out = unary_apply(*this, kernels::ExpOp{}, "exp");
    if (any_requires_grad({*this})) {
        auto node = std::make_shared<autograd::ExpBackward>(out);
        attach_grad_fn(out, node, {*this});
    }
    return out;
}

Tensor Tensor::log() const {
    Tensor out = unary_apply(*this, kernels::LogOp{}, "log");
    if (any_requires_grad({*this})) {
        auto node = std::make_shared<autograd::LogBackward>(*this);
        attach_grad_fn(out, node, {*this});
    }
    return out;
}

Tensor Tensor::abs() const {
    Tensor out = unary_apply(*this, kernels::AbsOp{}, "abs");
    if (any_requires_grad({*this})) {
        auto node = std::make_shared<autograd::AbsBackward>(*this);
        attach_grad_fn(out, node, {*this});
    }
    return out;
}

Tensor Tensor::reciprocal() const {
    Tensor out = unary_apply(*this, kernels::ReciprocalOp{}, "reciprocal");
    if (any_requires_grad({*this})) {
        auto node = std::make_shared<autograd::ReciprocalBackward>(out);
        attach_grad_fn(out, node, {*this});
    }
    return out;
}

Tensor Tensor::clamp(float lo, float hi) const {
    Tensor out = unary_apply(*this, kernels::ClampOp{lo, hi}, "clamp");
    if (any_requires_grad({*this})) {
        auto node = std::make_shared<autograd::ClampBackward>(*this, lo, hi);
        attach_grad_fn(out, node, {*this});
    }
    return out;
}

Tensor Tensor::sign() const { return unary_apply(*this, kernels::SignOp{}, "sign"); }
Tensor Tensor::gt(float s) const { return unary_apply(*this, kernels::GtScalarOp{s}, "gt"); }
Tensor Tensor::lt(float s) const { return unary_apply(*this, kernels::LtScalarOp{s}, "lt"); }
Tensor Tensor::ge(float s) const { return unary_apply(*this, kernels::GeScalarOp{s}, "ge"); }
Tensor Tensor::le(float s) const { return unary_apply(*this, kernels::LeScalarOp{s}, "le"); }
Tensor Tensor::eq(const Tensor& o) const { return binary_apply(*this, o, kernels::EqOp{}, "eq"); }

Tensor Tensor::operator+(const Tensor& o) const { return add(o); }
Tensor Tensor::operator-(const Tensor& o) const { return sub(o); }
Tensor Tensor::operator*(const Tensor& o) const { return mul(o); }
Tensor Tensor::operator/(const Tensor& o) const { return div(o); }
Tensor Tensor::operator-()                const { return neg(); }
Tensor Tensor::operator+(float s)         const { return add_scalar(s); }
Tensor Tensor::operator-(float s)         const { return add_scalar(-s); }
Tensor Tensor::operator*(float s)         const { return mul_scalar(s); }
Tensor Tensor::operator/(float s)         const { return mul_scalar(1.f / s); }
Tensor& Tensor::operator+=(const Tensor& o) { *this = add(o); return *this; }
Tensor& Tensor::operator-=(const Tensor& o) { *this = sub(o); return *this; }
Tensor& Tensor::operator*=(const Tensor& o) { *this = mul(o); return *this; }
Tensor& Tensor::operator*=(float s)         { *this = mul_scalar(s); return *this; }

// ===============================================================
// Matrix products
// ===============================================================
Tensor Tensor::mm(const Tensor& o) const {
    if (ndim() != 2 || o.ndim() != 2)
        throw std::runtime_error("mm: both tensors must be 2-D");
    if (size(1) != o.size(0))
        throw std::runtime_error("mm: shape mismatch " + shape_to_string(shape()) +
                                 " @ " + shape_to_string(o.shape()));
    detail::check_cuda(*this, "mm");
    detail::check_float(*this, "mm");
    check_same_device(*this, o, "mm");

    Tensor a = ensure_dense(*this), b = ensure_dense(o);
    int M = static_cast<int>(size(0)), K = static_cast<int>(size(1)), N = static_cast<int>(o.size(1));
    Tensor out = Tensor::empty({M, N}, DType::Float32, device());
    kernels::launch_gemm(out.data<float>(), a.data<float>(), b.data<float>(),
                         M, N, K, false, false);
    CUDA_CHECK_LAST();

    if (any_requires_grad({*this, o})) {
        auto node = std::make_shared<autograd::MatmulBackward>(a, b);
        attach_grad_fn(out, node, {*this, o});
    }
    return out;
}

Tensor Tensor::bmm(const Tensor& o) const {
    if (ndim() != 3 || o.ndim() != 3)
        throw std::runtime_error("bmm: both tensors must be 3-D");
    if (size(2) != o.size(1))
        throw std::runtime_error("bmm: shape mismatch " + shape_to_string(shape()) +
                                 " @ " + shape_to_string(o.shape()));
    detail::check_cuda(*this, "bmm");
    check_same_device(*this, o, "bmm");

    int64_t Ba = size(0), Bb = o.size(0);
    int64_t B  = std::max(Ba, Bb);
    if (Ba != Bb && Ba != 1 && Bb != 1)
        throw std::runtime_error("bmm: incompatible batch sizes");

    Tensor a = ensure_dense(*this), b = ensure_dense(o);
    int M = static_cast<int>(size(1)), K = static_cast<int>(size(2)), N = static_cast<int>(o.size(2));
    Tensor out = Tensor::empty({B, M, N}, DType::Float32, device());
    kernels::launch_batched_gemm(out.data<float>(), a.data<float>(), b.data<float>(),
                                 static_cast<int>(B), M, N, K, false, false,
                                 (Ba == 1 ? 0 : static_cast<int64_t>(M) * K),
                                 (Bb == 1 ? 0 : static_cast<int64_t>(K) * N),
                                 static_cast<int64_t>(M) * N);
    CUDA_CHECK_LAST();

    if (any_requires_grad({*this, o})) {
        auto node = std::make_shared<autograd::BmmBackward>(a, b);
        attach_grad_fn(out, node, {*this, o});
    }
    return out;
}

Tensor Tensor::matmul(const Tensor& o) const {
    const int na = static_cast<int>(ndim()), nb = static_cast<int>(o.ndim());
    if (na == 2 && nb == 2) return mm(o);

    if (na == 1 && nb == 1) return mul(o).sum(-1, false);
    if (na == 1) return unsqueeze(0).matmul(o).squeeze(0);
    if (nb == 1) return matmul(o.unsqueeze(1)).squeeze(-1);

    // [..., M, K] @ [K, N] : fold the leading dims into the row dimension
    if (nb == 2) {
        Shape flat = {numel() / size(-1), size(-1)};
        Tensor r = reshape(flat).mm(o);
        Shape out_shape = shape();
        out_shape.back() = o.size(1);
        return r.reshape(out_shape);
    }

    // General batched case: broadcast the batch dims, then bmm
    Shape batch_a(shape().begin(), shape().end() - 2);
    Shape batch_b(o.shape().begin(), o.shape().end() - 2);
    Shape batch = broadcast_shapes(batch_a, batch_b);
    int64_t B = numel_of(batch);

    Shape ea = batch; ea.push_back(size(-2));   ea.push_back(size(-1));
    Shape eb = batch; eb.push_back(o.size(-2)); eb.push_back(o.size(-1));
    Tensor a3 = expand(ea).reshape({B, size(-2), size(-1)});
    Tensor b3 = o.expand(eb).reshape({B, o.size(-2), o.size(-1)});
    Tensor r  = a3.bmm(b3);

    Shape out_shape = batch;
    out_shape.push_back(size(-2));
    out_shape.push_back(o.size(-1));
    return r.reshape(out_shape);
}

Tensor Tensor::dot(const Tensor& o) const {
    if (ndim() != 1 || o.ndim() != 1) throw std::runtime_error("dot: both tensors must be 1-D");
    return mul(o).sum(-1, false);
}

Tensor Tensor::outer(const Tensor& o) const {
    if (ndim() != 1 || o.ndim() != 1) throw std::runtime_error("outer: both tensors must be 1-D");
    return reshape({numel(), 1}).mm(o.reshape({1, o.numel()}));
}

// ===============================================================
// Reductions
// ===============================================================
Tensor Tensor::sum(int dim, bool keepdim) const {
    detail::check_cuda(*this, "sum");
    detail::check_float(*this, "sum");
    Tensor src = ensure_dense(*this);

    Tensor out;
    if (dim < 0) {
        int64_t n = src.numel();
        int blocks = std::min(kernels::grid1d(n), 1024);
        Tensor partial = Tensor::empty({blocks}, DType::Float32, device());
        kernels::reduce_sum_partial<<<blocks, kernels::kBlockSize>>>(
            partial.data<float>(), src.data<float>(), n);
        CUDA_CHECK_LAST();
        out = Tensor::empty({1}, DType::Float32, device());
        kernels::reduce_sum_partial<<<1, kernels::kBlockSize>>>(
            out.data<float>(), partial.data<float>(), blocks);
        CUDA_CHECK_LAST();
        if (keepdim) out = out.detach().reshape(Shape(ndim(), 1));
    } else {
        int d = normalize_dim(dim, ndim());
        int64_t outer, D, inner;
        split_dims(src.shape(), d, outer, D, inner);
        Shape out_shape = shape();
        out_shape[d] = 1;
        out = Tensor::empty(out_shape, DType::Float32, device());
        int64_t n = outer * inner;
        if (n > 0) {
            if (inner <= 4 && D >= 128) {
                kernels::reduce_dim_sum_block<<<static_cast<int>(n), kernels::kBlockSize>>>(
                    out.data<float>(), src.data<float>(), D, inner);
            } else {
                kernels::reduce_dim_sum<<<grid_for(n), kernels::kBlockSize>>>(
                    out.data<float>(), src.data<float>(), outer, D, inner);
            }
            CUDA_CHECK_LAST();
        }
        if (!keepdim) {
            Shape squeezed;
            for (int i = 0; i < static_cast<int>(ndim()); ++i)
                if (i != d) squeezed.push_back(shape()[i]);
            if (squeezed.empty()) squeezed.push_back(1);
            out = detail::make_view(out, squeezed, contiguous_strides(squeezed), 0);
        }
    }

    if (any_requires_grad({*this})) {
        auto node = std::make_shared<autograd::SumBackward>(shape(), dim, keepdim);
        attach_grad_fn(out, node, {*this});
    }
    return out;
}

Tensor Tensor::mean(int dim, bool keepdim) const {
    detail::check_cuda(*this, "mean");
    int64_t n = (dim < 0) ? numel() : size(dim);
    if (n == 0) throw std::runtime_error("mean: reduction over an empty dimension");

    // sum() already carries autograd, so just scale it
    Tensor s = sum(dim, keepdim);
    return s.mul_scalar(1.f / static_cast<float>(n));
}

Tensor Tensor::max(int dim, bool keepdim) const {
    detail::check_cuda(*this, "max");
    detail::check_float(*this, "max");
    if (dim < 0) {
        // Reduce everything. With autograd on, go through the flat view so the
        // gradient can be routed back to the winning element.
        if (any_requires_grad({*this})) return reshape({numel()}).max(0, false);
        Tensor src = ensure_dense(*this);
        int64_t n = src.numel();
        int blocks = std::min(kernels::grid1d(n), 1024);
        Tensor partial = Tensor::empty({blocks}, DType::Float32, device());
        kernels::reduce_max_partial<<<blocks, kernels::kBlockSize>>>(
            partial.data<float>(), src.data<float>(), n);
        Tensor out = Tensor::empty({1}, DType::Float32, device());
        kernels::reduce_max_partial<<<1, kernels::kBlockSize>>>(
            out.data<float>(), partial.data<float>(), blocks);
        CUDA_CHECK_LAST();
        return out;
    }

    int d = normalize_dim(dim, ndim());
    Tensor vals;
    Tensor arg = detail::reduce_dim_arg(*this, d, false, &vals);
    Tensor out = vals;
    if (any_requires_grad({*this})) {
        auto node = std::make_shared<autograd::MaxMinBackward>(shape(), d, arg);
        attach_grad_fn(out, node, {*this});
    }
    if (!keepdim) out = out.squeeze(d);
    return out;
}

Tensor Tensor::min(int dim, bool keepdim) const {
    detail::check_cuda(*this, "min");
    detail::check_float(*this, "min");
    if (dim < 0) {
        if (any_requires_grad({*this})) return reshape({numel()}).min(0, false);
        Tensor src = ensure_dense(*this);
        int64_t n = src.numel();
        int blocks = std::min(kernels::grid1d(n), 1024);
        Tensor partial = Tensor::empty({blocks}, DType::Float32, device());
        kernels::reduce_min_partial<<<blocks, kernels::kBlockSize>>>(
            partial.data<float>(), src.data<float>(), n);
        Tensor out = Tensor::empty({1}, DType::Float32, device());
        kernels::reduce_min_partial<<<1, kernels::kBlockSize>>>(
            out.data<float>(), partial.data<float>(), blocks);
        CUDA_CHECK_LAST();
        return out;
    }
    int d = normalize_dim(dim, ndim());
    Tensor vals;
    Tensor arg = detail::reduce_dim_arg(*this, d, true, &vals);
    Tensor out = vals;
    if (any_requires_grad({*this})) {
        auto node = std::make_shared<autograd::MaxMinBackward>(shape(), d, arg);
        attach_grad_fn(out, node, {*this});
    }
    if (!keepdim) out = out.squeeze(d);
    return out;
}

Tensor Tensor::prod() const {
    Tensor src = ensure_dense(*this);
    int64_t n = src.numel();
    int blocks = std::min(kernels::grid1d(n), 1024);
    Tensor partial = Tensor::empty({blocks}, DType::Float32, device());
    kernels::reduce_prod_partial<<<blocks, kernels::kBlockSize>>>(
        partial.data<float>(), src.data<float>(), n);
    Tensor out = Tensor::empty({1}, DType::Float32, device());
    kernels::reduce_prod_partial<<<1, kernels::kBlockSize>>>(
        out.data<float>(), partial.data<float>(), blocks);
    CUDA_CHECK_LAST();
    return out;
}

Tensor Tensor::argmax(int dim) const {
    int d = normalize_dim(dim < 0 ? static_cast<int>(ndim()) - 1 : dim, ndim());
    Tensor arg = detail::reduce_dim_arg(detach(), d, false, nullptr);
    Shape squeezed;
    for (int i = 0; i < static_cast<int>(ndim()); ++i)
        if (i != d) squeezed.push_back(shape()[i]);
    if (squeezed.empty()) squeezed.push_back(1);
    return detail::make_view(arg, squeezed, contiguous_strides(squeezed), 0);
}

Tensor Tensor::argmin(int dim) const {
    int d = normalize_dim(dim < 0 ? static_cast<int>(ndim()) - 1 : dim, ndim());
    Tensor arg = detail::reduce_dim_arg(detach(), d, true, nullptr);
    Shape squeezed;
    for (int i = 0; i < static_cast<int>(ndim()); ++i)
        if (i != d) squeezed.push_back(shape()[i]);
    if (squeezed.empty()) squeezed.push_back(1);
    return detail::make_view(arg, squeezed, contiguous_strides(squeezed), 0);
}

Tensor Tensor::var(int dim, bool keepdim, bool unbiased) const {
    int64_t n = (dim < 0) ? numel() : size(dim);
    Tensor m = mean(dim, true);
    Tensor centered = (dim < 0) ? sub(m.reshape({1})) : sub(m);
    Tensor sq = centered.mul(centered);
    Tensor s  = sq.sum(dim, keepdim);
    float denom = static_cast<float>(unbiased ? (n - 1) : n);
    if (denom <= 0.f) denom = 1.f;
    return s.mul_scalar(1.f / denom);
}

Tensor Tensor::std(int dim, bool keepdim, bool unbiased) const {
    return var(dim, keepdim, unbiased).sqrt();
}

Tensor Tensor::norm(float p, int dim, bool keepdim) const {
    if (p == 1.f) return abs().sum(dim, keepdim);
    if (p == 2.f) return mul(*this).sum(dim, keepdim).sqrt();
    return abs().pow(p).sum(dim, keepdim).pow(1.f / p);
}

// ===============================================================
// Free functions
// ===============================================================
Tensor add(const Tensor& a, const Tensor& b)   { return a.add(b); }
Tensor sub(const Tensor& a, const Tensor& b)   { return a.sub(b); }
Tensor mul(const Tensor& a, const Tensor& b)   { return a.mul(b); }
Tensor div(const Tensor& a, const Tensor& b)   { return a.div(b); }
Tensor matmul(const Tensor& a, const Tensor& b){ return a.matmul(b); }
Tensor bmm(const Tensor& a, const Tensor& b)   { return a.bmm(b); }
Tensor pow(const Tensor& a, float e)           { return a.pow(e); }
Tensor sqrt(const Tensor& a)                   { return a.sqrt(); }
Tensor exp(const Tensor& a)                    { return a.exp(); }
Tensor log(const Tensor& a)                    { return a.log(); }
Tensor abs(const Tensor& a)                    { return a.abs(); }
Tensor neg(const Tensor& a)                    { return a.neg(); }
Tensor clamp(const Tensor& a, float lo, float hi) { return a.clamp(lo, hi); }
Tensor sum(const Tensor& a, int dim, bool k)   { return a.sum(dim, k); }
Tensor mean(const Tensor& a, int dim, bool k)  { return a.mean(dim, k); }
Tensor max(const Tensor& a, int dim, bool k)   { return a.max(dim, k); }
Tensor min(const Tensor& a, int dim, bool k)   { return a.min(dim, k); }
Tensor cat(const std::vector<Tensor>& ts, int dim)   { return Tensor::cat(ts, dim); }
Tensor stack(const std::vector<Tensor>& ts, int dim) { return Tensor::stack(ts, dim); }
Tensor transpose(const Tensor& a, int d0, int d1)    { return a.transpose(d0, d1); }
Tensor reshape(const Tensor& a, const Shape& s)      { return a.reshape(s); }

Tensor where(const Tensor& cond, const Tensor& a, const Tensor& b) {
    // cond * a + (1 - cond) * b keeps this differentiable in a and b
    return cond.mul(a).add(cond.rsub(1.f).mul(b));
}

} // namespace novatorch
