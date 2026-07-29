// Implementations of the differentiable functional ops declared in ops.h.
#include "ops.h"
#include "tensor.h"
#include "internal.h"
#include "../cuda/kernels/common.cuh"
#include "../cuda/kernels/elementwise.cuh"
#include "../cuda/kernels/reduction.cuh"
#include "../cuda/kernels/matmul.cuh"
#include "../cuda/kernels/indexing.cuh"
#include "../cuda/kernels/optim.cuh"
#include "../cuda/kernels/flash_attention.cuh"
#include "../autograd/node.h"
#include "../autograd/functions.h"

#include <cmath>
#include <string>
#include <stdexcept>
#include <algorithm>
#include <limits>

namespace novatorch {
namespace ops {

using autograd::attach_grad_fn;
using autograd::any_requires_grad;

namespace {

Tensor dense(const Tensor& t) { return t.is_contiguous() ? t : detail::materialize(t); }

// Non-differentiable GEMM used inside fused backward passes
Tensor raw_gemm(const Tensor& a, const Tensor& b, bool transA, bool transB) {
    Tensor A = dense(a), B = dense(b);
    int M = static_cast<int>(transA ? A.size(1) : A.size(0));
    int K = static_cast<int>(transA ? A.size(0) : A.size(1));
    int N = static_cast<int>(transB ? B.size(0) : B.size(1));
    Tensor out = Tensor::empty({M, N}, DType::Float32, a.device());
    kernels::launch_gemm(out.data<float>(), A.data<float>(), B.data<float>(),
                         M, N, K, transA, transB);
    CUDA_CHECK_LAST();
    return out;
}

Tensor apply_reduction(const Tensor& per_element, const std::string& reduction) {
    if (reduction == "none") return per_element;
    if (reduction == "sum")  return per_element.sum(-1, false);
    if (reduction == "mean") return per_element.mean(-1, false);
    throw std::runtime_error("unknown reduction '" + reduction + "' (expected mean|sum|none)");
}

// y = x @ W^T (+ b), fused so no transposed copy of W is materialized
class LinearBackward : public autograd::AutogradNode {
public:
    LinearBackward(const Tensor& x2, const Tensor& w, Shape x_shape, bool has_bias)
        : AutogradNode("LinearBackward"), x2_(x2), w_(w),
          x_shape_(std::move(x_shape)), has_bias_(has_bias) {}

    std::vector<Tensor> apply(std::vector<Tensor>&& g) override {
        Tensor gy = dense(g[0]);
        int64_t out_features = w_.get().size(0);
        gy = gy.reshape({gy.numel() / out_features, out_features});

        Tensor gx = raw_gemm(gy, w_.get(), false, false);          // [rows, in]
        Tensor gw = raw_gemm(gy, x2_.get(), true, false);          // [out, in]
        std::vector<Tensor> grads = {gx.reshape(x_shape_), gw};
        if (has_bias_) grads.push_back(gy.sum(0, false));
        return grads;
    }
    void release_saved() override { x2_ = autograd::SavedTensor(); w_ = autograd::SavedTensor(); }

private:
    autograd::SavedTensor x2_, w_;
    Shape x_shape_;
    bool has_bias_;
};

// Elementwise unary launch (no autograd; the caller attaches the node)
template<typename Op>
Tensor unary_raw(const Tensor& x, Op op, const char* name) {
    detail::check_cuda(x, name);
    detail::check_float(x, name);
    Tensor src = dense(x);
    Tensor out = Tensor::empty(x.shape(), DType::Float32, x.device());
    int64_t n = out.numel();
    if (n == 0) return out;
    kernels::unary_kernel<Op><<<kernels::grid1d(n), kernels::kBlockSize>>>(
        out.data<float>(), src.data<float>(), n, op);
    CUDA_CHECK_LAST();
    return out;
}

} // namespace

// ===============================================================
// Activations
// ===============================================================
Tensor relu(const Tensor& x) {
    Tensor out = unary_raw(x, kernels::ReluOp{}, "relu");
    if (any_requires_grad({x})) {
        auto node = std::make_shared<autograd::ReluBackward>(x);
        attach_grad_fn(out, node, {x});
    }
    return out;
}

Tensor sigmoid(const Tensor& x) {
    Tensor out = unary_raw(x, kernels::SigmoidOp{}, "sigmoid");
    if (any_requires_grad({x})) {
        auto node = std::make_shared<autograd::SigmoidBackward>(out);
        attach_grad_fn(out, node, {x});
    }
    return out;
}

Tensor tanh(const Tensor& x) {
    Tensor out = unary_raw(x, kernels::TanhOp{}, "tanh");
    if (any_requires_grad({x})) {
        auto node = std::make_shared<autograd::TanhBackward>(out);
        attach_grad_fn(out, node, {x});
    }
    return out;
}

Tensor gelu(const Tensor& x) {
    Tensor out = unary_raw(x, kernels::GeluOp{}, "gelu");
    if (any_requires_grad({x})) {
        auto node = std::make_shared<autograd::GeluBackward>(x);
        attach_grad_fn(out, node, {x});
    }
    return out;
}

Tensor silu(const Tensor& x) {
    Tensor out = unary_raw(x, kernels::SiluOp{}, "silu");
    if (any_requires_grad({x})) {
        auto node = std::make_shared<autograd::SiluBackward>(x);
        attach_grad_fn(out, node, {x});
    }
    return out;
}

Tensor leaky_relu(const Tensor& x, float slope) {
    Tensor out = unary_raw(x, kernels::LeakyReluOp{slope}, "leaky_relu");
    if (any_requires_grad({x})) {
        auto node = std::make_shared<autograd::LeakyReluBackward>(x, slope);
        attach_grad_fn(out, node, {x});
    }
    return out;
}

Tensor elu(const Tensor& x, float alpha) {
    Tensor pos = x.clamp(0.f, std::numeric_limits<float>::infinity());
    Tensor neg = x.clamp(-std::numeric_limits<float>::infinity(), 0.f);
    return pos.add(neg.exp().add_scalar(-1.f).mul_scalar(alpha));
}

Tensor softmax(const Tensor& x, int dim) {
    int d = normalize_dim(dim, x.ndim());
    Tensor out = detail::softmax_forward(x, d, false);
    if (any_requires_grad({x})) {
        auto node = std::make_shared<autograd::SoftmaxBackward>(out, d, false);
        attach_grad_fn(out, node, {x});
    }
    return out;
}

Tensor log_softmax(const Tensor& x, int dim) {
    int d = normalize_dim(dim, x.ndim());
    Tensor out = detail::softmax_forward(x, d, true);
    if (any_requires_grad({x})) {
        auto node = std::make_shared<autograd::SoftmaxBackward>(out, d, true);
        attach_grad_fn(out, node, {x});
    }
    return out;
}

Tensor dropout(const Tensor& x, float p, bool training) {
    if (!training || p <= 0.f) return x;
    if (p >= 1.f) return x.mul_scalar(0.f);
    Tensor mask;
    Tensor out = detail::dropout_forward(x, p, mask);
    if (any_requires_grad({x})) {
        auto node = std::make_shared<autograd::DropoutBackward>(mask);
        attach_grad_fn(out, node, {x});
    }
    return out;
}

// ===============================================================
// Layers
// ===============================================================
Tensor linear(const Tensor& x, const Tensor& weight, const Tensor& bias) {
    if (weight.ndim() != 2) throw std::runtime_error("linear: weight must be 2-D");
    int64_t in_features  = weight.size(1);
    int64_t out_features = weight.size(0);
    if (x.size(-1) != in_features)
        throw std::runtime_error("linear: expected last dimension " +
                                 std::to_string(in_features) + ", got " +
                                 std::to_string(x.size(-1)));

    Tensor x2 = dense(x).reshape({x.numel() / in_features, in_features});
    Tensor out2 = raw_gemm(x2, weight, false, true);      // [rows, out]

    Shape out_shape = x.shape();
    out_shape.back() = out_features;

    bool has_bias = bias.defined();
    if (has_bias) {
        // add the bias row-wise
        Tensor b = dense(bias).reshape({1, out_features});
        Tensor sum = Tensor::empty(out2.shape(), DType::Float32, out2.device());
        int64_t rows = out2.size(0);
        std::vector<int64_t> as = {out_features, 1}, bs = {0, 1};
        kernels::broadcast_binary_kernel<kernels::AddOp>
            <<<kernels::grid1d(out2.numel()), kernels::kBlockSize>>>(
                sum.data<float>(), out2.data<float>(), b.data<float>(),
                detail::to_dim_array({rows, out_features}),
                detail::to_dim_array(as), detail::to_dim_array(bs),
                2, out2.numel(), kernels::AddOp{});
        CUDA_CHECK_LAST();
        out2 = sum;
    }

    Tensor out = out2.reshape(out_shape);
    if (any_requires_grad({x, weight, bias})) {
        auto node = std::make_shared<LinearBackward>(x2, weight, x.shape(), has_bias);
        std::vector<Tensor> inputs = {x, weight};
        if (has_bias) inputs.push_back(bias);
        // the reshape above is a plain view of freshly allocated memory
        attach_grad_fn(out, node, inputs);
    }
    return out;
}

Tensor conv2d(const Tensor& x, const Tensor& weight, const Tensor& bias,
              int stride, int padding, int dilation, int groups) {
    if (x.ndim() != 4)      throw std::runtime_error("conv2d: input must be [N, C, H, W]");
    if (weight.ndim() != 4) throw std::runtime_error("conv2d: weight must be [OC, C/groups, KH, KW]");

    if (groups > 1) {
        if (x.size(1) % groups || weight.size(0) % groups)
            throw std::runtime_error("conv2d: channels must be divisible by groups");
        int64_t cg  = x.size(1) / groups;
        int64_t ocg = weight.size(0) / groups;
        std::vector<Tensor> parts;
        for (int g = 0; g < groups; ++g) {
            Tensor xg = x.narrow(1, g * cg, cg);
            Tensor wg = weight.narrow(0, g * ocg, ocg);
            Tensor bg = bias.defined() ? bias.narrow(0, g * ocg, ocg) : Tensor();
            parts.push_back(conv2d(xg, wg, bg, stride, padding, dilation, 1));
        }
        return Tensor::cat(parts, 1);
    }

    const int N = static_cast<int>(x.size(0));
    const int C = static_cast<int>(x.size(1));
    const int H = static_cast<int>(x.size(2));
    const int W = static_cast<int>(x.size(3));
    const int OC = static_cast<int>(weight.size(0));
    const int KH = static_cast<int>(weight.size(2));
    const int KW = static_cast<int>(weight.size(3));
    if (weight.size(1) != C)
        throw std::runtime_error("conv2d: input channels do not match the weight");

    const int OH = (H + 2 * padding - dilation * (KH - 1) - 1) / stride + 1;
    const int OW = (W + 2 * padding - dilation * (KW - 1) - 1) / stride + 1;
    if (OH <= 0 || OW <= 0)
        throw std::runtime_error("conv2d: kernel is larger than the padded input");

    // [N, C*KH*KW, OH*OW]
    Tensor col = detail::im2col(x, KH, KW, stride, stride, padding, padding,
                                dilation, dilation, OH, OW);
    if (any_requires_grad({x})) {
        auto node = std::make_shared<autograd::Im2ColBackward>(
            x.shape(), KH, KW, stride, stride, padding, padding, dilation, dilation, OH, OW);
        attach_grad_fn(col, node, {x});
    }

    Tensor w2  = weight.reshape({OC, static_cast<int64_t>(C) * KH * KW});
    Tensor out = w2.unsqueeze(0).bmm(col);              // [N, OC, OH*OW]
    out = out.reshape({N, OC, OH, OW});

    if (bias.defined())
        out = out.add(bias.reshape({1, OC, 1, 1}));
    return out;
}

Tensor max_pool2d(const Tensor& x, int kernel_size, int stride, int padding) {
    if (stride <= 0) stride = kernel_size;
    Tensor argmax;
    Tensor out = detail::max_pool2d_forward(x, kernel_size, kernel_size,
                                            stride, stride, padding, padding, argmax);
    if (any_requires_grad({x})) {
        auto node = std::make_shared<autograd::MaxPool2dBackward>(argmax, x.shape());
        attach_grad_fn(out, node, {x});
    }
    return out;
}

Tensor avg_pool2d(const Tensor& x, int kernel_size, int stride, int padding) {
    if (stride <= 0) stride = kernel_size;
    Tensor out = detail::avg_pool2d_forward(x, kernel_size, kernel_size,
                                            stride, stride, padding, padding);
    if (any_requires_grad({x})) {
        auto node = std::make_shared<autograd::AvgPool2dBackward>(
            x.shape(), kernel_size, kernel_size, stride, stride, padding, padding);
        attach_grad_fn(out, node, {x});
    }
    return out;
}

Tensor embedding(const Tensor& weight, const Tensor& indices, int padding_idx) {
    Tensor out = detail::embedding_forward(weight, indices);
    if (any_requires_grad({weight})) {
        auto node = std::make_shared<autograd::EmbeddingBackward>(
            indices, weight.size(0), padding_idx);
        attach_grad_fn(out, node, {weight});
    }
    return out;
}

Tensor layer_norm(const Tensor& x, const Shape& normalized_shape,
                  const Tensor& weight, const Tensor& bias, float eps) {
    int64_t norm_size = numel_of(normalized_shape);
    if (x.numel() % norm_size != 0)
        throw std::runtime_error("layer_norm: normalized_shape does not divide the input");
    int64_t rows = x.numel() / norm_size;

    Tensor x2   = x.reshape({rows, norm_size});
    Tensor mean = x2.mean(1, true);
    Tensor cen  = x2.sub(mean);
    Tensor var  = cen.mul(cen).mean(1, true);
    Tensor inv  = var.add_scalar(eps).rsqrt();
    Tensor norm = cen.mul(inv);

    if (weight.defined()) norm = norm.mul(weight.reshape({1, norm_size}));
    if (bias.defined())   norm = norm.add(bias.reshape({1, norm_size}));
    return norm.reshape(x.shape());
}

Tensor rms_norm(const Tensor& x, const Tensor& weight, float eps) {
    int64_t dim = x.size(-1);
    int64_t rows = x.numel() / dim;
    Tensor x2  = x.reshape({rows, dim});
    Tensor ms  = x2.mul(x2).mean(1, true);
    Tensor out = x2.mul(ms.add_scalar(eps).rsqrt());
    if (weight.defined()) out = out.mul(weight.reshape({1, dim}));
    return out.reshape(x.shape());
}

Tensor batch_norm(const Tensor& x, const Tensor& weight, const Tensor& bias,
                  Tensor& running_mean, Tensor& running_var,
                  bool training, float momentum, float eps) {
    if (x.ndim() != 4) throw std::runtime_error("batch_norm: input must be [N, C, H, W]");
    int64_t C = x.size(1);
    Shape param_shape = {1, C, 1, 1};

    Tensor mean, var;
    if (training) {
        // mean/var over N, H and W
        Tensor perm = x.permute({1, 0, 2, 3}).reshape({C, x.numel() / C});
        mean = perm.mean(1, true).reshape(param_shape);
        Tensor cen = perm.sub(perm.mean(1, true));
        var = cen.mul(cen).mean(1, true).reshape(param_shape);

        if (running_mean.defined() && running_var.defined()) {
            autograd::NoGradGuard ng;
            int64_t n = x.numel() / C;
            Tensor unbiased = var.reshape({C}).mul_scalar(static_cast<float>(n) /
                                                          static_cast<float>(std::max<int64_t>(n - 1, 1)));
            running_mean.mul_(1.f - momentum);
            running_mean.add_(mean.reshape({C}).detach(), momentum);
            running_var.mul_(1.f - momentum);
            running_var.add_(unbiased.detach(), momentum);
        }
    } else {
        if (!running_mean.defined() || !running_var.defined())
            throw std::runtime_error("batch_norm: eval mode requires running statistics");
        mean = running_mean.reshape(param_shape);
        var  = running_var.reshape(param_shape);
    }

    Tensor out = x.sub(mean).mul(var.add_scalar(eps).rsqrt());
    if (weight.defined()) out = out.mul(weight.reshape(param_shape));
    if (bias.defined())   out = out.add(bias.reshape(param_shape));
    return out;
}

// ===============================================================
// Losses
// ===============================================================
Tensor mse_loss(const Tensor& pred, const Tensor& target, const std::string& reduction) {
    Tensor diff = pred.sub(target);
    return apply_reduction(diff.mul(diff), reduction);
}

Tensor l1_loss(const Tensor& pred, const Tensor& target, const std::string& reduction) {
    return apply_reduction(pred.sub(target).abs(), reduction);
}

Tensor nll_loss(const Tensor& log_probs, const Tensor& targets,
                int ignore_index, const std::string& reduction) {
    if (reduction == "none")
        throw std::runtime_error("nll_loss: reduction='none' is not supported");
    bool mean_reduction = (reduction == "mean");
    float norm = 1.f;
    Tensor lp2 = log_probs.reshape({log_probs.numel() / log_probs.size(-1), log_probs.size(-1)});
    Tensor out = detail::nll_loss_forward(lp2.detach(), targets, ignore_index,
                                          0.f, mean_reduction, norm);
    if (any_requires_grad({log_probs})) {
        auto node = std::make_shared<autograd::NllLossBackward>(
            targets, lp2.shape(), ignore_index, 0.f, norm);
        attach_grad_fn(out, node, {lp2});
    }
    return out;
}

Tensor cross_entropy(const Tensor& logits, const Tensor& targets,
                     int ignore_index, float label_smoothing,
                     const std::string& reduction) {
    bool mean_reduction = (reduction == "mean");
    if (reduction != "mean" && reduction != "sum")
        throw std::runtime_error("cross_entropy: reduction must be mean or sum");

    int64_t classes = logits.size(-1);
    Tensor logits2 = logits.reshape({logits.numel() / classes, classes});
    Tensor lp = log_softmax(logits2, -1);

    float norm = 1.f;
    Tensor out = detail::nll_loss_forward(lp.detach(), targets, ignore_index,
                                          label_smoothing, mean_reduction, norm);
    if (any_requires_grad({lp})) {
        auto node = std::make_shared<autograd::NllLossBackward>(
            targets, lp.shape(), ignore_index, label_smoothing, norm);
        attach_grad_fn(out, node, {lp});
    }
    return out;
}

Tensor binary_cross_entropy_with_logits(const Tensor& logits, const Tensor& targets,
                                        const std::string& reduction) {
    // max(x, 0) - x * t + log(1 + exp(-|x|))   (numerically stable)
    Tensor zero_max = logits.clamp(0.f, std::numeric_limits<float>::infinity());
    Tensor stable   = logits.abs().neg().exp().add_scalar(1.f).log();
    Tensor per_elem = zero_max.sub(logits.mul(targets)).add(stable);
    return apply_reduction(per_elem, reduction);
}

// ===============================================================
// Attention
// ===============================================================
Tensor flash_attention(const Tensor& q, const Tensor& k, const Tensor& v, bool causal) {
    if (q.ndim() != 4) throw std::runtime_error("flash_attention: expected [B, H, S, D]");
    Tensor Q = dense(q), K = dense(k), V = dense(v);
    Tensor out = Tensor::empty(Q.shape(), DType::Float32, Q.device());
    bool ok = kernels::launch_flash_attention(
        out.data<float>(), nullptr, Q.data<float>(), K.data<float>(), V.data<float>(),
        static_cast<int>(Q.size(0)), static_cast<int>(Q.size(1)),
        static_cast<int>(Q.size(2)), static_cast<int>(Q.size(3)), causal);
    if (!ok) throw std::runtime_error("flash_attention: unsupported shape (head_dim must be <= 64)");
    CUDA_CHECK_LAST();
    return out;
}

bool flash_attention_supported(const Tensor& q) {
    return q.ndim() == 4 && q.size(3) <= kernels::FA_MAX_HEAD_DIM &&
           q.size(1) == q.size(1) && q.dtype() == DType::Float32 && q.is_cuda();
}

Tensor scaled_dot_product_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                                    bool causal, float dropout_p, bool training) {
    if (q.ndim() != 4) throw std::runtime_error("attention: expected [B, heads, seq, head_dim]");
    int64_t head_dim = q.size(3);
    float scale = 1.f / std::sqrt(static_cast<float>(head_dim));

    // Inference fast path: the fused kernel never materializes the S x S matrix.
    // It is forward-only, so it is only used when no gradient is needed.
    const bool needs_grad = any_requires_grad({q, k, v});
    if (!needs_grad && (dropout_p <= 0.f || !training) &&
        flash_attention_supported(q) && q.size(2) == k.size(2)) {
        return flash_attention(q, k, v, causal);
    }

    Tensor scores = q.matmul(k.transpose(2, 3)).mul_scalar(scale);   // [B, H, Sq, Sk]

    if (causal) {
        int64_t Sq = scores.size(2), Sk = scores.size(3);
        int64_t rows = scores.size(0) * scores.size(1);
        Tensor mask = Tensor::zeros(scores.shape(), DType::Float32, scores.device());
        kernels::causal_mask_kernel<<<kernels::grid1d(mask.numel()), kernels::kBlockSize>>>(
            mask.data<float>(), rows, static_cast<int>(Sq), static_cast<int>(Sk), -1e30f);
        CUDA_CHECK_LAST();
        scores = scores.add(mask);
    }

    Tensor attn = softmax(scores, -1);
    if (dropout_p > 0.f && training) attn = dropout(attn, dropout_p, true);
    return attn.matmul(v);
}

// ===============================================================
// Misc
// ===============================================================
Tensor one_hot(const Tensor& indices, int64_t num_classes) {
    Tensor idx = dense(indices);
    if (idx.dtype() != DType::Int32) idx = idx.to(DType::Int32);
    Shape out_shape = idx.shape();
    out_shape.push_back(num_classes);
    Tensor out = Tensor::empty(out_shape, DType::Float32, indices.device());
    kernels::one_hot_kernel<<<kernels::grid1d(out.numel()), kernels::kBlockSize>>>(
        out.data<float>(), idx.data<int32_t>(), idx.numel(), num_classes);
    CUDA_CHECK_LAST();
    return out;
}

float accuracy(const Tensor& logits, const Tensor& targets) {
    Tensor pred = logits.argmax(static_cast<int>(logits.ndim()) - 1);
    Tensor tgt  = targets.dtype() == DType::Int32 ? targets : targets.to(DType::Int32);
    Tensor p = dense(pred), t = dense(tgt);
    if (p.numel() != t.numel())
        throw std::runtime_error("accuracy: prediction and target counts differ");
    Tensor count = Tensor::zeros({1}, DType::Int32, logits.device());
    kernels::count_correct_kernel<<<kernels::grid1d(p.numel()), kernels::kBlockSize>>>(
        count.data<int32_t>(), p.data<int32_t>(), t.data<int32_t>(), p.numel());
    CUDA_CHECK_LAST();
    return count.item() / static_cast<float>(p.numel());
}

Tensor clip_grad_norm(const std::vector<Tensor>& params, float max_norm) {
    autograd::NoGradGuard ng;
    Tensor total = Tensor::zeros({1}, DType::Float32,
                                 params.empty() ? Device::cuda() : params[0].device());
    for (const auto& p : params) {
        if (!p.has_grad()) continue;
        Tensor g = p.grad();
        kernels::sum_of_squares_kernel<<<kernels::grid1d(g.numel()), kernels::kBlockSize>>>(
            total.data<float>(), g.data<float>(), g.numel());
    }
    CUDA_CHECK_LAST();
    float norm = std::sqrt(total.item());
    if (norm > max_norm && norm > 0.f) {
        float scale = max_norm / (norm + 1e-6f);
        for (const auto& p : params) {
            if (!p.has_grad()) continue;
            Tensor g = p.grad();
            kernels::scale_kernel<<<kernels::grid1d(g.numel()), kernels::kBlockSize>>>(
                g.data<float>(), scale, g.numel());
        }
        CUDA_CHECK_LAST();
    }
    return Tensor::scalar(norm, total.device());
}

} // namespace ops
} // namespace novatorch
