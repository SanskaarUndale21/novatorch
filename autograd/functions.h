#pragma once
// Backward functions for every differentiable op. Each node stores just enough
// of the forward pass to compute gradients, and is released after backward
// unless retain_graph is set.
#include <vector>
#include <utility>
#include "node.h"
#include "../core/tensor.h"
#include "../core/internal.h"

namespace novatorch {
namespace autograd {

// Helper: undo broadcasting so a gradient matches its input's shape
inline Tensor reduce_to(const Tensor& g, const Shape& shape) {
    if (!g.defined()) return g;
    if (g.shape() == shape) return g;
    return detail::reduce_grad_to_shape(g, shape);
}

// ---------------------------------------------------------------
// Arithmetic
// ---------------------------------------------------------------
class AddBackward : public AutogradNode {
public:
    AddBackward(Shape sa, Shape sb, float alpha)
        : AutogradNode("AddBackward"), sa_(std::move(sa)), sb_(std::move(sb)), alpha_(alpha) {}
    std::vector<Tensor> apply(std::vector<Tensor>&& g) override {
        Tensor ga = reduce_to(g[0], sa_);
        Tensor gb = reduce_to(alpha_ == 1.f ? g[0] : g[0].mul_scalar(alpha_), sb_);
        return {ga, gb};
    }
private:
    Shape sa_, sb_;
    float alpha_;
};

class MulBackward : public AutogradNode {
public:
    MulBackward(const Tensor& a, const Tensor& b)
        : AutogradNode("MulBackward"), a_(a), b_(b), sa_(a.shape()), sb_(b.shape()) {}
    std::vector<Tensor> apply(std::vector<Tensor>&& g) override {
        return {reduce_to(g[0].mul(b_.get()), sa_),
                reduce_to(g[0].mul(a_.get()), sb_)};
    }
    void release_saved() override { a_ = SavedTensor(); b_ = SavedTensor(); }
private:
    SavedTensor a_, b_;
    Shape sa_, sb_;
};

class DivBackward : public AutogradNode {
public:
    DivBackward(const Tensor& a, const Tensor& b)
        : AutogradNode("DivBackward"), a_(a), b_(b), sa_(a.shape()), sb_(b.shape()) {}
    std::vector<Tensor> apply(std::vector<Tensor>&& g) override {
        Tensor ga = g[0].div(b_.get());
        Tensor gb = g[0].mul(a_.get()).div(b_.get().mul(b_.get())).neg();
        return {reduce_to(ga, sa_), reduce_to(gb, sb_)};
    }
    void release_saved() override { a_ = SavedTensor(); b_ = SavedTensor(); }
private:
    SavedTensor a_, b_;
    Shape sa_, sb_;
};

class MaximumBackward : public AutogradNode {
public:
    MaximumBackward(const Tensor& a, const Tensor& b, bool is_min)
        : AutogradNode(is_min ? "MinimumBackward" : "MaximumBackward"),
          a_(a), b_(b), sa_(a.shape()), sb_(b.shape()), is_min_(is_min) {}
    std::vector<Tensor> apply(std::vector<Tensor>&& g) override {
        // mask = 1 where a wins (ties go to a)
        Tensor diff = a_.get().sub(b_.get());
        Tensor mask = is_min_ ? diff.le(0.f) : diff.ge(0.f);
        Tensor ga = g[0].mul(mask);
        Tensor gb = g[0].mul(mask.rsub(1.f));
        return {reduce_to(ga, sa_), reduce_to(gb, sb_)};
    }
    void release_saved() override { a_ = SavedTensor(); b_ = SavedTensor(); }
private:
    SavedTensor a_, b_;
    Shape sa_, sb_;
    bool is_min_;
};

class ScalarMulBackward : public AutogradNode {
public:
    explicit ScalarMulBackward(float s) : AutogradNode("ScalarMulBackward"), s_(s) {}
    std::vector<Tensor> apply(std::vector<Tensor>&& g) override { return {g[0].mul_scalar(s_)}; }
private:
    float s_;
};

class IdentityBackward : public AutogradNode {
public:
    explicit IdentityBackward(const char* name = "IdentityBackward") : AutogradNode(name) {}
    std::vector<Tensor> apply(std::vector<Tensor>&& g) override { return {g[0]}; }
};

class NegBackward : public AutogradNode {
public:
    NegBackward() : AutogradNode("NegBackward") {}
    std::vector<Tensor> apply(std::vector<Tensor>&& g) override { return {g[0].neg()}; }
};

// ---------------------------------------------------------------
// Unary math
// ---------------------------------------------------------------
class PowBackward : public AutogradNode {
public:
    PowBackward(const Tensor& x, float e) : AutogradNode("PowBackward"), x_(x), e_(e) {}
    std::vector<Tensor> apply(std::vector<Tensor>&& g) override {
        return {g[0].mul(x_.get().pow(e_ - 1.f).mul_scalar(e_))};
    }
    void release_saved() override { x_ = SavedTensor(); }
private:
    SavedTensor x_;
    float e_;
};

class SqrtBackward : public AutogradNode {
public:
    explicit SqrtBackward(const Tensor& out) : AutogradNode("SqrtBackward"), out_(out) {}
    std::vector<Tensor> apply(std::vector<Tensor>&& g) override {
        return {g[0].div(out_.get().mul_scalar(2.f))};
    }
    void release_saved() override { out_ = SavedTensor(); }
private:
    SavedTensor out_;
};

class RsqrtBackward : public AutogradNode {
public:
    explicit RsqrtBackward(const Tensor& out) : AutogradNode("RsqrtBackward"), out_(out) {}
    std::vector<Tensor> apply(std::vector<Tensor>&& g) override {
        // d/dx x^-1/2 = -1/2 * out^3
        Tensor o = out_.get();
        return {g[0].mul(o.mul(o).mul(o)).mul_scalar(-0.5f)};
    }
    void release_saved() override { out_ = SavedTensor(); }
private:
    SavedTensor out_;
};

class ExpBackward : public AutogradNode {
public:
    explicit ExpBackward(const Tensor& out) : AutogradNode("ExpBackward"), out_(out) {}
    std::vector<Tensor> apply(std::vector<Tensor>&& g) override { return {g[0].mul(out_.get())}; }
    void release_saved() override { out_ = SavedTensor(); }
private:
    SavedTensor out_;
};

class LogBackward : public AutogradNode {
public:
    explicit LogBackward(const Tensor& x) : AutogradNode("LogBackward"), x_(x) {}
    std::vector<Tensor> apply(std::vector<Tensor>&& g) override { return {g[0].div(x_.get())}; }
    void release_saved() override { x_ = SavedTensor(); }
private:
    SavedTensor x_;
};

class AbsBackward : public AutogradNode {
public:
    explicit AbsBackward(const Tensor& x) : AutogradNode("AbsBackward"), x_(x) {}
    std::vector<Tensor> apply(std::vector<Tensor>&& g) override { return {g[0].mul(x_.get().sign())}; }
    void release_saved() override { x_ = SavedTensor(); }
private:
    SavedTensor x_;
};

class ReciprocalBackward : public AutogradNode {
public:
    explicit ReciprocalBackward(const Tensor& out) : AutogradNode("ReciprocalBackward"), out_(out) {}
    std::vector<Tensor> apply(std::vector<Tensor>&& g) override {
        Tensor o = out_.get();
        return {g[0].mul(o).mul(o).neg()};
    }
    void release_saved() override { out_ = SavedTensor(); }
private:
    SavedTensor out_;
};

class ClampBackward : public AutogradNode {
public:
    ClampBackward(const Tensor& x, float lo, float hi)
        : AutogradNode("ClampBackward"), x_(x), lo_(lo), hi_(hi) {}
    std::vector<Tensor> apply(std::vector<Tensor>&& g) override {
        return {detail::clamp_backward(g[0], x_.get(), lo_, hi_)};
    }
    void release_saved() override { x_ = SavedTensor(); }
private:
    SavedTensor x_;
    float lo_, hi_;
};

// ---------------------------------------------------------------
// Matrix products
// ---------------------------------------------------------------
class MatmulBackward : public AutogradNode {
public:
    MatmulBackward(const Tensor& a, const Tensor& b)
        : AutogradNode("MatmulBackward"), a_(a), b_(b) {}
    std::vector<Tensor> apply(std::vector<Tensor>&& g) override {
        // C = A[M,K] @ B[K,N];  dA = dC @ B^T ; dB = A^T @ dC
        Tensor da = g[0].matmul(b_.get().transpose(0, 1));
        Tensor db = a_.get().transpose(0, 1).matmul(g[0]);
        return {da, db};
    }
    void release_saved() override { a_ = SavedTensor(); b_ = SavedTensor(); }
private:
    SavedTensor a_, b_;
};

class BmmBackward : public AutogradNode {
public:
    BmmBackward(const Tensor& a, const Tensor& b)
        : AutogradNode("BmmBackward"), a_(a), b_(b), sa_(a.shape()), sb_(b.shape()) {}
    std::vector<Tensor> apply(std::vector<Tensor>&& g) override {
        Tensor da = g[0].bmm(b_.get().transpose(1, 2));
        Tensor db = a_.get().transpose(1, 2).bmm(g[0]);
        return {reduce_to(da, sa_), reduce_to(db, sb_)};
    }
    void release_saved() override { a_ = SavedTensor(); b_ = SavedTensor(); }
private:
    SavedTensor a_, b_;
    Shape sa_, sb_;
};

// ---------------------------------------------------------------
// Shape / view ops
// ---------------------------------------------------------------
class ReshapeBackward : public AutogradNode {
public:
    explicit ReshapeBackward(Shape orig) : AutogradNode("ReshapeBackward"), orig_(std::move(orig)) {}
    std::vector<Tensor> apply(std::vector<Tensor>&& g) override { return {g[0].reshape(orig_)}; }
private:
    Shape orig_;
};

class TransposeBackward : public AutogradNode {
public:
    TransposeBackward(int d0, int d1) : AutogradNode("TransposeBackward"), d0_(d0), d1_(d1) {}
    std::vector<Tensor> apply(std::vector<Tensor>&& g) override { return {g[0].transpose(d0_, d1_)}; }
private:
    int d0_, d1_;
};

class PermuteBackward : public AutogradNode {
public:
    explicit PermuteBackward(std::vector<int> dims)
        : AutogradNode("PermuteBackward"), dims_(std::move(dims)) {}
    std::vector<Tensor> apply(std::vector<Tensor>&& g) override {
        std::vector<int> inv(dims_.size());
        for (int i = 0; i < static_cast<int>(dims_.size()); ++i) inv[dims_[i]] = i;
        return {g[0].permute(inv)};
    }
private:
    std::vector<int> dims_;
};

class ExpandBackward : public AutogradNode {
public:
    explicit ExpandBackward(Shape orig) : AutogradNode("ExpandBackward"), orig_(std::move(orig)) {}
    std::vector<Tensor> apply(std::vector<Tensor>&& g) override { return {reduce_to(g[0], orig_)}; }
private:
    Shape orig_;
};

class SliceBackward : public AutogradNode {
public:
    SliceBackward(Shape orig, int dim, int64_t start, int64_t end, int64_t step)
        : AutogradNode("SliceBackward"), orig_(std::move(orig)),
          dim_(dim), start_(start), end_(end), step_(step) {}
    std::vector<Tensor> apply(std::vector<Tensor>&& g) override {
        Tensor gi = Tensor::zeros(orig_, g[0].dtype(), g[0].device());
        Tensor view = gi.slice(dim_, start_, end_, step_);
        detail::scatter_into_view(view, g[0]);
        return {gi};
    }
private:
    Shape orig_;
    int dim_;
    int64_t start_, end_, step_;
};

class CatBackward : public AutogradNode {
public:
    CatBackward(std::vector<int64_t> sizes, int dim)
        : AutogradNode("CatBackward"), sizes_(std::move(sizes)), dim_(dim) {}
    std::vector<Tensor> apply(std::vector<Tensor>&& g) override {
        std::vector<Tensor> out;
        out.reserve(sizes_.size());
        int64_t offset = 0;
        for (int64_t sz : sizes_) {
            out.push_back(g[0].narrow(dim_, offset, sz).contiguous());
            offset += sz;
        }
        return out;
    }
private:
    std::vector<int64_t> sizes_;
    int dim_;
};

class IndexSelectBackward : public AutogradNode {
public:
    IndexSelectBackward(Shape input_shape, int dim, const Tensor& index)
        : AutogradNode("IndexSelectBackward"),
          input_shape_(std::move(input_shape)), dim_(dim), index_(index) {}
    std::vector<Tensor> apply(std::vector<Tensor>&& g) override {
        return {detail::index_select_backward(g[0], dim_, index_.get(), input_shape_)};
    }
private:
    Shape input_shape_;
    int dim_;
    SavedTensor index_;
};

// ---------------------------------------------------------------
// Reductions
// ---------------------------------------------------------------
class SumBackward : public AutogradNode {
public:
    SumBackward(Shape input_shape, int dim, bool keepdim)
        : AutogradNode("SumBackward"), input_shape_(std::move(input_shape)),
          dim_(dim), keepdim_(keepdim) {}
    std::vector<Tensor> apply(std::vector<Tensor>&& g) override {
        return {detail::expand_dim_grad(g[0], input_shape_, dim_, 1.f)};
    }
private:
    Shape input_shape_;
    int dim_;
    bool keepdim_;
};

class MeanBackward : public AutogradNode {
public:
    MeanBackward(Shape input_shape, int dim, bool keepdim)
        : AutogradNode("MeanBackward"), input_shape_(std::move(input_shape)),
          dim_(dim), keepdim_(keepdim) {}
    std::vector<Tensor> apply(std::vector<Tensor>&& g) override {
        int64_t n = (dim_ < 0) ? numel_of(input_shape_)
                               : input_shape_[normalize_dim(dim_, (int64_t)input_shape_.size())];
        return {detail::expand_dim_grad(g[0], input_shape_, dim_, 1.f / static_cast<float>(n))};
    }
private:
    Shape input_shape_;
    int dim_;
    bool keepdim_;
};

class MaxMinBackward : public AutogradNode {
public:
    MaxMinBackward(Shape input_shape, int dim, const Tensor& arg)
        : AutogradNode("MaxMinBackward"), input_shape_(std::move(input_shape)),
          dim_(dim), arg_(arg) {}
    std::vector<Tensor> apply(std::vector<Tensor>&& g) override {
        return {detail::scatter_dim_grad(g[0], arg_.get(), input_shape_, dim_)};
    }
private:
    Shape input_shape_;
    int dim_;
    SavedTensor arg_;
};

// ---------------------------------------------------------------
// Activations
// ---------------------------------------------------------------
class ReluBackward : public AutogradNode {
public:
    explicit ReluBackward(const Tensor& x) : AutogradNode("ReluBackward"), x_(x) {}
    std::vector<Tensor> apply(std::vector<Tensor>&& g) override {
        return {detail::relu_backward(g[0], x_.get())};
    }
    void release_saved() override { x_ = SavedTensor(); }
private:
    SavedTensor x_;
};

class GeluBackward : public AutogradNode {
public:
    explicit GeluBackward(const Tensor& x) : AutogradNode("GeluBackward"), x_(x) {}
    std::vector<Tensor> apply(std::vector<Tensor>&& g) override {
        return {detail::gelu_backward(g[0], x_.get())};
    }
    void release_saved() override { x_ = SavedTensor(); }
private:
    SavedTensor x_;
};

class SiluBackward : public AutogradNode {
public:
    explicit SiluBackward(const Tensor& x) : AutogradNode("SiluBackward"), x_(x) {}
    std::vector<Tensor> apply(std::vector<Tensor>&& g) override {
        return {detail::silu_backward(g[0], x_.get())};
    }
    void release_saved() override { x_ = SavedTensor(); }
private:
    SavedTensor x_;
};

class LeakyReluBackward : public AutogradNode {
public:
    LeakyReluBackward(const Tensor& x, float slope)
        : AutogradNode("LeakyReluBackward"), x_(x), slope_(slope) {}
    std::vector<Tensor> apply(std::vector<Tensor>&& g) override {
        return {detail::leaky_relu_backward(g[0], x_.get(), slope_)};
    }
    void release_saved() override { x_ = SavedTensor(); }
private:
    SavedTensor x_;
    float slope_;
};

class SigmoidBackward : public AutogradNode {
public:
    explicit SigmoidBackward(const Tensor& out) : AutogradNode("SigmoidBackward"), out_(out) {}
    std::vector<Tensor> apply(std::vector<Tensor>&& g) override {
        Tensor s = out_.get();
        return {g[0].mul(s.mul(s.rsub(1.f)))};
    }
    void release_saved() override { out_ = SavedTensor(); }
private:
    SavedTensor out_;
};

class TanhBackward : public AutogradNode {
public:
    explicit TanhBackward(const Tensor& out) : AutogradNode("TanhBackward"), out_(out) {}
    std::vector<Tensor> apply(std::vector<Tensor>&& g) override {
        Tensor t = out_.get();
        return {g[0].mul(t.mul(t).rsub(1.f))};
    }
    void release_saved() override { out_ = SavedTensor(); }
private:
    SavedTensor out_;
};

class SoftmaxBackward : public AutogradNode {
public:
    SoftmaxBackward(const Tensor& out, int dim, bool log_mode)
        : AutogradNode(log_mode ? "LogSoftmaxBackward" : "SoftmaxBackward"),
          out_(out), dim_(dim), log_mode_(log_mode) {}
    std::vector<Tensor> apply(std::vector<Tensor>&& g) override {
        return {detail::softmax_backward(g[0], out_.get(), dim_, log_mode_)};
    }
    void release_saved() override { out_ = SavedTensor(); }
private:
    SavedTensor out_;
    int dim_;
    bool log_mode_;
};

class DropoutBackward : public AutogradNode {
public:
    explicit DropoutBackward(const Tensor& mask) : AutogradNode("DropoutBackward"), mask_(mask) {}
    std::vector<Tensor> apply(std::vector<Tensor>&& g) override { return {g[0].mul(mask_.get())}; }
    void release_saved() override { mask_ = SavedTensor(); }
private:
    SavedTensor mask_;
};

// ---------------------------------------------------------------
// Layers
// ---------------------------------------------------------------
class EmbeddingBackward : public AutogradNode {
public:
    EmbeddingBackward(const Tensor& indices, int64_t num_rows, int padding_idx)
        : AutogradNode("EmbeddingBackward"), indices_(indices),
          num_rows_(num_rows), padding_idx_(padding_idx) {}
    std::vector<Tensor> apply(std::vector<Tensor>&& g) override {
        return {detail::embedding_backward(g[0], indices_.get(), num_rows_, padding_idx_)};
    }
    void release_saved() override { indices_ = SavedTensor(); }
private:
    SavedTensor indices_;
    int64_t num_rows_;
    int padding_idx_;
};

class Im2ColBackward : public AutogradNode {
public:
    Im2ColBackward(Shape input_shape, int KH, int KW, int sh, int sw,
                   int ph, int pw, int dh, int dw, int OH, int OW)
        : AutogradNode("Im2ColBackward"), input_shape_(std::move(input_shape)),
          KH_(KH), KW_(KW), sh_(sh), sw_(sw), ph_(ph), pw_(pw), dh_(dh), dw_(dw),
          OH_(OH), OW_(OW) {}
    std::vector<Tensor> apply(std::vector<Tensor>&& g) override {
        return {detail::col2im(g[0], input_shape_, KH_, KW_, sh_, sw_, ph_, pw_, dh_, dw_, OH_, OW_)};
    }
private:
    Shape input_shape_;
    int KH_, KW_, sh_, sw_, ph_, pw_, dh_, dw_, OH_, OW_;
};

class MaxPool2dBackward : public AutogradNode {
public:
    MaxPool2dBackward(const Tensor& argmax, Shape input_shape)
        : AutogradNode("MaxPool2dBackward"), argmax_(argmax), input_shape_(std::move(input_shape)) {}
    std::vector<Tensor> apply(std::vector<Tensor>&& g) override {
        return {detail::max_pool2d_backward(g[0], argmax_.get(), input_shape_)};
    }
    void release_saved() override { argmax_ = SavedTensor(); }
private:
    SavedTensor argmax_;
    Shape input_shape_;
};

class AvgPool2dBackward : public AutogradNode {
public:
    AvgPool2dBackward(Shape input_shape, int KH, int KW, int sh, int sw, int ph, int pw)
        : AutogradNode("AvgPool2dBackward"), input_shape_(std::move(input_shape)),
          KH_(KH), KW_(KW), sh_(sh), sw_(sw), ph_(ph), pw_(pw) {}
    std::vector<Tensor> apply(std::vector<Tensor>&& g) override {
        return {detail::avg_pool2d_backward(g[0], input_shape_, KH_, KW_, sh_, sw_, ph_, pw_)};
    }
private:
    Shape input_shape_;
    int KH_, KW_, sh_, sw_, ph_, pw_;
};

class NllLossBackward : public AutogradNode {
public:
    NllLossBackward(const Tensor& targets, Shape lp_shape, int ignore_index,
                    float label_smoothing, float norm)
        : AutogradNode("NllLossBackward"), targets_(targets), lp_shape_(std::move(lp_shape)),
          ignore_index_(ignore_index), label_smoothing_(label_smoothing), norm_(norm) {}
    std::vector<Tensor> apply(std::vector<Tensor>&& g) override {
        return {detail::nll_loss_backward(g[0], targets_.get(), lp_shape_,
                                          ignore_index_, label_smoothing_, norm_)};
    }
    void release_saved() override { targets_ = SavedTensor(); }
private:
    SavedTensor targets_;
    Shape lp_shape_;
    int   ignore_index_;
    float label_smoothing_;
    float norm_;
};

} // namespace autograd
} // namespace novatorch
