#pragma once
#include "node.h"
#include "../core/tensor.h"
#include "../cuda/kernels/elementwise.cuh"
#include "../cuda/kernels/reduction.cuh"
#include "../cuda/kernels/matmul.cuh"

namespace titancore {

// Op structs at namespace scope so they can be used as __global__ template args
struct MaskMulOp {
    __device__ float operator()(float g_val, float x_val) const {
        return g_val * (x_val > 0.f ? 1.f : 0.f);
    }
};

namespace autograd {

// ---------------------------------------------------------------
// AddBackward: grad_a = grad, grad_b = alpha * grad
// ---------------------------------------------------------------
class AddBackward : public AutogradNode {
public:
    explicit AddBackward(float alpha = 1.f)
        : AutogradNode("AddBackward"), alpha_(alpha) {}

    std::vector<Tensor> apply(std::vector<Tensor>&& grads) override {
        auto& g = grads[0];
        Tensor ga = g;
        Tensor gb = (alpha_ == 1.f) ? g : g * alpha_;
        return {ga, gb};
    }

private:
    float alpha_;
};

// ---------------------------------------------------------------
// MulBackward: grad_a = grad * b, grad_b = grad * a
// ---------------------------------------------------------------
class MulBackward : public AutogradNode {
public:
    MulBackward(SavedTensor a, SavedTensor b)
        : AutogradNode("MulBackward"), a_(std::move(a)), b_(std::move(b)) {}

    std::vector<Tensor> apply(std::vector<Tensor>&& grads) override {
        auto& g = grads[0];
        return {g.mul(b_.t), g.mul(a_.t)};
    }

private:
    SavedTensor a_, b_;
};

// ---------------------------------------------------------------
// DivBackward: grad_a = grad / b, grad_b = -grad * a / b^2
// ---------------------------------------------------------------
class DivBackward : public AutogradNode {
public:
    DivBackward(SavedTensor a, SavedTensor b)
        : AutogradNode("DivBackward"), a_(std::move(a)), b_(std::move(b)) {}

    std::vector<Tensor> apply(std::vector<Tensor>&& grads) override {
        auto& g = grads[0];
        Tensor ga = g.div(b_.t);
        Tensor gb = g.neg().mul(a_.t).div(b_.t.mul(b_.t));
        return {ga, gb};
    }

private:
    SavedTensor a_, b_;
};

// ---------------------------------------------------------------
// PowBackward: grad_a = exp * a^(exp-1) * grad
// ---------------------------------------------------------------
class PowBackward : public AutogradNode {
public:
    PowBackward(SavedTensor a, float exp)
        : AutogradNode("PowBackward"), a_(std::move(a)), exp_(exp) {}

    std::vector<Tensor> apply(std::vector<Tensor>&& grads) override {
        auto& g = grads[0];
        return {g.mul(a_.t.pow(exp_ - 1.f) * exp_)};
    }

private:
    SavedTensor a_;
    float exp_;
};

// ---------------------------------------------------------------
// SqrtBackward: grad_a = grad / (2 * sqrt(a))
// ---------------------------------------------------------------
class SqrtBackward : public AutogradNode {
public:
    explicit SqrtBackward(SavedTensor out)
        : AutogradNode("SqrtBackward"), out_(std::move(out)) {}

    std::vector<Tensor> apply(std::vector<Tensor>&& grads) override {
        return {grads[0].div(out_.t * 2.f)};
    }
    SavedTensor out_;
};

// ---------------------------------------------------------------
// ExpBackward: grad_a = grad * exp(a) = grad * output
// ---------------------------------------------------------------
class ExpBackward : public AutogradNode {
public:
    explicit ExpBackward(SavedTensor out)
        : AutogradNode("ExpBackward"), out_(std::move(out)) {}

    std::vector<Tensor> apply(std::vector<Tensor>&& grads) override {
        return {grads[0].mul(out_.t)};
    }
    SavedTensor out_;
};

// ---------------------------------------------------------------
// LogBackward: grad_a = grad / a
// ---------------------------------------------------------------
class LogBackward : public AutogradNode {
public:
    explicit LogBackward(SavedTensor a)
        : AutogradNode("LogBackward"), a_(std::move(a)) {}

    std::vector<Tensor> apply(std::vector<Tensor>&& grads) override {
        return {grads[0].div(a_.t)};
    }
    SavedTensor a_;
};

// ---------------------------------------------------------------
// NegBackward: grad_a = -grad
// ---------------------------------------------------------------
class NegBackward : public AutogradNode {
public:
    NegBackward() : AutogradNode("NegBackward") {}
    std::vector<Tensor> apply(std::vector<Tensor>&& grads) override {
        return {grads[0].neg()};
    }
};

// ---------------------------------------------------------------
// MatMulBackward: dA = dC * B^T, dB = A^T * dC
// ---------------------------------------------------------------
class MatMulBackward : public AutogradNode {
public:
    MatMulBackward(SavedTensor a, SavedTensor b)
        : AutogradNode("MatMulBackward"), a_(std::move(a)), b_(std::move(b)) {}

    std::vector<Tensor> apply(std::vector<Tensor>&& grads) override {
        auto& g = grads[0];
        Tensor da = g.matmul(b_.t.transpose(0, 1));
        Tensor db = a_.t.transpose(0, 1).matmul(g);
        return {da, db};
    }

private:
    SavedTensor a_, b_;
};

// ---------------------------------------------------------------
// BmmBackward: batched matmul gradients
// ---------------------------------------------------------------
class BmmBackward : public AutogradNode {
public:
    BmmBackward(SavedTensor a, SavedTensor b)
        : AutogradNode("BmmBackward"), a_(std::move(a)), b_(std::move(b)) {}

    std::vector<Tensor> apply(std::vector<Tensor>&& grads) override {
        auto& g = grads[0];
        Tensor da = g.bmm(b_.t.permute({0,2,1}));
        Tensor db = a_.t.permute({0,2,1}).bmm(g);
        return {da, db};
    }
    SavedTensor a_, b_;
};

// ---------------------------------------------------------------
// SumBackward: grad broadcasts back to input shape
// ---------------------------------------------------------------
class SumBackward : public AutogradNode {
public:
    SumBackward(Shape input_shape, int dim, bool keepdim)
        : AutogradNode("SumBackward"),
          input_shape_(std::move(input_shape)),
          dim_(dim), keepdim_(keepdim) {}

    std::vector<Tensor> apply(std::vector<Tensor>&& grads) override {
        Tensor g = grads[0];
        if (!keepdim_ && dim_ >= 0) g = g.unsqueeze(dim_);
        return {g.expand(input_shape_)};
    }
    Shape input_shape_;
    int dim_;
    bool keepdim_;
};

// ---------------------------------------------------------------
// MeanBackward
// ---------------------------------------------------------------
class MeanBackward : public AutogradNode {
public:
    MeanBackward(Shape input_shape, int dim, bool keepdim)
        : AutogradNode("MeanBackward"),
          input_shape_(std::move(input_shape)),
          dim_(dim), keepdim_(keepdim) {}

    std::vector<Tensor> apply(std::vector<Tensor>&& grads) override {
        Tensor g = grads[0];
        int64_t n = 1;
        if (dim_ < 0) {
            for (auto s : input_shape_) n *= s;
        } else {
            n = input_shape_[dim_];
        }
        if (!keepdim_ && dim_ >= 0) g = g.unsqueeze(dim_);
        return {g.expand(input_shape_) * (1.f / (float)n)};
    }
    Shape input_shape_;
    int dim_;
    bool keepdim_;
};

// ---------------------------------------------------------------
// ReshapeBackward: just reshape grad back
// ---------------------------------------------------------------
class ReshapeBackward : public AutogradNode {
public:
    explicit ReshapeBackward(Shape original_shape)
        : AutogradNode("ReshapeBackward"), original_shape_(std::move(original_shape)) {}

    std::vector<Tensor> apply(std::vector<Tensor>&& grads) override {
        return {grads[0].reshape(original_shape_)};
    }
    Shape original_shape_;
};

// ---------------------------------------------------------------
// TransposeBackward
// ---------------------------------------------------------------
class TransposeBackward : public AutogradNode {
public:
    TransposeBackward(int d0, int d1)
        : AutogradNode("TransposeBackward"), d0_(d0), d1_(d1) {}

    std::vector<Tensor> apply(std::vector<Tensor>&& grads) override {
        return {grads[0].transpose(d0_, d1_)};
    }
    int d0_, d1_;
};

// ---------------------------------------------------------------
// PermuteBackward
// ---------------------------------------------------------------
class PermuteBackward : public AutogradNode {
public:
    explicit PermuteBackward(std::vector<int> dims)
        : AutogradNode("PermuteBackward"), dims_(std::move(dims)) {}

    std::vector<Tensor> apply(std::vector<Tensor>&& grads) override {
        // Inverse permutation
        std::vector<int> inv(dims_.size());
        for (int i = 0; i < (int)dims_.size(); ++i) inv[dims_[i]] = i;
        return {grads[0].permute(inv)};
    }
    std::vector<int> dims_;
};

// ---------------------------------------------------------------
// UnsqueezeBackward
// ---------------------------------------------------------------
class UnsqueezeBackward : public AutogradNode {
public:
    explicit UnsqueezeBackward(int dim) : AutogradNode("UnsqueezeBackward"), dim_(dim) {}
    std::vector<Tensor> apply(std::vector<Tensor>&& grads) override {
        return {grads[0].squeeze(dim_)};
    }
    int dim_;
};

// ---------------------------------------------------------------
// SqueezeBackward
// ---------------------------------------------------------------
class SqueezeBackward : public AutogradNode {
public:
    SqueezeBackward(Shape orig, int dim)
        : AutogradNode("SqueezeBackward"), orig_(std::move(orig)), dim_(dim) {}
    std::vector<Tensor> apply(std::vector<Tensor>&& grads) override {
        return {grads[0].reshape(orig_)};
    }
    Shape orig_;
    int dim_;
};

// ---------------------------------------------------------------
// ReLUBackward: grad * (x > 0)
// ---------------------------------------------------------------
class ReLUBackward : public AutogradNode {
public:
    explicit ReLUBackward(SavedTensor input)
        : AutogradNode("ReLUBackward"), input_(std::move(input)) {}

    std::vector<Tensor> apply(std::vector<Tensor>&& grads) override {
        // mask = input > 0
        auto mask = input_.t.clamp(0.f, 1e30f).clamp(-0.f, 1.f);  // approximate
        // Proper mask kernel
        auto& g = grads[0];
        int64_t n = g.numel();
        auto out = Tensor::empty(g.shape(), g.dtype(), g.device());
        // d/dx relu(x) = 1 if x > 0 else 0
        if (g.device().is_cuda() && g.dtype() == DType::Float32) {
            // mask where input > 0
            kernels::elementwise_binary_kernel<float, MaskMulOp>
                <<<kernels::grid1d(n), kernels::kBlockSize>>>(
                out.data<float>(), g.data<float>(), input_.t.data<float>(), n,
                MaskMulOp{});
        }
        return {out};
    }
    SavedTensor input_;
};

// ---------------------------------------------------------------
// SigmoidBackward: grad * sigmoid(x) * (1 - sigmoid(x)) = grad * out * (1 - out)
// ---------------------------------------------------------------
class SigmoidBackward : public AutogradNode {
public:
    explicit SigmoidBackward(SavedTensor out)
        : AutogradNode("SigmoidBackward"), out_(std::move(out)) {}

    std::vector<Tensor> apply(std::vector<Tensor>&& grads) override {
        auto one_minus = Tensor::ones(out_.t.shape(), out_.t.dtype(), out_.t.device());
        auto sigmoid_grad = out_.t.mul(one_minus - out_.t);
        return {grads[0].mul(sigmoid_grad)};
    }
    SavedTensor out_;
};

// ---------------------------------------------------------------
// TanhBackward: grad * (1 - tanh(x)^2) = grad * (1 - out^2)
// ---------------------------------------------------------------
class TanhBackward : public AutogradNode {
public:
    explicit TanhBackward(SavedTensor out)
        : AutogradNode("TanhBackward"), out_(std::move(out)) {}

    std::vector<Tensor> apply(std::vector<Tensor>&& grads) override {
        auto ones = Tensor::ones(out_.t.shape(), out_.t.dtype(), out_.t.device());
        return {grads[0].mul(ones - out_.t.mul(out_.t))};
    }
    SavedTensor out_;
};

// ---------------------------------------------------------------
// SoftmaxBackward: Jacobian of softmax
// ---------------------------------------------------------------
class SoftmaxBackward : public AutogradNode {
public:
    SoftmaxBackward(SavedTensor out, int dim)
        : AutogradNode("SoftmaxBackward"), out_(std::move(out)), dim_(dim) {}

    std::vector<Tensor> apply(std::vector<Tensor>&& grads) override {
        auto& s   = out_.t;
        auto& g   = grads[0];
        // grad_in = s * (g - (g * s).sum(dim, keepdim=true))
        auto gs   = g.mul(s).sum(dim_, true);
        return {s.mul(g - gs.expand(g.shape()))};
    }
    SavedTensor out_;
    int dim_;
};

// ---------------------------------------------------------------
// LayerNormBackward
// ---------------------------------------------------------------
class LayerNormBackward : public AutogradNode {
public:
    LayerNormBackward(SavedTensor input, SavedTensor gamma, Shape norm_shape, float eps)
        : AutogradNode("LayerNormBackward"),
          input_(std::move(input)), gamma_(std::move(gamma)),
          norm_shape_(std::move(norm_shape)), eps_(eps) {}

    std::vector<Tensor> apply(std::vector<Tensor>&& grads) override {
        // Simplified: full impl would need mean/var saved from forward
        auto& g = grads[0];
        Tensor d_input = g.mul(gamma_.t);
        Tensor d_gamma = (g.mul(input_.t)).sum(0);
        Tensor d_beta  = g.sum(0);
        return {d_input, d_gamma, d_beta};
    }
    SavedTensor input_, gamma_;
    Shape norm_shape_;
    float eps_;
};

// ---------------------------------------------------------------
// CatBackward: split gradient back
// ---------------------------------------------------------------
class CatBackward : public AutogradNode {
public:
    CatBackward(std::vector<int64_t> sizes, int dim)
        : AutogradNode("CatBackward"), sizes_(std::move(sizes)), dim_(dim) {}

    std::vector<Tensor> apply(std::vector<Tensor>&& grads) override {
        std::vector<Tensor> result;
        int64_t offset = 0;
        for (auto sz : sizes_) {
            result.push_back(grads[0].narrow(dim_, offset, sz));
            offset += sz;
        }
        return result;
    }
    std::vector<int64_t> sizes_;
    int dim_;
};

// ---------------------------------------------------------------
// EmbeddingBackward: scatter gradients back to weight matrix
// ---------------------------------------------------------------
class EmbeddingBackward : public AutogradNode {
public:
    EmbeddingBackward(SavedTensor indices, int num_embeddings, int embedding_dim)
        : AutogradNode("EmbeddingBackward"),
          indices_(std::move(indices)),
          num_embeddings_(num_embeddings), embedding_dim_(embedding_dim) {}

    std::vector<Tensor> apply(std::vector<Tensor>&& grads) override {
        // Sparse gradient accumulation (simplified dense version)
        auto dW = Tensor::zeros({num_embeddings_, embedding_dim_},
                                 DType::Float32, grads[0].device());
        // Would use scatter_add kernel in full impl
        return {dW};
    }
    SavedTensor indices_;
    int num_embeddings_, embedding_dim_;
};

} // namespace autograd
} // namespace titancore
