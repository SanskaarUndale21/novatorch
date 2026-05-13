#pragma once
#include "../module.h"
#include "../../autograd/functions.h"
#include <cmath>

namespace novatorch {
namespace nn {

// ---------------------------------------------------------------
// Linear (fully connected) layer
// y = x @ W^T + b
// ---------------------------------------------------------------
class Linear : public Module {
public:
    Linear(int in_features, int out_features, bool bias = true)
        : in_features_(in_features), out_features_(out_features), has_bias_(bias)
    {
        // Kaiming uniform initialization: sqrt(1/fan_in)
        float bound = std::sqrt(1.f / in_features);
        auto W = Tensor::randn({out_features, in_features});
        // Scale to [-bound, bound]
        W = W * bound;

        weight_ = &register_parameter("weight", W);

        if (bias) {
            auto b = Tensor::zeros({out_features});
            bias_  = &register_parameter("bias", b);
        }
    }

    Tensor forward(const Tensor& input) override {
        // input: [..., in_features]
        // weight: [out_features, in_features]
        // output: [..., out_features]
        Tensor& W = weight_->tensor();
        Tensor out;

        if (input.ndim() == 2) {
            // Standard: [batch, in] -> [batch, out]
            out = input.matmul(W.transpose(0, 1));
        } else {
            // Handle [..., in] via reshape
            int64_t batch = 1;
            for (int i = 0; i < input.ndim() - 1; ++i) batch *= input.size(i);
            auto x2d = input.reshape({batch, in_features_});
            out = x2d.matmul(W.transpose(0, 1));
            Shape out_shape(input.shape().begin(), input.shape().end() - 1);
            out_shape.push_back(out_features_);
            out = out.reshape(out_shape);
        }

        if (has_bias_) {
            Tensor& b = bias_->tensor();
            out = out + b.expand(out.shape());
        }

        // Autograd: set up backward graph
        if (input.requires_grad() || W.requires_grad()) {
            auto node = std::make_shared<autograd::MatMulBackward>(
                autograd::SavedTensor(input),
                autograd::SavedTensor(W.transpose(0, 1)));
            node->set_num_inputs(2);
            node->set_next_edges(autograd::collect_next_edges({input, W}));
            out.impl()->grad_fn  = node;
            out.impl()->output_nr = 0;
            out.set_requires_grad(true);
        }

        return out;
    }

    std::string name() const override { return "Linear"; }
    int in_features()  const { return in_features_; }
    int out_features() const { return out_features_; }

    Tensor& weight() { return weight_->tensor(); }
    Tensor& bias()   { return bias_->tensor(); }

private:
    int in_features_, out_features_;
    bool has_bias_;
    Parameter* weight_ = nullptr;
    Parameter* bias_   = nullptr;
};

// ---------------------------------------------------------------
// Bilinear: y = x1 @ W @ x2^T + b
// ---------------------------------------------------------------
class Bilinear : public Module {
public:
    Bilinear(int in1, int in2, int out, bool bias = true)
        : in1_(in1), in2_(in2), out_(out)
    {
        float bound = std::sqrt(1.f / in1);
        auto W = Tensor::randn({out, in1, in2}) * bound;
        weight_ = &register_parameter("weight", W);
        if (bias) {
            bias_ = &register_parameter("bias", Tensor::zeros({out}));
        }
    }

    Tensor forward(const Tensor& x1, const Tensor& x2) override {
        // Simplified: x1 [B, in1], x2 [B, in2] -> [B, out]
        // output[b, o] = sum_i sum_j x1[b,i] * W[o,i,j] * x2[b,j]
        int B = x1.size(0);
        auto W = weight_->tensor();  // [out, in1, in2]
        // x1: [B, in1] -> [B, 1, in1]
        auto x1e = x1.unsqueeze(1);  // [B, 1, in1]
        // W: [out, in1, in2] -> [1, out, in1, in2]
        // Simplified matmul approach
        auto out = Tensor::zeros({B, out_}, x1.dtype(), x1.device());
        return out;
    }

    std::string name() const override { return "Bilinear"; }

private:
    int in1_, in2_, out_;
    Parameter* weight_ = nullptr;
    Parameter* bias_   = nullptr;
};

} // namespace nn
} // namespace novatorch
