#pragma once
#include <cmath>
#include <functional>
#include "../module.h"
#include "../../core/ops.h"

namespace novatorch {
namespace nn {

// y = x @ W^T + b     W: [out_features, in_features]
class Linear : public Module {
public:
    Linear(int in_features, int out_features, bool bias = true)
        : in_(in_features), out_(out_features), use_bias_(bias) {
        Tensor w = Tensor::empty({out_features, in_features}, DType::Float32, Device::cuda());
        init::kaiming_uniform_(w);
        register_parameter("weight", w);

        if (use_bias_) {
            Tensor b = Tensor::empty({out_features}, DType::Float32, Device::cuda());
            float bound = 1.f / std::sqrt(static_cast<float>(std::max(in_features, 1)));
            b.uniform_(-bound, bound);
            register_parameter("bias", b);
        }
    }

    Tensor forward(const Tensor& x) override {
        return ops::linear(x, weight(), use_bias_ ? bias() : Tensor());
    }

    Tensor& weight() { return params_["weight"].tensor(); }
    Tensor& bias()   { return params_["bias"].tensor(); }
    bool has_bias()    const { return use_bias_; }
    int  in_features()  const { return in_; }
    int  out_features() const { return out_; }

    std::string name() const override {
        return "Linear(in=" + std::to_string(in_) + ", out=" + std::to_string(out_) +
               ", bias=" + (use_bias_ ? "true" : "false") + ")";
    }

private:
    int  in_, out_;
    bool use_bias_;
};

// Flattens dimensions [start_dim, end_dim] into a single one
class Flatten : public Module {
public:
    explicit Flatten(int start_dim = 1, int end_dim = -1)
        : start_(start_dim), end_(end_dim) {}

    Tensor forward(const Tensor& x) override { return x.flatten(start_, end_); }
    std::string name() const override { return "Flatten"; }

private:
    int start_, end_;
};

// Wraps an arbitrary callable so it can sit inside a Sequential
class Lambda : public Module {
public:
    explicit Lambda(std::function<Tensor(const Tensor&)> fn) : fn_(std::move(fn)) {}
    Tensor forward(const Tensor& x) override { return fn_(x); }
    std::string name() const override { return "Lambda"; }

private:
    std::function<Tensor(const Tensor&)> fn_;
};

} // namespace nn
} // namespace novatorch
