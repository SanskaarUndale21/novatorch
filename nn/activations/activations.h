#pragma once
#include "../module.h"
#include "../../core/ops.h"

namespace novatorch {
namespace nn {

// Every activation here is a thin Module wrapper around a function in ops::
#define NOVATORCH_SIMPLE_ACTIVATION(ClassName, fn_call, label)      \
class ClassName : public Module {                                    \
public:                                                              \
    Tensor forward(const Tensor& x) override { return fn_call; }     \
    std::string name() const override { return label; }              \
};

NOVATORCH_SIMPLE_ACTIVATION(GELU,    ops::gelu(x),    "GELU")
NOVATORCH_SIMPLE_ACTIVATION(SiLU,    ops::silu(x),    "SiLU")
NOVATORCH_SIMPLE_ACTIVATION(Sigmoid, ops::sigmoid(x), "Sigmoid")
NOVATORCH_SIMPLE_ACTIVATION(Tanh,    ops::tanh(x),    "Tanh")

#undef NOVATORCH_SIMPLE_ACTIVATION

class ReLU : public Module {
public:
    explicit ReLU(bool inplace = false) : inplace_(inplace) {}
    Tensor forward(const Tensor& x) override { return ops::relu(x); }
    std::string name() const override { return "ReLU"; }
private:
    bool inplace_;   // accepted for API compatibility; ops are always out-of-place
};

class LeakyReLU : public Module {
public:
    explicit LeakyReLU(float negative_slope = 0.01f) : slope_(negative_slope) {}
    Tensor forward(const Tensor& x) override { return ops::leaky_relu(x, slope_); }
    std::string name() const override { return "LeakyReLU"; }
private:
    float slope_;
};

class ELU : public Module {
public:
    explicit ELU(float alpha = 1.0f) : alpha_(alpha) {}
    Tensor forward(const Tensor& x) override { return ops::elu(x, alpha_); }
    std::string name() const override { return "ELU"; }
private:
    float alpha_;
};

class Softmax : public Module {
public:
    explicit Softmax(int dim = -1) : dim_(dim) {}
    Tensor forward(const Tensor& x) override { return ops::softmax(x, dim_); }
    std::string name() const override { return "Softmax"; }
private:
    int dim_;
};

class LogSoftmax : public Module {
public:
    explicit LogSoftmax(int dim = -1) : dim_(dim) {}
    Tensor forward(const Tensor& x) override { return ops::log_softmax(x, dim_); }
    std::string name() const override { return "LogSoftmax"; }
private:
    int dim_;
};

// Inverted dropout: active in training mode, identity in eval mode
class Dropout : public Module {
public:
    explicit Dropout(float p = 0.5f) : p_(p) {
        if (p < 0.f || p >= 1.f) throw std::runtime_error("Dropout: p must be in [0, 1)");
    }
    Tensor forward(const Tensor& x) override { return ops::dropout(x, p_, is_training()); }
    std::string name() const override { return "Dropout(p=" + std::to_string(p_) + ")"; }
private:
    float p_;
};

} // namespace nn
} // namespace novatorch
