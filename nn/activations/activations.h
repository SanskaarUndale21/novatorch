#pragma once
#include "../module.h"
#include "../../cuda/kernels/elementwise.cuh"
#include "../../cuda/kernels/reduction.cuh"

namespace titancore {
namespace nn {

// ---------------------------------------------------------------
// Functional activation implementations
// ---------------------------------------------------------------
namespace functional {

inline Tensor relu(const Tensor& x) {
    auto out = Tensor::empty(x.shape(), x.dtype(), x.device());
    int64_t n = x.numel();
    if (x.device().is_cuda() && x.dtype() == DType::Float32) {
        kernels::elementwise_unary_kernel<float, kernels::ReluOp>
            <<<kernels::grid1d(n), kernels::kBlockSize>>>(
            out.data<float>(), x.data<float>(), n, kernels::ReluOp{});
    }
    return out;
}

inline Tensor sigmoid(const Tensor& x) {
    auto out = Tensor::empty(x.shape(), x.dtype(), x.device());
    int64_t n = x.numel();
    if (x.device().is_cuda() && x.dtype() == DType::Float32) {
        kernels::elementwise_unary_kernel<float, kernels::SigmoidOp>
            <<<kernels::grid1d(n), kernels::kBlockSize>>>(
            out.data<float>(), x.data<float>(), n, kernels::SigmoidOp{});
    }
    return out;
}

inline Tensor tanh(const Tensor& x) {
    auto out = Tensor::empty(x.shape(), x.dtype(), x.device());
    int64_t n = x.numel();
    if (x.device().is_cuda() && x.dtype() == DType::Float32) {
        kernels::elementwise_unary_kernel<float, kernels::TanhOp>
            <<<kernels::grid1d(n), kernels::kBlockSize>>>(
            out.data<float>(), x.data<float>(), n, kernels::TanhOp{});
    }
    return out;
}

inline Tensor gelu(const Tensor& x) {
    auto out = Tensor::empty(x.shape(), x.dtype(), x.device());
    int64_t n = x.numel();
    if (x.device().is_cuda() && x.dtype() == DType::Float32) {
        kernels::elementwise_unary_kernel<float, kernels::GeluOp>
            <<<kernels::grid1d(n), kernels::kBlockSize>>>(
            out.data<float>(), x.data<float>(), n, kernels::GeluOp{});
    }
    return out;
}

inline Tensor silu(const Tensor& x) {
    auto out = Tensor::empty(x.shape(), x.dtype(), x.device());
    int64_t n = x.numel();
    if (x.device().is_cuda() && x.dtype() == DType::Float32) {
        kernels::elementwise_unary_kernel<float, kernels::SiluOp>
            <<<kernels::grid1d(n), kernels::kBlockSize>>>(
            out.data<float>(), x.data<float>(), n, kernels::SiluOp{});
    }
    return out;
}

inline Tensor leaky_relu(const Tensor& x, float neg_slope = 0.01f) {
    auto out = Tensor::empty(x.shape(), x.dtype(), x.device());
    int64_t n = x.numel();
    if (x.device().is_cuda() && x.dtype() == DType::Float32) {
        kernels::elementwise_unary_kernel<float, kernels::LeakyReluOp>
            <<<kernels::grid1d(n), kernels::kBlockSize>>>(
            out.data<float>(), x.data<float>(), n, kernels::LeakyReluOp{neg_slope});
    }
    return out;
}

inline Tensor softmax(const Tensor& x, int dim = -1) {
    if (dim < 0) dim += static_cast<int>(x.ndim());
    auto out = Tensor::empty(x.shape(), x.dtype(), x.device());
    if (x.device().is_cuda() && x.dtype() == DType::Float32) {
        int64_t cols = x.size(dim);
        int64_t rows = x.numel() / cols;
        kernels::softmax_kernel<float>
            <<<rows, kernels::kBlockSize>>>(
            out.data<float>(), x.data<float>(), (int)rows, (int)cols);
    }
    return out;
}

inline Tensor log_softmax(const Tensor& x, int dim = -1) {
    if (dim < 0) dim += static_cast<int>(x.ndim());
    auto out = Tensor::empty(x.shape(), x.dtype(), x.device());
    if (x.device().is_cuda() && x.dtype() == DType::Float32) {
        int64_t cols = x.size(dim);
        int64_t rows = x.numel() / cols;
        kernels::log_softmax_kernel<float>
            <<<rows, kernels::kBlockSize>>>(
            out.data<float>(), x.data<float>(), (int)rows, (int)cols);
    }
    return out;
}

inline Tensor dropout(const Tensor& x, float p = 0.5f, bool training = true) {
    if (!training || p == 0.f) return x;
    auto out  = Tensor::empty(x.shape(), x.dtype(), x.device());
    auto mask = Tensor::empty(x.shape(), DType::Float32, x.device());
    int64_t n = x.numel();
    static uint64_t seed = 42;
    if (x.device().is_cuda() && x.dtype() == DType::Float32) {
        kernels::dropout_kernel
            <<<kernels::grid1d(n), kernels::kBlockSize>>>(
            out.data<float>(), x.data<float>(), mask.data<float>(),
            p, n, seed++);
    }
    return out;
}

} // namespace functional

// ---------------------------------------------------------------
// Module wrappers
// ---------------------------------------------------------------
class ReLU : public Module {
public:
    explicit ReLU(bool inplace = false) : inplace_(inplace) {}
    Tensor forward(const Tensor& x) override { return functional::relu(x); }
    std::string name() const override { return "ReLU"; }
private:
    bool inplace_;
};

class GELU : public Module {
public:
    Tensor forward(const Tensor& x) override { return functional::gelu(x); }
    std::string name() const override { return "GELU"; }
};

class SiLU : public Module {
public:
    Tensor forward(const Tensor& x) override { return functional::silu(x); }
    std::string name() const override { return "SiLU"; }
};

class Sigmoid : public Module {
public:
    Tensor forward(const Tensor& x) override { return functional::sigmoid(x); }
    std::string name() const override { return "Sigmoid"; }
};

class Tanh : public Module {
public:
    Tensor forward(const Tensor& x) override { return functional::tanh(x); }
    std::string name() const override { return "Tanh"; }
};

class LeakyReLU : public Module {
public:
    explicit LeakyReLU(float neg_slope = 0.01f) : neg_slope_(neg_slope) {}
    Tensor forward(const Tensor& x) override { return functional::leaky_relu(x, neg_slope_); }
    std::string name() const override { return "LeakyReLU"; }
private:
    float neg_slope_;
};

class Softmax : public Module {
public:
    explicit Softmax(int dim = -1) : dim_(dim) {}
    Tensor forward(const Tensor& x) override { return functional::softmax(x, dim_); }
    std::string name() const override { return "Softmax"; }
private:
    int dim_;
};

class LogSoftmax : public Module {
public:
    explicit LogSoftmax(int dim = -1) : dim_(dim) {}
    Tensor forward(const Tensor& x) override { return functional::log_softmax(x, dim_); }
    std::string name() const override { return "LogSoftmax"; }
private:
    int dim_;
};

class Dropout : public Module {
public:
    explicit Dropout(float p = 0.5f) : p_(p) {}
    Tensor forward(const Tensor& x) override {
        return functional::dropout(x, p_, training_);
    }
    std::string name() const override { return "Dropout"; }
private:
    float p_;
};

class Flatten : public Module {
public:
    Flatten(int start_dim = 1, int end_dim = -1)
        : start_(start_dim), end_(end_dim) {}
    Tensor forward(const Tensor& x) override { return x.flatten(start_, end_); }
    std::string name() const override { return "Flatten"; }
private:
    int start_, end_;
};

} // namespace nn
} // namespace titancore
