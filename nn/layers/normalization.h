#pragma once
#include "../module.h"
#include "../../core/ops.h"

namespace novatorch {
namespace nn {

// Normalizes over the trailing `normalized_shape` dimensions
class LayerNorm : public Module {
public:
    explicit LayerNorm(Shape normalized_shape, float eps = 1e-5f, bool elementwise_affine = true)
        : norm_shape_(std::move(normalized_shape)), eps_(eps), affine_(elementwise_affine) {
        if (affine_) {
            Tensor w = Tensor::ones(norm_shape_, DType::Float32, Device::cuda());
            Tensor b = Tensor::zeros(norm_shape_, DType::Float32, Device::cuda());
            register_parameter("weight", w);
            register_parameter("bias", b);
        }
    }
    LayerNorm(int dim, float eps = 1e-5f, bool elementwise_affine = true)
        : LayerNorm(Shape{dim}, eps, elementwise_affine) {}

    Tensor forward(const Tensor& x) override {
        return ops::layer_norm(x, norm_shape_,
                               affine_ ? params_["weight"].tensor() : Tensor(),
                               affine_ ? params_["bias"].tensor()   : Tensor(),
                               eps_);
    }
    std::string name() const override { return "LayerNorm" + shape_to_string(norm_shape_); }

private:
    Shape norm_shape_;
    float eps_;
    bool  affine_;
};

// Root-mean-square normalization (no mean subtraction, no bias)
class RMSNorm : public Module {
public:
    explicit RMSNorm(int dim, float eps = 1e-6f) : dim_(dim), eps_(eps) {
        register_parameter("weight", Tensor::ones({dim}, DType::Float32, Device::cuda()));
    }

    Tensor forward(const Tensor& x) override {
        return ops::rms_norm(x, params_["weight"].tensor(), eps_);
    }
    std::string name() const override { return "RMSNorm(" + std::to_string(dim_) + ")"; }

private:
    int   dim_;
    float eps_;
};

// Batch normalization over [N, C, H, W]
class BatchNorm2d : public Module {
public:
    explicit BatchNorm2d(int num_features, float eps = 1e-5f, float momentum = 0.1f,
                         bool affine = true, bool track_running_stats = true)
        : features_(num_features), eps_(eps), momentum_(momentum),
          affine_(affine), track_(track_running_stats) {
        if (affine_) {
            register_parameter("weight", Tensor::ones({num_features}, DType::Float32, Device::cuda()));
            register_parameter("bias",   Tensor::zeros({num_features}, DType::Float32, Device::cuda()));
        }
        if (track_) {
            register_buffer("running_mean", Tensor::zeros({num_features}, DType::Float32, Device::cuda()));
            register_buffer("running_var",  Tensor::ones({num_features}, DType::Float32, Device::cuda()));
        }
    }

    Tensor forward(const Tensor& x) override {
        Tensor empty;
        Tensor& rm = track_ ? buffer("running_mean") : empty;
        Tensor& rv = track_ ? buffer("running_var")  : empty;
        bool use_batch_stats = is_training() || !track_;
        return ops::batch_norm(x,
                               affine_ ? params_["weight"].tensor() : Tensor(),
                               affine_ ? params_["bias"].tensor()   : Tensor(),
                               rm, rv, use_batch_stats, momentum_, eps_);
    }
    std::string name() const override { return "BatchNorm2d(" + std::to_string(features_) + ")"; }

private:
    int   features_;
    float eps_, momentum_;
    bool  affine_, track_;
};

} // namespace nn
} // namespace novatorch
