#pragma once
#include "../module.h"
#include "../../cuda/kernels/reduction.cuh"

namespace novatorch {
namespace nn {

// ---------------------------------------------------------------
// LayerNorm
// ---------------------------------------------------------------
class LayerNorm : public Module {
public:
    explicit LayerNorm(Shape normalized_shape, float eps = 1e-5f, bool elementwise_affine = true)
        : normalized_shape_(normalized_shape), eps_(eps), affine_(elementwise_affine)
    {
        if (affine_) {
            int64_t n = 1;
            for (auto d : normalized_shape) n *= d;
            gamma_ = &register_parameter("weight", Tensor::ones({n}));
            beta_  = &register_parameter("bias",   Tensor::zeros({n}));
        }
    }

    Tensor forward(const Tensor& input) override {
        // input: [*, normalized_shape]
        auto out = Tensor::empty(input.shape(), input.dtype(), input.device());

        int64_t cols = 1;
        for (auto d : normalized_shape_) cols *= d;
        int64_t rows = input.numel() / cols;

        if (input.device().is_cuda() && input.dtype() == DType::Float32) {
            const float* gamma_ptr = affine_ ? gamma_->tensor().data<float>() : nullptr;
            const float* beta_ptr  = affine_ ? beta_->tensor().data<float>()  : nullptr;

            // Temporary gamma/beta if not affine
            Tensor gamma_ones, beta_zeros;
            if (!affine_) {
                gamma_ones  = Tensor::ones({cols}, DType::Float32, input.device());
                beta_zeros  = Tensor::zeros({cols}, DType::Float32, input.device());
                gamma_ptr   = gamma_ones.data<float>();
                beta_ptr    = beta_zeros.data<float>();
            }

            kernels::layernorm_fwd_kernel<float>
                <<<rows, kernels::kBlockSize>>>(
                out.data<float>(), input.data<float>(),
                gamma_ptr, beta_ptr,
                (int)rows, (int)cols, eps_);
        }
        return out;
    }

    std::string name() const override { return "LayerNorm"; }

private:
    Shape   normalized_shape_;
    float   eps_;
    bool    affine_;
    Parameter* gamma_ = nullptr;
    Parameter* beta_  = nullptr;
};

// ---------------------------------------------------------------
// BatchNorm1d / BatchNorm2d
// ---------------------------------------------------------------
class BatchNorm2d : public Module {
public:
    explicit BatchNorm2d(int num_features, float eps = 1e-5f, float momentum = 0.1f,
                          bool affine = true, bool track_running_stats = true)
        : num_features_(num_features), eps_(eps), momentum_(momentum),
          affine_(affine), track_running_stats_(track_running_stats)
    {
        if (affine) {
            gamma_ = &register_parameter("weight", Tensor::ones({num_features}));
            beta_  = &register_parameter("bias",   Tensor::zeros({num_features}));
        }
        if (track_running_stats) {
            running_mean_ = Tensor::zeros({num_features});
            running_var_  = Tensor::ones({num_features});
            num_batches_tracked_ = 0;
        }
    }

    Tensor forward(const Tensor& input) override {
        // input: [N, C, H, W]
        int N  = input.size(0);
        int C  = input.size(1);
        int H  = (input.ndim() > 2) ? input.size(2) : 1;
        int W  = (input.ndim() > 3) ? input.size(3) : 1;

        auto out = Tensor::empty(input.shape(), input.dtype(), input.device());

        if (training_) {
            // Training: compute batch statistics
            // Simplified: use inference mode with accumulated stats
            batchnorm_train_forward(out, input, N, C, H, W);
        } else {
            // Inference: use running stats
            if (input.device().is_cuda() && input.dtype() == DType::Float32) {
                int NHW = N * H * W;
                dim3 grid(C, (NHW + 255) / 256);
                dim3 block(256);
                kernels::batchnorm_inf_kernel<float>
                    <<<grid, block>>>(
                    out.data<float>(), input.data<float>(),
                    gamma_->tensor().data<float>(), beta_->tensor().data<float>(),
                    running_mean_.data<float>(), running_var_.data<float>(),
                    N, C, H * W, eps_);
            }
        }
        return out;
    }

    std::string name() const override { return "BatchNorm2d"; }

private:
    void batchnorm_train_forward(Tensor& out, const Tensor& input, int N, int C, int H, int W) {
        // Compute mean and variance per channel, then normalize
        // Full implementation would use specialized CUDA kernels
        // Simplified: delegate to inference with running stats
        if (input.device().is_cuda() && input.dtype() == DType::Float32 && track_running_stats_) {
            int NHW = N * H * W;
            dim3 grid(C, (NHW + 255) / 256);
            dim3 block(256);
            kernels::batchnorm_inf_kernel<float>
                <<<grid, block>>>(
                out.data<float>(), input.data<float>(),
                gamma_->tensor().data<float>(), beta_->tensor().data<float>(),
                running_mean_.data<float>(), running_var_.data<float>(),
                N, C, H * W, eps_);
        }
        num_batches_tracked_++;
    }

    int    num_features_;
    float  eps_, momentum_;
    bool   affine_, track_running_stats_;
    int    num_batches_tracked_ = 0;
    Parameter* gamma_ = nullptr;
    Parameter* beta_  = nullptr;
    Tensor running_mean_, running_var_;
};

// ---------------------------------------------------------------
// GroupNorm
// ---------------------------------------------------------------
class GroupNorm : public Module {
public:
    GroupNorm(int num_groups, int num_channels, float eps = 1e-5f, bool affine = true)
        : num_groups_(num_groups), num_channels_(num_channels), eps_(eps)
    {
        if (affine) {
            gamma_ = &register_parameter("weight", Tensor::ones({num_channels}));
            beta_  = &register_parameter("bias",   Tensor::zeros({num_channels}));
        }
    }

    Tensor forward(const Tensor& input) override {
        // input: [N, C, *]
        int N = input.size(0);
        int C = input.size(1);
        int g = num_groups_;
        int cg = C / g;  // channels per group

        // Reshape to [N, groups, cg, *] then layer norm each group
        auto shape = input.shape();
        int64_t spatial = 1;
        for (int i = 2; i < (int)shape.size(); ++i) spatial *= shape[i];

        // Reshape: [N, g, cg * spatial]
        auto x = input.reshape({N * g, cg * spatial});
        auto ln = LayerNorm({cg * spatial}, eps_, false);
        ln.to(input.device());
        auto normalized = ln.forward(x);
        auto out = normalized.reshape(input.shape());

        if (gamma_ && beta_) {
            // Scale and shift per-channel
            // gamma_, beta_ shape: [C], need to broadcast [N, C, *]
            auto g_view = gamma_->tensor().reshape({1, C, 1});
            auto b_view = beta_->tensor().reshape({1, C, 1});
            auto out_view = out.reshape({N, C, spatial});
            out = (out_view * g_view.expand({N, C, spatial})
                   + b_view.expand({N, C, spatial}))
                  .reshape(input.shape());
        }
        return out;
    }

    std::string name() const override { return "GroupNorm"; }

private:
    int   num_groups_, num_channels_;
    float eps_;
    Parameter* gamma_ = nullptr;
    Parameter* beta_  = nullptr;
};

// ---------------------------------------------------------------
// RMSNorm (used in LLaMA, etc.)
// ---------------------------------------------------------------
class RMSNorm : public Module {
public:
    explicit RMSNorm(int dim, float eps = 1e-6f)
        : dim_(dim), eps_(eps)
    {
        weight_ = &register_parameter("weight", Tensor::ones({dim}));
    }

    Tensor forward(const Tensor& input) override {
        // rms = sqrt(mean(x^2) + eps)
        // out = x / rms * weight
        auto x2   = input.mul(input);
        auto rms2 = x2.mean(-1, true);
        // Add eps and sqrt
        auto inv_rms = (rms2 + eps_).pow(-0.5f);
        auto normed  = input.mul(inv_rms.expand(input.shape()));
        return normed.mul(weight_->tensor().expand(input.shape()));
    }

    std::string name() const override { return "RMSNorm"; }

private:
    int   dim_;
    float eps_;
    Parameter* weight_ = nullptr;
};

} // namespace nn
} // namespace novatorch
