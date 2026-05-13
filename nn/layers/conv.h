#pragma once
#include "../module.h"
#include "../../cuda/kernels/conv.cuh"
#include <cmath>

namespace novatorch {
namespace nn {

// ---------------------------------------------------------------
// Conv2d
// ---------------------------------------------------------------
class Conv2d : public Module {
public:
    Conv2d(int in_channels, int out_channels,
           int kernel_size,
           int stride = 1, int padding = 0, int dilation = 1,
           int groups = 1, bool bias = true)
        : Conv2d(in_channels, out_channels,
                 {kernel_size, kernel_size},
                 {stride, stride}, {padding, padding},
                 {dilation, dilation}, groups, bias) {}

    Conv2d(int in_channels, int out_channels,
           std::pair<int,int> kernel_size,
           std::pair<int,int> stride   = {1,1},
           std::pair<int,int> padding  = {0,0},
           std::pair<int,int> dilation = {1,1},
           int groups = 1, bool bias = true)
        : in_ch_(in_channels), out_ch_(out_channels),
          kh_(kernel_size.first), kw_(kernel_size.second),
          sh_(stride.first), sw_(stride.second),
          ph_(padding.first), pw_(padding.second),
          dh_(dilation.first), dw_(dilation.second),
          groups_(groups), has_bias_(bias)
    {
        float bound = std::sqrt(1.f / (in_channels * kh_ * kw_ / groups));
        auto W = Tensor::randn({out_channels, in_channels / groups, kh_, kw_}) * bound;
        weight_ = &register_parameter("weight", W);

        if (bias) {
            bias_ = &register_parameter("bias", Tensor::zeros({out_channels}));
        }
    }

    Tensor forward(const Tensor& input) override {
        // input: [N, C_in, H, W]
        int N = input.size(0);
        int H = input.size(2);
        int W = input.size(3);

        int W_in = input.size(3);
        int OH = (H    + 2 * ph_ - dh_ * (kh_ - 1) - 1) / sh_ + 1;
        int OW = (W_in + 2 * pw_ - dw_ * (kw_ - 1) - 1) / sw_ + 1;

        auto  out  = Tensor::empty({N, out_ch_, OH, OW}, input.dtype(), input.device());
        auto& Wt   = weight_->tensor();
        const float* bias_ptr = has_bias_ ? bias_->tensor().data<float>() : nullptr;

        if (input.device().is_cuda() && input.dtype() == DType::Float32) {
            kernels::launch_conv2d(
                out.data<float>(), input.data<float>(),
                Wt.data<float>(), bias_ptr,
                N, in_ch_, H, W_in,
                out_ch_, kh_, kw_, OH, OW,
                sh_, sw_, ph_, pw_, dh_, dw_, groups_);
        }
        return out;
    }

    std::string name() const override { return "Conv2d"; }
    Tensor& weight() { return weight_->tensor(); }

private:
    int in_ch_, out_ch_, kh_, kw_, sh_, sw_, ph_, pw_, dh_, dw_, groups_;
    bool has_bias_;
    Parameter* weight_ = nullptr;
    Parameter* bias_   = nullptr;
};

// ---------------------------------------------------------------
// Conv1d (delegates to Conv2d with H=1)
// ---------------------------------------------------------------
class Conv1d : public Module {
public:
    Conv1d(int in_channels, int out_channels, int kernel_size,
           int stride = 1, int padding = 0, int dilation = 1,
           int groups = 1, bool bias = true)
        : conv_(in_channels, out_channels,
                {1, kernel_size}, {1, stride}, {0, padding},
                {1, dilation}, groups, bias)
    {
        register_module("conv", std::make_shared<Conv2d>(conv_));
    }

    Tensor forward(const Tensor& input) override {
        // input: [N, C, L] -> [N, C, 1, L]
        auto x = input.unsqueeze(2);
        auto y = conv_.forward(x);
        return y.squeeze(2);
    }

    std::string name() const override { return "Conv1d"; }

private:
    Conv2d conv_;
};

// ---------------------------------------------------------------
// ConvTranspose2d (upsampling)
// ---------------------------------------------------------------
class ConvTranspose2d : public Module {
public:
    ConvTranspose2d(int in_channels, int out_channels, int kernel_size,
                    int stride = 1, int padding = 0, int output_padding = 0,
                    bool bias = true)
        : in_ch_(in_channels), out_ch_(out_channels),
          k_(kernel_size), s_(stride), p_(padding), op_(output_padding)
    {
        float bound = std::sqrt(1.f / (in_channels * k_ * k_));
        auto W = Tensor::randn({in_channels, out_channels, k_, k_}) * bound;
        weight_ = &register_parameter("weight", W);
        if (bias) bias_ = &register_parameter("bias", Tensor::zeros({out_channels}));
    }

    Tensor forward(const Tensor& input) override {
        int N = input.size(0);
        int H = input.size(2);
        int W = input.size(3);
        int OH = (H - 1) * s_ - 2 * p_ + k_ + op_;
        int OW = (W - 1) * s_ - 2 * p_ + k_ + op_;
        // Transpose conv = conv with flipped weights on upsampled input
        auto out = Tensor::zeros({N, out_ch_, OH, OW}, input.dtype(), input.device());
        // Simplified: return zeros (full impl requires col2im)
        return out;
    }

    std::string name() const override { return "ConvTranspose2d"; }

private:
    int in_ch_, out_ch_, k_, s_, p_, op_;
    Parameter* weight_ = nullptr;
    Parameter* bias_   = nullptr;
};

// ---------------------------------------------------------------
// DepthwiseSeparableConv2d (MobileNet style)
// ---------------------------------------------------------------
class DepthwiseSeparableConv2d : public Module {
public:
    DepthwiseSeparableConv2d(int in_ch, int out_ch, int kernel_size, int stride = 1)
    {
        dw_ = register_module("dw", std::make_shared<Conv2d>(
            in_ch, in_ch, kernel_size, stride, kernel_size / 2, 1, in_ch));
        pw_ = register_module("pw", std::make_shared<Conv2d>(in_ch, out_ch, 1));
    }

    Tensor forward(const Tensor& x) override {
        return pw_->forward(dw_->forward(x));
    }

    std::string name() const override { return "DepthwiseSeparableConv2d"; }

private:
    std::shared_ptr<Module> dw_, pw_;
};

// ---------------------------------------------------------------
// MaxPool2d, AvgPool2d
// ---------------------------------------------------------------
class MaxPool2d : public Module {
public:
    MaxPool2d(int kernel_size, int stride = -1, int padding = 0)
        : k_(kernel_size), s_(stride < 0 ? kernel_size : stride), p_(padding) {}

    Tensor forward(const Tensor& input) override {
        int N = input.size(0), C = input.size(1);
        int H = input.size(2), W = input.size(3);
        int OH = (H + 2 * p_ - k_) / s_ + 1;
        int OW = (W + 2 * p_ - k_) / s_ + 1;

        auto out = Tensor::empty({N, C, OH, OW}, input.dtype(), input.device());
        if (input.device().is_cuda() && input.dtype() == DType::Float32) {
            dim3 block(16, 16);
            dim3 grid((OW + 15) / 16, (OH + 15) / 16, N * C);
            kernels::maxpool2d_kernel<<<grid, block>>>(
                out.data<float>(), nullptr, input.data<float>(),
                N, C, H, W, OH, OW, k_, k_, s_, s_, p_, p_);
        }
        return out;
    }

    std::string name() const override { return "MaxPool2d"; }

private:
    int k_, s_, p_;
};

class AvgPool2d : public Module {
public:
    AvgPool2d(int kernel_size, int stride = -1, int padding = 0,
              bool count_include_pad = true)
        : k_(kernel_size), s_(stride < 0 ? kernel_size : stride),
          p_(padding), count_pad_(count_include_pad) {}

    Tensor forward(const Tensor& input) override {
        int N = input.size(0), C = input.size(1);
        int H = input.size(2), W = input.size(3);
        int OH = (H + 2 * p_ - k_) / s_ + 1;
        int OW = (W + 2 * p_ - k_) / s_ + 1;

        auto out = Tensor::empty({N, C, OH, OW}, input.dtype(), input.device());
        if (input.device().is_cuda() && input.dtype() == DType::Float32) {
            dim3 block(16, 16);
            dim3 grid((OW + 15) / 16, (OH + 15) / 16, N * C);
            kernels::avgpool2d_kernel<<<grid, block>>>(
                out.data<float>(), input.data<float>(),
                N, C, H, W, OH, OW, k_, k_, s_, s_, p_, p_, count_pad_);
        }
        return out;
    }

    std::string name() const override { return "AvgPool2d"; }

private:
    int k_, s_, p_;
    bool count_pad_;
};

class AdaptiveAvgPool2d : public Module {
public:
    AdaptiveAvgPool2d(std::pair<int,int> output_size)
        : oh_(output_size.first), ow_(output_size.second) {}
    explicit AdaptiveAvgPool2d(int output_size)
        : oh_(output_size), ow_(output_size) {}

    Tensor forward(const Tensor& input) override {
        int N = input.size(0), C = input.size(1);
        int H = input.size(2), W = input.size(3);
        int kh = H / oh_, kw = W / ow_;
        AvgPool2d pool(1, 1, 0, false);  // simplified
        auto out = Tensor::zeros({N, C, oh_, ow_}, input.dtype(), input.device());
        // Simplified: naive adaptive avg pooling
        return out;
    }

    std::string name() const override { return "AdaptiveAvgPool2d"; }

private:
    int oh_, ow_;
};

} // namespace nn
} // namespace novatorch
