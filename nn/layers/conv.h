#pragma once
#include <cmath>
#include "../module.h"
#include "../../core/ops.h"

namespace novatorch {
namespace nn {

// 2-D convolution. Input [N, C_in, H, W] -> output [N, C_out, OH, OW].
class Conv2d : public Module {
public:
    Conv2d(int in_channels, int out_channels, int kernel_size,
           int stride = 1, int padding = 0, int dilation = 1,
           int groups = 1, bool bias = true)
        : in_(in_channels), out_(out_channels), k_(kernel_size), stride_(stride),
          padding_(padding), dilation_(dilation), groups_(groups), use_bias_(bias) {
        if (groups <= 0 || in_channels % groups || out_channels % groups)
            throw std::runtime_error("Conv2d: channels must be divisible by groups");

        Tensor w = Tensor::empty({out_channels, in_channels / groups, kernel_size, kernel_size},
                                 DType::Float32, Device::cuda());
        init::kaiming_uniform_(w);
        register_parameter("weight", w);

        if (use_bias_) {
            int64_t fan_in = static_cast<int64_t>(in_channels / groups) * kernel_size * kernel_size;
            float bound = 1.f / std::sqrt(static_cast<float>(std::max<int64_t>(fan_in, 1)));
            Tensor b = Tensor::empty({out_channels}, DType::Float32, Device::cuda());
            b.uniform_(-bound, bound);
            register_parameter("bias", b);
        }
    }

    Tensor forward(const Tensor& x) override {
        return ops::conv2d(x, weight(), use_bias_ ? bias() : Tensor(),
                           stride_, padding_, dilation_, groups_);
    }

    Tensor& weight() { return params_["weight"].tensor(); }
    Tensor& bias()   { return params_["bias"].tensor(); }

    std::string name() const override {
        return "Conv2d(" + std::to_string(in_) + " -> " + std::to_string(out_) +
               ", k=" + std::to_string(k_) + ", stride=" + std::to_string(stride_) +
               ", pad=" + std::to_string(padding_) + ")";
    }

private:
    int in_, out_, k_, stride_, padding_, dilation_, groups_;
    bool use_bias_;
};

class MaxPool2d : public Module {
public:
    explicit MaxPool2d(int kernel_size, int stride = -1, int padding = 0)
        : k_(kernel_size), stride_(stride > 0 ? stride : kernel_size), padding_(padding) {}

    Tensor forward(const Tensor& x) override {
        return ops::max_pool2d(x, k_, stride_, padding_);
    }
    std::string name() const override { return "MaxPool2d(k=" + std::to_string(k_) + ")"; }

private:
    int k_, stride_, padding_;
};

class AvgPool2d : public Module {
public:
    explicit AvgPool2d(int kernel_size, int stride = -1, int padding = 0)
        : k_(kernel_size), stride_(stride > 0 ? stride : kernel_size), padding_(padding) {}

    Tensor forward(const Tensor& x) override {
        return ops::avg_pool2d(x, k_, stride_, padding_);
    }
    std::string name() const override { return "AvgPool2d(k=" + std::to_string(k_) + ")"; }

private:
    int k_, stride_, padding_;
};

// Global average pooling over the spatial dims: [N, C, H, W] -> [N, C]
class AdaptiveAvgPool2d : public Module {
public:
    explicit AdaptiveAvgPool2d(int output_size = 1) : out_size_(output_size) {
        if (output_size != 1)
            throw std::runtime_error("AdaptiveAvgPool2d currently supports output_size=1");
    }

    Tensor forward(const Tensor& x) override {
        int k_h = static_cast<int>(x.size(2));
        int k_w = static_cast<int>(x.size(3));
        if (k_h != k_w)
            throw std::runtime_error("AdaptiveAvgPool2d: expected square feature maps");
        return ops::avg_pool2d(x, k_h, k_h, 0);
    }
    std::string name() const override { return "AdaptiveAvgPool2d"; }

private:
    int out_size_;
};

} // namespace nn
} // namespace novatorch
