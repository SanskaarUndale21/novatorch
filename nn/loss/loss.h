#pragma once
#include "../module.h"
#include "../activations/activations.h"
#include <cassert>

namespace novatorch {
namespace nn {

// ---------------------------------------------------------------
// Loss functions
// ---------------------------------------------------------------

// MSE: mean((input - target)^2)
class MSELoss : public Module {
public:
    enum class Reduction { None, Mean, Sum };
    explicit MSELoss(Reduction reduction = Reduction::Mean) : reduction_(reduction) {}

    Tensor forward(const Tensor& input, const Tensor& target) override {
        auto diff = input - target;
        auto sq   = diff.mul(diff);
        switch (reduction_) {
            case Reduction::None: return sq;
            case Reduction::Sum:  return sq.sum();
            case Reduction::Mean: return sq.mean();
        }
        return sq.mean();
    }

    std::string name() const override { return "MSELoss"; }

private:
    Reduction reduction_;
};

// MAE (L1 Loss): mean(|input - target|)
class L1Loss : public Module {
public:
    enum class Reduction { None, Mean, Sum };
    explicit L1Loss(Reduction reduction = Reduction::Mean) : reduction_(reduction) {}

    Tensor forward(const Tensor& input, const Tensor& target) override {
        auto diff = (input - target).abs();
        switch (reduction_) {
            case Reduction::None: return diff;
            case Reduction::Sum:  return diff.sum();
            case Reduction::Mean: return diff.mean();
        }
        return diff.mean();
    }

    std::string name() const override { return "L1Loss"; }

private:
    Reduction reduction_;
};

// Huber Loss (smooth L1)
class HuberLoss : public Module {
public:
    explicit HuberLoss(float delta = 1.f) : delta_(delta) {}

    Tensor forward(const Tensor& input, const Tensor& target) override {
        auto diff = (input - target).abs();
        // if |diff| <= delta: 0.5 * diff^2 / delta
        // else: diff - 0.5 * delta
        auto quadratic = diff.clamp(0.f, delta_).pow(2.f) * (0.5f / delta_);
        auto loss = quadratic;
        return loss.mean();
    }

    std::string name() const override { return "HuberLoss"; }

private:
    float delta_;
};

// Cross Entropy Loss: NLL(LogSoftmax(input), target)
class CrossEntropyLoss : public Module {
public:
    explicit CrossEntropyLoss(float label_smoothing = 0.f)
        : label_smoothing_(label_smoothing) {}

    // input: [N, C] (raw logits), target: [N] (class indices as float)
    Tensor forward(const Tensor& input, const Tensor& target) override {
        // log_softmax
        auto log_probs = functional::log_softmax(input, 1);

        // Gather log probs at target indices
        // NLLLoss = -log_probs[i, target[i]]
        int N = input.size(0);
        int C = input.size(1);

        // For simplicity, do this on CPU then copy back
        // In production this would be a CUDA gather kernel
        auto log_probs_cpu = log_probs.cpu();
        auto target_cpu    = target.cpu();
        const float* lp    = log_probs_cpu.data<float>();
        const float* tgt   = target_cpu.data<float>();

        float total_loss = 0.f;
        for (int i = 0; i < N; ++i) {
            int cls = static_cast<int>(tgt[i]);
            if (label_smoothing_ > 0.f) {
                float smooth_loss = 0.f;
                for (int c = 0; c < C; ++c) smooth_loss -= lp[i * C + c];
                smooth_loss /= C;
                total_loss += (1.f - label_smoothing_) * (-lp[i * C + cls])
                            + label_smoothing_ * smooth_loss;
            } else {
                total_loss -= lp[i * C + cls];
            }
        }
        total_loss /= N;

        // Return as GPU scalar tensor
        auto loss = Tensor::from_data(&total_loss, {1}, DType::Float32,
                                       Device::cpu(), input.device());
        return loss;
    }

    std::string name() const override { return "CrossEntropyLoss"; }

private:
    float label_smoothing_;
};

// Binary Cross Entropy
class BCELoss : public Module {
public:
    Tensor forward(const Tensor& input, const Tensor& target) override {
        // BCE = -[t * log(p) + (1-t) * log(1-p)]
        auto eps = 1e-7f;
        auto p   = input.clamp(eps, 1.f - eps);
        auto log_p     = p.log();
        auto log_1mp   = (Tensor::ones(p.shape(), p.dtype(), p.device()) - p).log();
        auto ones      = Tensor::ones(target.shape(), target.dtype(), target.device());
        auto loss      = target.mul(log_p).add((ones - target).mul(log_1mp)).neg();
        return loss.mean();
    }

    std::string name() const override { return "BCELoss"; }
};

// BCE with Logits (numerically stable)
class BCEWithLogitsLoss : public Module {
public:
    Tensor forward(const Tensor& input, const Tensor& target) override {
        // max(x, 0) - x*y + log(1 + exp(-|x|))
        auto relu_x    = functional::relu(input);
        auto neg_abs_x = input.abs().neg();
        auto log1pe    = (Tensor::ones(neg_abs_x.shape(), neg_abs_x.dtype(), neg_abs_x.device())
                          + neg_abs_x.exp()).log();
        auto loss      = relu_x - input.mul(target) + log1pe;
        return loss.mean();
    }

    std::string name() const override { return "BCEWithLogitsLoss"; }
};

// Focal Loss (for class imbalance)
class FocalLoss : public Module {
public:
    FocalLoss(float gamma = 2.f, float alpha = 0.25f) : gamma_(gamma), alpha_(alpha) {}

    Tensor forward(const Tensor& input, const Tensor& target) override {
        auto p      = functional::sigmoid(input);
        auto eps    = 1e-7f;
        auto p_clip = p.clamp(eps, 1.f - eps);
        auto ce     = target.mul(p_clip.log()).add(
                      (Tensor::ones(target.shape(), target.dtype(), target.device()) - target)
                      .mul((Tensor::ones(p_clip.shape(), p_clip.dtype(), p_clip.device())
                            - p_clip).log())).neg();

        // focal weight: (1-p_t)^gamma
        auto p_t    = target.mul(p).add(
                      (Tensor::ones(target.shape(), target.dtype(), target.device()) - target)
                      .mul(Tensor::ones(p.shape(), p.dtype(), p.device()) - p));
        auto weight = (Tensor::ones(p_t.shape(), p_t.dtype(), p_t.device()) - p_t).pow(gamma_);
        return (ce.mul(weight) * alpha_).mean();
    }

    std::string name() const override { return "FocalLoss"; }

private:
    float gamma_, alpha_;
};

// KL Divergence
class KLDivLoss : public Module {
public:
    Tensor forward(const Tensor& input, const Tensor& target) override {
        // KL(target || input) = target * (log(target) - input)
        // input is assumed to be log-probabilities
        auto eps    = 1e-8f;
        auto t_clip = target.clamp(eps, 1.f);
        auto loss   = t_clip.mul(t_clip.log() - input);
        return loss.mean();
    }

    std::string name() const override { return "KLDivLoss"; }
};

} // namespace nn
} // namespace novatorch
