#pragma once
#include <string>
#include "../module.h"
#include "../../core/ops.h"

namespace novatorch {
namespace nn {

// All losses take (prediction, target) and return a scalar tensor
// unless reduction == "none".

class MSELoss : public Module {
public:
    explicit MSELoss(const std::string& reduction = "mean") : reduction_(reduction) {}
    Tensor forward(const Tensor& pred, const Tensor& target) override {
        return ops::mse_loss(pred, target, reduction_);
    }
    std::string name() const override { return "MSELoss"; }
private:
    std::string reduction_;
};

class L1Loss : public Module {
public:
    explicit L1Loss(const std::string& reduction = "mean") : reduction_(reduction) {}
    Tensor forward(const Tensor& pred, const Tensor& target) override {
        return ops::l1_loss(pred, target, reduction_);
    }
    std::string name() const override { return "L1Loss"; }
private:
    std::string reduction_;
};

// logits [.., C] with int32 class targets
class CrossEntropyLoss : public Module {
public:
    explicit CrossEntropyLoss(float label_smoothing = 0.f, int ignore_index = -100,
                              const std::string& reduction = "mean")
        : smoothing_(label_smoothing), ignore_index_(ignore_index), reduction_(reduction) {}

    Tensor forward(const Tensor& logits, const Tensor& targets) override {
        return ops::cross_entropy(logits, targets, ignore_index_, smoothing_, reduction_);
    }
    std::string name() const override { return "CrossEntropyLoss"; }
private:
    float       smoothing_;
    int         ignore_index_;
    std::string reduction_;
};

// log-probabilities [.., C] with int32 class targets
class NLLLoss : public Module {
public:
    explicit NLLLoss(int ignore_index = -100, const std::string& reduction = "mean")
        : ignore_index_(ignore_index), reduction_(reduction) {}

    Tensor forward(const Tensor& log_probs, const Tensor& targets) override {
        return ops::nll_loss(log_probs, targets, ignore_index_, reduction_);
    }
    std::string name() const override { return "NLLLoss"; }
private:
    int         ignore_index_;
    std::string reduction_;
};

class BCEWithLogitsLoss : public Module {
public:
    explicit BCEWithLogitsLoss(const std::string& reduction = "mean") : reduction_(reduction) {}
    Tensor forward(const Tensor& logits, const Tensor& targets) override {
        return ops::binary_cross_entropy_with_logits(logits, targets, reduction_);
    }
    std::string name() const override { return "BCEWithLogitsLoss"; }
private:
    std::string reduction_;
};

} // namespace nn
} // namespace novatorch
