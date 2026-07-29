#pragma once
#include <vector>
#include <string>
#include <map>
#include <memory>
#include "../../core/tensor.h"

namespace novatorch {
namespace nn {
namespace optim {

// ---------------------------------------------------------------
// Base optimizer. Holds handles to the parameters (they share storage
// with the module's tensors) plus any per-parameter state.
// ---------------------------------------------------------------
class Optimizer {
public:
    explicit Optimizer(std::vector<Tensor> params, float lr);
    virtual ~Optimizer() = default;

    virtual void step() = 0;
    virtual std::string name() const { return "Optimizer"; }

    // Clears .grad on every parameter
    void zero_grad(bool set_to_none = true);

    float get_lr() const     { return lr_; }
    void  set_lr(float lr)   { lr_ = lr; }
    int64_t num_steps() const { return step_count_; }
    const std::vector<Tensor>& params() const { return params_; }

    // Rescales all gradients so their global L2 norm is at most max_norm.
    // Returns the norm before clipping.
    float clip_grad_norm(float max_norm);

protected:
    // Per-parameter state buffer (lazily created, zero initialized)
    Tensor& state(const std::string& key, const Tensor& param);

    std::vector<Tensor> params_;
    std::map<const TensorImpl*, std::map<std::string, Tensor>> state_;
    float   lr_;
    int64_t step_count_ = 0;
};

// ---------------------------------------------------------------
// SGD with optional momentum, Nesterov and weight decay
// ---------------------------------------------------------------
class SGD : public Optimizer {
public:
    SGD(std::vector<Tensor> params, float lr, float momentum = 0.f,
        float weight_decay = 0.f, bool nesterov = false, float dampening = 0.f);
    void step() override;
    std::string name() const override { return "SGD"; }

private:
    float momentum_, weight_decay_, dampening_;
    bool  nesterov_;
};

// ---------------------------------------------------------------
// Adam (decoupled == false) and AdamW (decoupled == true)
// ---------------------------------------------------------------
class Adam : public Optimizer {
public:
    Adam(std::vector<Tensor> params, float lr = 1e-3f, float beta1 = 0.9f, float beta2 = 0.999f,
         float eps = 1e-8f, float weight_decay = 0.f, bool amsgrad = false,
         bool decoupled = false);
    void step() override;
    std::string name() const override { return decoupled_ ? "AdamW" : "Adam"; }

protected:
    float beta1_, beta2_, eps_, weight_decay_;
    bool  amsgrad_, decoupled_;
};

class AdamW : public Adam {
public:
    AdamW(std::vector<Tensor> params, float lr = 1e-3f, float beta1 = 0.9f, float beta2 = 0.999f,
          float eps = 1e-8f, float weight_decay = 0.01f, bool amsgrad = false)
        : Adam(std::move(params), lr, beta1, beta2, eps, weight_decay, amsgrad, true) {}
};

// ---------------------------------------------------------------
// RMSprop
// ---------------------------------------------------------------
class RMSprop : public Optimizer {
public:
    RMSprop(std::vector<Tensor> params, float lr = 1e-2f, float alpha = 0.99f,
            float eps = 1e-8f, float weight_decay = 0.f);
    void step() override;
    std::string name() const override { return "RMSprop"; }

private:
    float alpha_, eps_, weight_decay_;
};

} // namespace optim
} // namespace nn
} // namespace novatorch
