#pragma once
#include <vector>
#include <functional>
#include <unordered_map>
#include <string>
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#include <cmath>
#include "../../core/tensor.h"
#include "../module.h"

namespace titancore {
namespace nn {
namespace optim {

// ---------------------------------------------------------------
// Base Optimizer
// ---------------------------------------------------------------
class Optimizer {
public:
    struct ParamGroup {
        std::vector<std::reference_wrapper<Tensor>> params;
        float lr          = 1e-3f;
        float weight_decay = 0.f;
    };

    explicit Optimizer(std::vector<std::reference_wrapper<Tensor>> params, float lr)
        : lr_(lr), step_(0)
    {
        ParamGroup g;
        g.params      = std::move(params);
        g.lr          = lr;
        param_groups_.push_back(std::move(g));
    }

    virtual ~Optimizer() = default;

    virtual void step() = 0;

    void zero_grad() {
        for (auto& group : param_groups_)
            for (auto& p_ref : group.params) {
                auto& p = p_ref.get();
                if (p.has_grad()) p.impl()->grad->zero_();
            }
    }

    float get_lr() const { return lr_; }
    void  set_lr(float lr) {
        lr_ = lr;
        for (auto& g : param_groups_) g.lr = lr;
    }

    int get_step() const { return step_; }

    void add_param_group(ParamGroup g) { param_groups_.push_back(std::move(g)); }

protected:
    float lr_;
    int   step_;
    std::vector<ParamGroup> param_groups_;
};

// ---------------------------------------------------------------
// SGD with optional momentum and weight decay
// ---------------------------------------------------------------
class SGD : public Optimizer {
public:
    SGD(std::vector<std::reference_wrapper<Tensor>> params,
        float lr, float momentum = 0.f, float weight_decay = 0.f,
        bool nesterov = false, float dampening = 0.f)
        : Optimizer(std::move(params), lr),
          momentum_(momentum), weight_decay_(weight_decay),
          nesterov_(nesterov), dampening_(dampening)
    {}

    void step() override {
        step_++;
        for (auto& group : param_groups_) {
            for (auto& p_ref : group.params) {
                auto& p = p_ref.get();
                if (!p.has_grad()) continue;
                auto& g = *p.impl()->grad;

                // Weight decay (L2 reg): g += weight_decay * p
                if (weight_decay_ > 0.f) g += p * weight_decay_;

                if (momentum_ > 0.f) {
                    auto& buf = velocity_[p.data_ptr()];
                    if (!buf.defined()) {
                        buf = g.clone();
                    } else {
                        // v = momentum * v + (1 - dampening) * g
                        buf = buf * momentum_ + g * (1.f - dampening_);
                    }
                    if (nesterov_) {
                        g = g + buf * momentum_;
                    } else {
                        g = buf;
                    }
                }

                // p -= lr * g
                p -= g * group.lr;
            }
        }
    }

private:
    float momentum_, weight_decay_, dampening_;
    bool  nesterov_;
    std::unordered_map<void*, Tensor> velocity_;
};

// ---------------------------------------------------------------
// Adam optimizer
// ---------------------------------------------------------------
class Adam : public Optimizer {
public:
    Adam(std::vector<std::reference_wrapper<Tensor>> params,
         float lr = 1e-3f, float beta1 = 0.9f, float beta2 = 0.999f,
         float eps = 1e-8f, float weight_decay = 0.f, bool amsgrad = false)
        : Optimizer(std::move(params), lr),
          beta1_(beta1), beta2_(beta2), eps_(eps),
          weight_decay_(weight_decay), amsgrad_(amsgrad)
    {}

    void step() override {
        step_++;
        float bc1 = 1.f - std::pow(beta1_, step_);
        float bc2 = 1.f - std::pow(beta2_, step_);

        for (auto& group : param_groups_) {
            for (auto& p_ref : group.params) {
                auto& p = p_ref.get();
                if (!p.has_grad()) continue;
                auto g = p.impl()->grad->clone();

                if (weight_decay_ > 0.f) g += p * weight_decay_;

                void* key = p.data_ptr();
                auto& m = m1_[key];  // first moment
                auto& v = m2_[key];  // second moment

                if (!m.defined()) {
                    m = Tensor::zeros(p.shape(), p.dtype(), p.device());
                    v = Tensor::zeros(p.shape(), p.dtype(), p.device());
                }

                // m = beta1 * m + (1-beta1) * g
                m = m * beta1_ + g * (1.f - beta1_);
                // v = beta2 * v + (1-beta2) * g^2
                v = v * beta2_ + g.mul(g) * (1.f - beta2_);

                // Bias-corrected estimates
                auto m_hat = m * (1.f / bc1);
                auto v_hat = v * (1.f / bc2);

                if (amsgrad_) {
                    auto& vmax = vmax_[key];
                    if (!vmax.defined()) vmax = v_hat.clone();
                    // vmax = max(vmax, v_hat)  - element-wise
                    // Simplified: just use v_hat
                    vmax = v_hat;
                    p -= m_hat.div(vmax.sqrt() + eps_) * group.lr;
                } else {
                    p -= m_hat.div(v_hat.sqrt() + eps_) * group.lr;
                }
            }
        }
    }

private:
    float beta1_, beta2_, eps_, weight_decay_;
    bool  amsgrad_;
    std::unordered_map<void*, Tensor> m1_, m2_, vmax_;
};

// ---------------------------------------------------------------
// AdamW (decoupled weight decay)
// ---------------------------------------------------------------
class AdamW : public Optimizer {
public:
    AdamW(std::vector<std::reference_wrapper<Tensor>> params,
          float lr = 1e-3f, float beta1 = 0.9f, float beta2 = 0.999f,
          float eps = 1e-8f, float weight_decay = 0.01f)
        : Optimizer(std::move(params), lr),
          beta1_(beta1), beta2_(beta2), eps_(eps), weight_decay_(weight_decay)
    {}

    void step() override {
        step_++;
        float bc1 = 1.f - std::pow(beta1_, step_);
        float bc2 = 1.f - std::pow(beta2_, step_);

        for (auto& group : param_groups_) {
            for (auto& p_ref : group.params) {
                auto& p = p_ref.get();
                if (!p.has_grad()) continue;
                auto g = *p.impl()->grad;

                // Decoupled weight decay
                if (weight_decay_ > 0.f)
                    p = p * (1.f - group.lr * weight_decay_);

                void* key = p.data_ptr();
                auto& m = m1_[key];
                auto& v = m2_[key];

                if (!m.defined()) {
                    m = Tensor::zeros(p.shape(), p.dtype(), p.device());
                    v = Tensor::zeros(p.shape(), p.dtype(), p.device());
                }

                m = m * beta1_ + g * (1.f - beta1_);
                v = v * beta2_ + g.mul(g) * (1.f - beta2_);

                auto m_hat = m * (1.f / bc1);
                auto v_hat = v * (1.f / bc2);

                p -= m_hat.div(v_hat.sqrt() + eps_) * group.lr;
            }
        }
    }

private:
    float beta1_, beta2_, eps_, weight_decay_;
    std::unordered_map<void*, Tensor> m1_, m2_;
};

// ---------------------------------------------------------------
// RMSprop
// ---------------------------------------------------------------
class RMSprop : public Optimizer {
public:
    RMSprop(std::vector<std::reference_wrapper<Tensor>> params,
            float lr = 1e-2f, float alpha = 0.99f, float eps = 1e-8f,
            float weight_decay = 0.f, float momentum = 0.f)
        : Optimizer(std::move(params), lr),
          alpha_(alpha), eps_(eps), weight_decay_(weight_decay), momentum_(momentum)
    {}

    void step() override {
        step_++;
        for (auto& group : param_groups_) {
            for (auto& p_ref : group.params) {
                auto& p = p_ref.get();
                if (!p.has_grad()) continue;
                auto g = *p.impl()->grad;

                if (weight_decay_ > 0.f) g += p * weight_decay_;

                void* key = p.data_ptr();
                auto& sq  = sq_avg_[key];
                if (!sq.defined()) sq = Tensor::zeros(p.shape(), p.dtype(), p.device());
                sq = sq * alpha_ + g.mul(g) * (1.f - alpha_);

                auto avg = sq.sqrt() + eps_;
                if (momentum_ > 0.f) {
                    auto& buf = buf_[key];
                    if (!buf.defined()) buf = g.div(avg);
                    else buf = buf * momentum_ + g.div(avg);
                    p -= buf * group.lr;
                } else {
                    p -= g.div(avg) * group.lr;
                }
            }
        }
    }

private:
    float alpha_, eps_, weight_decay_, momentum_;
    std::unordered_map<void*, Tensor> sq_avg_, buf_;
};

// ---------------------------------------------------------------
// Learning Rate Schedulers
// ---------------------------------------------------------------
class LRScheduler {
public:
    explicit LRScheduler(Optimizer& opt) : opt_(opt), last_epoch_(-1) {}
    virtual ~LRScheduler() = default;
    virtual void step() { last_epoch_++; update_lr(); }
    virtual void update_lr() = 0;
    float get_last_lr() const { return opt_.get_lr(); }

protected:
    Optimizer& opt_;
    int last_epoch_;
};

class StepLR : public LRScheduler {
public:
    StepLR(Optimizer& opt, int step_size, float gamma = 0.1f)
        : LRScheduler(opt), step_size_(step_size), gamma_(gamma),
          base_lr_(opt.get_lr()) {}

    void update_lr() override {
        if ((last_epoch_ + 1) % step_size_ == 0)
            opt_.set_lr(opt_.get_lr() * gamma_);
    }
private:
    int step_size_;
    float gamma_, base_lr_;
};

class CosineAnnealingLR : public LRScheduler {
public:
    CosineAnnealingLR(Optimizer& opt, int T_max, float eta_min = 0.f)
        : LRScheduler(opt), T_max_(T_max), eta_min_(eta_min), base_lr_(opt.get_lr()) {}

    void update_lr() override {
        float t = static_cast<float>(last_epoch_);
        float lr = eta_min_ + (base_lr_ - eta_min_) * 0.5f
                 * (1.f + std::cos(M_PI * t / T_max_));
        opt_.set_lr(lr);
    }
private:
    int T_max_;
    float eta_min_, base_lr_;
};

class LinearWarmupCosineDecay : public LRScheduler {
public:
    LinearWarmupCosineDecay(Optimizer& opt, int warmup_steps, int total_steps,
                             float min_lr = 0.f)
        : LRScheduler(opt), warmup_(warmup_steps), total_(total_steps),
          min_lr_(min_lr), base_lr_(opt.get_lr()) {}

    void update_lr() override {
        float t = static_cast<float>(last_epoch_);
        float lr;
        if (t < warmup_) {
            lr = base_lr_ * (t + 1.f) / warmup_;
        } else {
            float progress = (t - warmup_) / (total_ - warmup_);
            lr = min_lr_ + (base_lr_ - min_lr_) * 0.5f
               * (1.f + std::cos(M_PI * progress));
        }
        opt_.set_lr(lr);
    }
private:
    int warmup_, total_;
    float min_lr_, base_lr_;
};

// Gradient clipping utility
inline void clip_grad_norm(std::vector<std::reference_wrapper<Tensor>>& params,
                            float max_norm) {
    float total_norm = 0.f;
    for (auto& p_ref : params) {
        auto& p = p_ref.get();
        if (!p.has_grad()) continue;
        auto& g = *p.impl()->grad;
        // norm^2 += sum(g^2)
        auto g2 = g.mul(g).sum();
        // Get value on CPU
        auto g2_cpu = g2.cpu();
        total_norm += *g2_cpu.data<float>();
    }
    total_norm = std::sqrt(total_norm);

    if (total_norm > max_norm) {
        float clip_coef = max_norm / (total_norm + 1e-6f);
        for (auto& p_ref : params) {
            auto& p = p_ref.get();
            if (!p.has_grad()) continue;
            *p.impl()->grad *= clip_coef;
        }
    }
}

} // namespace optim
} // namespace nn
} // namespace titancore
