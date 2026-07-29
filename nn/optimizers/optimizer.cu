#include "optimizer.h"
#include "../../core/internal.h"
#include "../../cuda/kernels/common.cuh"
#include "../../cuda/kernels/optim.cuh"
#include "../../autograd/node.h"

#include <cmath>
#include <stdexcept>

namespace novatorch {
namespace nn {
namespace optim {

namespace {
int grid_for(int64_t n) { return kernels::grid1d(n); }
} // namespace

// ---------------------------------------------------------------
// Optimizer
// ---------------------------------------------------------------
Optimizer::Optimizer(std::vector<Tensor> params, float lr)
    : params_(std::move(params)), lr_(lr) {
    if (lr < 0.f) throw std::runtime_error("optimizer: learning rate must be non-negative");
    for (const auto& p : params_) {
        if (!p.defined()) throw std::runtime_error("optimizer: undefined parameter");
        if (!p.is_cuda()) throw std::runtime_error("optimizer: parameters must be on a CUDA device");
    }
}

void Optimizer::zero_grad(bool set_to_none) {
    for (auto& p : params_) {
        if (!p.has_grad()) continue;
        if (set_to_none) p.clear_grad();
        else             p.grad().zero_();
    }
}

Tensor& Optimizer::state(const std::string& key, const Tensor& param) {
    auto& slot = state_[param.impl()][key];
    if (!slot.defined())
        slot = Tensor::zeros(param.shape(), DType::Float32, param.device());
    return slot;
}

float Optimizer::clip_grad_norm(float max_norm) {
    autograd::NoGradGuard ng;
    Tensor total = Tensor::zeros({1}, DType::Float32,
                                 params_.empty() ? Device::cuda() : params_[0].device());
    for (auto& p : params_) {
        if (!p.has_grad()) continue;
        Tensor g = p.grad();
        kernels::sum_of_squares_kernel<<<grid_for(g.numel()), kernels::kBlockSize>>>(
            total.data<float>(), g.data<float>(), g.numel());
    }
    CUDA_CHECK_LAST();
    float norm = std::sqrt(total.item());
    if (max_norm > 0.f && norm > max_norm) {
        float scale = max_norm / (norm + 1e-6f);
        for (auto& p : params_) {
            if (!p.has_grad()) continue;
            Tensor g = p.grad();
            kernels::scale_kernel<<<grid_for(g.numel()), kernels::kBlockSize>>>(
                g.data<float>(), scale, g.numel());
        }
        CUDA_CHECK_LAST();
    }
    return norm;
}

// ---------------------------------------------------------------
// SGD
// ---------------------------------------------------------------
SGD::SGD(std::vector<Tensor> params, float lr, float momentum,
         float weight_decay, bool nesterov, float dampening)
    : Optimizer(std::move(params), lr), momentum_(momentum),
      weight_decay_(weight_decay), dampening_(dampening), nesterov_(nesterov) {
    if (nesterov && (momentum <= 0.f || dampening != 0.f))
        throw std::runtime_error("SGD: Nesterov momentum requires momentum > 0 and dampening == 0");
}

void SGD::step() {
    autograd::NoGradGuard ng;
    bool first = (step_count_ == 0);
    for (auto& p : params_) {
        if (!p.has_grad()) continue;
        Tensor g = p.grad();
        Tensor buf = momentum_ != 0.f ? state("momentum", p) : Tensor();
        int64_t n = p.numel();
        kernels::sgd_step_kernel<<<grid_for(n), kernels::kBlockSize>>>(
            p.data<float>(), g.data<float>(),
            momentum_ != 0.f ? buf.data<float>() : nullptr,
            lr_, momentum_, dampening_, weight_decay_, nesterov_, first, n);
    }
    CUDA_CHECK_LAST();
    ++step_count_;
}

// ---------------------------------------------------------------
// Adam / AdamW
// ---------------------------------------------------------------
Adam::Adam(std::vector<Tensor> params, float lr, float beta1, float beta2,
           float eps, float weight_decay, bool amsgrad, bool decoupled)
    : Optimizer(std::move(params), lr), beta1_(beta1), beta2_(beta2), eps_(eps),
      weight_decay_(weight_decay), amsgrad_(amsgrad), decoupled_(decoupled) {
    if (beta1 < 0.f || beta1 >= 1.f || beta2 < 0.f || beta2 >= 1.f)
        throw std::runtime_error("Adam: betas must lie in [0, 1)");
}

void Adam::step() {
    autograd::NoGradGuard ng;
    ++step_count_;
    float bc1 = 1.f - std::pow(beta1_, static_cast<float>(step_count_));
    float bc2 = 1.f - std::pow(beta2_, static_cast<float>(step_count_));

    for (auto& p : params_) {
        if (!p.has_grad()) continue;
        Tensor g  = p.grad();
        Tensor m  = state("exp_avg", p);
        Tensor v  = state("exp_avg_sq", p);
        Tensor vm = amsgrad_ ? state("max_exp_avg_sq", p) : Tensor();
        int64_t n = p.numel();
        kernels::adam_step_kernel<<<grid_for(n), kernels::kBlockSize>>>(
            p.data<float>(), g.data<float>(), m.data<float>(), v.data<float>(),
            lr_, beta1_, beta2_, eps_, weight_decay_, decoupled_, bc1, bc2,
            amsgrad_, amsgrad_ ? vm.data<float>() : nullptr, n);
    }
    CUDA_CHECK_LAST();
}

// ---------------------------------------------------------------
// RMSprop
// ---------------------------------------------------------------
RMSprop::RMSprop(std::vector<Tensor> params, float lr, float alpha, float eps, float weight_decay)
    : Optimizer(std::move(params), lr), alpha_(alpha), eps_(eps), weight_decay_(weight_decay) {}

void RMSprop::step() {
    autograd::NoGradGuard ng;
    for (auto& p : params_) {
        if (!p.has_grad()) continue;
        Tensor g = p.grad();
        Tensor s = state("square_avg", p);
        int64_t n = p.numel();
        kernels::rmsprop_step_kernel<<<grid_for(n), kernels::kBlockSize>>>(
            p.data<float>(), g.data<float>(), s.data<float>(),
            lr_, alpha_, eps_, weight_decay_, n);
    }
    CUDA_CHECK_LAST();
    ++step_count_;
}

} // namespace optim
} // namespace nn
} // namespace novatorch
