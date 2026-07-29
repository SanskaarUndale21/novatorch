#pragma once
#include <vector>
#include <map>
#include <memory>
#include <string>
#include <functional>
#include <stdexcept>
#include "../core/tensor.h"
#include "../core/ops.h"

namespace novatorch {
namespace nn {

class Module;
using ModulePtr = std::shared_ptr<Module>;

// ---------------------------------------------------------------
// A trainable parameter: a tensor with requires_grad set
// ---------------------------------------------------------------
class Parameter {
public:
    Parameter() = default;
    explicit Parameter(Tensor data) : tensor_(std::move(data)) { tensor_.set_requires_grad(true); }

    Tensor&       tensor()       { return tensor_; }
    const Tensor& tensor() const { return tensor_; }

    operator Tensor&()             { return tensor_; }
    operator const Tensor&() const { return tensor_; }

    Tensor grad()      const { return tensor_.grad(); }
    bool   has_grad()  const { return tensor_.has_grad(); }
    void   zero_grad(bool set_to_none = true) {
        if (!tensor_.has_grad()) return;
        if (set_to_none) tensor_.clear_grad();
        else             tensor_.grad().zero_();
    }

private:
    Tensor tensor_;
};

// ---------------------------------------------------------------
// Base class for all layers (mirrors torch.nn.Module)
// ---------------------------------------------------------------
class Module : public std::enable_shared_from_this<Module> {
public:
    Module()          = default;
    virtual ~Module() = default;

    virtual Tensor forward(const Tensor& input) {
        throw std::runtime_error("forward(input) is not implemented for " + name());
    }
    virtual Tensor forward(const Tensor& a, const Tensor& b) {
        throw std::runtime_error("forward(a, b) is not implemented for " + name());
    }

    Tensor operator()(const Tensor& input) { return forward(input); }
    Tensor operator()(const Tensor& a, const Tensor& b) { return forward(a, b); }

    virtual std::string name() const { return "Module"; }

    // ---- registration ----
    Parameter& register_parameter(const std::string& n, Parameter p) {
        params_[n] = std::move(p);
        order_.push_back(n);
        return params_[n];
    }
    Parameter& register_parameter(const std::string& n, Tensor t) {
        return register_parameter(n, Parameter(std::move(t)));
    }
    // Non-trainable state that still moves with the module (running stats, ...)
    Tensor& register_buffer(const std::string& n, Tensor t) {
        buffers_[n] = std::move(t);
        return buffers_[n];
    }
    template<typename T>
    std::shared_ptr<T> register_module(const std::string& n, std::shared_ptr<T> mod) {
        children_[n] = mod;
        child_order_.push_back(n);
        return mod;
    }

    Tensor& buffer(const std::string& n) {
        auto it = buffers_.find(n);
        if (it == buffers_.end()) throw std::runtime_error("no buffer named " + n);
        return it->second;
    }
    bool has_buffer(const std::string& n) const { return buffers_.count(n) > 0; }

    Parameter& parameter(const std::string& n) {
        auto it = params_.find(n);
        if (it == params_.end()) throw std::runtime_error("no parameter named " + n);
        return it->second;
    }
    bool has_parameter(const std::string& n) const { return params_.count(n) > 0; }

    // ---- traversal ----
    std::vector<std::reference_wrapper<Tensor>> parameters(bool recurse = true) {
        std::vector<std::reference_wrapper<Tensor>> out;
        for (auto& [k, p] : params_) out.push_back(std::ref(p.tensor()));
        if (recurse)
            for (auto& [k, c] : children_) {
                auto sub = c->parameters(true);
                out.insert(out.end(), sub.begin(), sub.end());
            }
        return out;
    }

    std::vector<std::pair<std::string, std::reference_wrapper<Tensor>>>
    named_parameters(bool recurse = true, const std::string& prefix = "") {
        std::vector<std::pair<std::string, std::reference_wrapper<Tensor>>> out;
        for (auto& [k, p] : params_) out.emplace_back(prefix + k, std::ref(p.tensor()));
        if (recurse)
            for (auto& [k, c] : children_) {
                auto sub = c->named_parameters(true, prefix + k + ".");
                out.insert(out.end(), sub.begin(), sub.end());
            }
        return out;
    }

    std::vector<std::pair<std::string, ModulePtr>> named_children() const {
        std::vector<std::pair<std::string, ModulePtr>> out;
        for (auto& [k, c] : children_) out.emplace_back(k, c);
        return out;
    }

    void apply(const std::function<void(Module&)>& fn) {
        fn(*this);
        for (auto& [k, c] : children_) c->apply(fn);
    }

    // ---- training state ----
    void zero_grad(bool set_to_none = true) {
        for (auto& [k, p] : params_) p.zero_grad(set_to_none);
        for (auto& [k, c] : children_) c->zero_grad(set_to_none);
    }

    void train(bool mode = true) {
        training_ = mode;
        for (auto& [k, c] : children_) c->train(mode);
    }
    void eval() { train(false); }
    bool is_training() const { return training_; }

    // ---- device / dtype ----
    virtual void to(Device dev) {
        for (auto& [k, p] : params_) {
            if (!p.tensor().defined() || p.tensor().device() == dev) continue;
            Tensor moved = p.tensor().to(dev);
            moved.set_requires_grad(true);
            p.tensor() = moved;
        }
        for (auto& [k, b] : buffers_)
            if (b.defined() && b.device() != dev) b = b.to(dev);
        for (auto& [k, c] : children_) c->to(dev);
    }
    void cuda(int idx = 0) { to(Device::cuda(idx)); }
    void cpu()             { to(Device::cpu()); }

    int64_t num_parameters() const {
        int64_t n = 0;
        for (auto& [k, p] : params_) n += p.tensor().numel();
        for (auto& [k, c] : children_) n += c->num_parameters();
        return n;
    }

    // ---- state dict (parameters and buffers, flattened by name) ----
    std::map<std::string, Tensor> state_dict(const std::string& prefix = "") const {
        std::map<std::string, Tensor> sd;
        for (auto& [k, p] : params_)  sd[prefix + k] = p.tensor();
        for (auto& [k, b] : buffers_) sd[prefix + k] = b;
        for (auto& [k, c] : children_) {
            auto sub = c->state_dict(prefix + k + ".");
            sd.insert(sub.begin(), sub.end());
        }
        return sd;
    }

    void load_state_dict(const std::map<std::string, Tensor>& sd,
                         const std::string& prefix = "", bool strict = true) {
        for (auto& [k, p] : params_) {
            auto it = sd.find(prefix + k);
            if (it == sd.end()) {
                if (strict) throw std::runtime_error("missing key in state dict: " + prefix + k);
                continue;
            }
            if (it->second.numel() != p.tensor().numel())
                throw std::runtime_error("size mismatch for " + prefix + k);
            p.tensor().copy_(it->second);
        }
        for (auto& [k, b] : buffers_) {
            auto it = sd.find(prefix + k);
            if (it != sd.end()) b.copy_(it->second);
        }
        for (auto& [k, c] : children_) c->load_state_dict(sd, prefix + k + ".", strict);
    }

    template<typename T = Module>
    std::shared_ptr<T> get_submodule(const std::string& n) {
        auto it = children_.find(n);
        if (it == children_.end()) throw std::runtime_error("no submodule named " + n);
        return std::dynamic_pointer_cast<T>(it->second);
    }

protected:
    std::map<std::string, Parameter> params_;
    std::map<std::string, Tensor>    buffers_;
    std::map<std::string, ModulePtr> children_;
    std::vector<std::string>         order_;
    std::vector<std::string>         child_order_;
    bool training_ = true;
};

// ---------------------------------------------------------------
// Sequential container
// ---------------------------------------------------------------
class Sequential : public Module {
public:
    Sequential() = default;
    explicit Sequential(const std::vector<ModulePtr>& mods) {
        for (const auto& m : mods) add(m);
    }

    Sequential& add(ModulePtr mod) {
        std::string key = std::to_string(sequence_.size());
        children_[key] = mod;
        sequence_.push_back(std::move(mod));
        return *this;
    }

    Tensor forward(const Tensor& input) override {
        Tensor x = input;
        for (auto& m : sequence_) x = m->forward(x);
        return x;
    }

    std::string name() const override { return "Sequential"; }
    size_t  size() const { return sequence_.size(); }
    Module& operator[](int idx) { return *sequence_.at(idx); }
    ModulePtr at(int idx) const { return sequence_.at(idx); }

private:
    std::vector<ModulePtr> sequence_;
};

// ---------------------------------------------------------------
// ModuleList: holds children without defining a forward pass
// ---------------------------------------------------------------
class ModuleList : public Module {
public:
    ModuleList() = default;

    void append(ModulePtr mod) {
        children_[std::to_string(modules_.size())] = mod;
        modules_.push_back(std::move(mod));
    }
    Module&   operator[](int idx) { return *modules_.at(idx); }
    ModulePtr at(int idx) const   { return modules_.at(idx); }
    size_t    size() const        { return modules_.size(); }
    std::string name() const override { return "ModuleList"; }

private:
    std::vector<ModulePtr> modules_;
};

// ---------------------------------------------------------------
// Weight initialization helpers
// ---------------------------------------------------------------
namespace init {

inline void uniform_(Tensor& t, float lo, float hi) { t.uniform_(lo, hi); }
inline void normal_(Tensor& t, float mean, float std) { t.normal_(mean, std); }
inline void zeros_(Tensor& t) { t.zero_(); }
inline void ones_(Tensor& t)  { t.fill_(1.f); }

// fan_in / fan_out for a weight of shape [out, in, ...]
inline void compute_fans(const Shape& shape, int64_t& fan_in, int64_t& fan_out) {
    int64_t receptive = 1;
    for (size_t i = 2; i < shape.size(); ++i) receptive *= shape[i];
    if (shape.size() == 1) { fan_in = fan_out = shape[0]; return; }
    fan_out = shape[0] * receptive;
    fan_in  = shape[1] * receptive;
}

inline void kaiming_uniform_(Tensor& t, float a = 2.236067977f) {
    int64_t fan_in, fan_out;
    compute_fans(t.shape(), fan_in, fan_out);
    float gain  = std::sqrt(2.f / (1.f + a * a));
    float bound = gain * std::sqrt(3.f / static_cast<float>(std::max<int64_t>(fan_in, 1)));
    t.uniform_(-bound, bound);
}

inline void xavier_uniform_(Tensor& t, float gain = 1.f) {
    int64_t fan_in, fan_out;
    compute_fans(t.shape(), fan_in, fan_out);
    float bound = gain * std::sqrt(6.f / static_cast<float>(std::max<int64_t>(fan_in + fan_out, 1)));
    t.uniform_(-bound, bound);
}

inline void xavier_normal_(Tensor& t, float gain = 1.f) {
    int64_t fan_in, fan_out;
    compute_fans(t.shape(), fan_in, fan_out);
    float std = gain * std::sqrt(2.f / static_cast<float>(std::max<int64_t>(fan_in + fan_out, 1)));
    t.normal_(0.f, std);
}

} // namespace init
} // namespace nn
} // namespace novatorch
