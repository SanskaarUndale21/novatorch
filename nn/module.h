#pragma once
#include <vector>
#include <unordered_map>
#include <memory>
#include <string>
#include <functional>
#include <stdexcept>
#include "../core/tensor.h"

namespace novatorch {
namespace nn {

class Module;
using ModulePtr = std::shared_ptr<Module>;

// A trainable parameter (thin wrapper with requires_grad=true)
class Parameter {
public:
    Parameter() = default;
    explicit Parameter(Tensor data) : tensor_(std::move(data)) {
        tensor_.set_requires_grad(true);
    }

    Tensor&       tensor()       { return tensor_; }
    const Tensor& tensor() const { return tensor_; }

    operator Tensor&()       { return tensor_; }
    operator const Tensor&() const { return tensor_; }

    Tensor& grad()       { return *tensor_.impl()->grad; }
    bool    has_grad()   const { return tensor_.has_grad(); }
    void    zero_grad()  {
        if (tensor_.has_grad()) tensor_.impl()->grad->zero_();
    }

private:
    Tensor tensor_;
};

// Base Module class (similar to torch.nn.Module)
class Module : public std::enable_shared_from_this<Module> {
public:
    Module()          = default;
    virtual ~Module() = default;

    // Forward pass - must be overridden
    virtual Tensor forward(const Tensor& input) {
        throw std::runtime_error("forward() not implemented for " + name());
    }
    virtual Tensor forward(const Tensor& input, const Tensor& other) {
        throw std::runtime_error("forward(2) not implemented for " + name());
    }

    // Callable syntax
    Tensor operator()(const Tensor& input) { return forward(input); }
    Tensor operator()(const Tensor& a, const Tensor& b) { return forward(a, b); }

    // Module name
    virtual std::string name() const { return "Module"; }

    // Register a parameter
    Parameter& register_parameter(const std::string& n, Parameter p) {
        params_[n] = std::move(p);
        return params_[n];
    }
    Parameter& register_parameter(const std::string& n, Tensor t) {
        return register_parameter(n, Parameter(std::move(t)));
    }

    // Register a sub-module
    Module& register_module(const std::string& n, ModulePtr mod) {
        children_[n] = std::move(mod);
        return *this;
    }
    template<typename T>
    std::shared_ptr<T> register_module(const std::string& n, std::shared_ptr<T> mod) {
        children_[n] = mod;
        return mod;
    }

    // Collect all parameters (recursive)
    std::vector<std::reference_wrapper<Tensor>> parameters(bool recurse = true) {
        std::vector<std::reference_wrapper<Tensor>> result;
        for (auto& [k, p] : params_)
            result.push_back(std::ref(p.tensor()));
        if (recurse) {
            for (auto& [k, child] : children_) {
                auto child_params = child->parameters(true);
                result.insert(result.end(), child_params.begin(), child_params.end());
            }
        }
        return result;
    }

    // Named parameters
    std::vector<std::pair<std::string, std::reference_wrapper<Tensor>>>
    named_parameters(bool recurse = true, const std::string& prefix = "") {
        std::vector<std::pair<std::string, std::reference_wrapper<Tensor>>> result;
        for (auto& [k, p] : params_)
            result.emplace_back(prefix + k, std::ref(p.tensor()));
        if (recurse) {
            for (auto& [k, child] : children_) {
                auto sub = child->named_parameters(true, prefix + k + ".");
                result.insert(result.end(), sub.begin(), sub.end());
            }
        }
        return result;
    }

    // Zero all gradients
    void zero_grad() {
        for (auto& [k, p] : params_) p.zero_grad();
        for (auto& [k, c] : children_) c->zero_grad();
    }

    // Train / eval mode
    void train(bool mode = true) {
        training_ = mode;
        for (auto& [k, c] : children_) c->train(mode);
    }
    void eval() { train(false); }
    bool is_training() const { return training_; }

    // Move to device
    virtual void to(Device dev) {
        for (auto& [k, p] : params_)
            p.tensor() = p.tensor().to(dev);
        for (auto& [k, c] : children_) c->to(dev);
    }
    void cuda(int idx = 0) { to(Device::cuda(idx)); }
    void cpu()              { to(Device::cpu()); }

    // To dtype
    virtual void to(DType dt) {
        for (auto& [k, p] : params_)
            p.tensor() = p.tensor().to(dt);
        for (auto& [k, c] : children_) c->to(dt);
    }

    // Parameter count
    int64_t num_parameters() const {
        int64_t n = 0;
        for (auto& [k, p] : params_) n += p.tensor().numel();
        for (auto& [k, c] : children_) n += c->num_parameters();
        return n;
    }

    // State dict (for serialization)
    std::unordered_map<std::string, Tensor> state_dict(const std::string& prefix = "") const {
        std::unordered_map<std::string, Tensor> sd;
        for (auto& [k, p] : params_)
            sd[prefix + k] = p.tensor();
        for (auto& [k, c] : children_) {
            auto sub = c->state_dict(prefix + k + ".");
            sd.insert(sub.begin(), sub.end());
        }
        return sd;
    }

    void load_state_dict(const std::unordered_map<std::string, Tensor>& sd,
                         const std::string& prefix = "") {
        for (auto& [k, p] : params_) {
            auto it = sd.find(prefix + k);
            if (it != sd.end()) p.tensor().copy_(it->second);
        }
        for (auto& [k, c] : children_)
            c->load_state_dict(sd, prefix + k + ".");
    }

    // Get child module
    template<typename T = Module>
    std::shared_ptr<T> get_submodule(const std::string& n) {
        auto it = children_.find(n);
        if (it == children_.end()) throw std::runtime_error("Module " + n + " not found");
        return std::dynamic_pointer_cast<T>(it->second);
    }

protected:
    std::unordered_map<std::string, Parameter> params_;
    std::unordered_map<std::string, ModulePtr>  children_;
    bool training_ = true;
};

// ---------------------------------------------------------------
// Sequential container
// ---------------------------------------------------------------
class Sequential : public Module {
public:
    Sequential() = default;

    template<typename... Modules>
    explicit Sequential(Modules&&... modules) {
        add_modules(std::forward<Modules>(modules)...);
    }

    Sequential& add(ModulePtr mod) {
        int idx = static_cast<int>(sequence_.size());
        children_[std::to_string(idx)] = mod;
        sequence_.push_back(mod);
        return *this;
    }

    Tensor forward(const Tensor& input) override {
        Tensor x = input;
        for (auto& m : sequence_) x = m->forward(x);
        return x;
    }

    std::string name() const override { return "Sequential"; }
    size_t size() const { return sequence_.size(); }

    Module& operator[](int idx) { return *sequence_.at(idx); }

private:
    template<typename First, typename... Rest>
    void add_modules(First&& first, Rest&&... rest) {
        add(std::make_shared<First>(std::forward<First>(first)));
        if constexpr (sizeof...(rest) > 0)
            add_modules(std::forward<Rest>(rest)...);
    }

    std::vector<ModulePtr> sequence_;
};

// ---------------------------------------------------------------
// ModuleList
// ---------------------------------------------------------------
class ModuleList : public Module {
public:
    ModuleList() = default;

    void append(ModulePtr mod) {
        int idx = static_cast<int>(modules_.size());
        children_[std::to_string(idx)] = mod;
        modules_.push_back(std::move(mod));
    }

    Module& operator[](int idx) { return *modules_.at(idx); }
    size_t  size() const { return modules_.size(); }

    std::string name() const override { return "ModuleList"; }

private:
    std::vector<ModulePtr> modules_;
};

} // namespace nn
} // namespace novatorch
