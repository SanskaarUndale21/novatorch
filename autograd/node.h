#pragma once
#include <vector>
#include <memory>
#include <string>
#include <cstdint>
#include "../core/tensor.h"

namespace novatorch {
namespace autograd {

class AutogradNode;
using NodePtr = std::shared_ptr<AutogradNode>;

// ---------------------------------------------------------------
// Global gradient mode (thread-local so worker threads are independent)
// ---------------------------------------------------------------
class GradMode {
public:
    static bool is_enabled()      { return enabled_(); }
    static void set_enabled(bool v) { enabled_() = v; }
private:
    static bool& enabled_() {
        static thread_local bool value = true;
        return value;
    }
};

// RAII guard: disables graph construction inside a scope
struct NoGradGuard {
    bool prev;
    NoGradGuard() : prev(GradMode::is_enabled()) { GradMode::set_enabled(false); }
    ~NoGradGuard() { GradMode::set_enabled(prev); }
};

// Tensor saved for the backward pass (stored detached to avoid cycles)
struct SavedTensor {
    Tensor t;
    SavedTensor() = default;
    SavedTensor(const Tensor& src) : t(src.defined() ? src.detach() : Tensor()) {}
    const Tensor& get() const { return t; }
    bool defined() const { return t.defined(); }
};

// Edge to the node that produced one of this node's inputs.
// `input_nr` selects which output slot of `function` the gradient belongs to.
struct Edge {
    NodePtr function;
    int     input_nr = 0;
    Edge() = default;
    Edge(NodePtr fn, int nr) : function(std::move(fn)), input_nr(nr) {}
    bool is_valid() const { return function != nullptr; }
};

// ---------------------------------------------------------------
// Base class of every backward function
// ---------------------------------------------------------------
class AutogradNode : public std::enable_shared_from_this<AutogradNode> {
public:
    explicit AutogradNode(std::string name = "Unknown")
        : name_(std::move(name)), sequence_nr_(next_seq_nr_++) {}
    virtual ~AutogradNode() = default;

    // Takes gradients w.r.t. this node's outputs, returns gradients w.r.t. its inputs.
    // The returned vector must line up with next_edges().
    virtual std::vector<Tensor> apply(std::vector<Tensor>&& grad_outputs) = 0;

    // Frees tensors saved for backward. Called after execution unless retain_graph.
    virtual void release_saved() {}

    std::vector<Edge>&       next_edges()       { return next_edges_; }
    const std::vector<Edge>& next_edges() const { return next_edges_; }
    void set_next_edges(std::vector<Edge> edges) { next_edges_ = std::move(edges); }
    void add_next_edge(Edge e) { next_edges_.push_back(std::move(e)); }

    int  num_outputs() const { return num_outputs_; }
    void set_num_outputs(int n) { num_outputs_ = n; }

    uint64_t           sequence_nr() const { return sequence_nr_; }
    const std::string& name()        const { return name_; }

protected:
    std::string       name_;
    uint64_t          sequence_nr_;
    int               num_outputs_ = 1;
    std::vector<Edge> next_edges_;

    static uint64_t next_seq_nr_;
};

// ---------------------------------------------------------------
// Leaf accumulator: adds incoming gradients into tensor.grad
// ---------------------------------------------------------------
class AccumulateGrad : public AutogradNode {
public:
    explicit AccumulateGrad(std::shared_ptr<TensorImpl> variable)
        : AutogradNode("AccumulateGrad"), variable_(std::move(variable)) {}

    std::vector<Tensor> apply(std::vector<Tensor>&& grads) override;

    const std::shared_ptr<TensorImpl>& variable() const { return variable_; }

private:
    std::shared_ptr<TensorImpl> variable_;
};

// Returns (creating if needed) the accumulator node for a leaf tensor
NodePtr gradient_accumulator(const Tensor& t);

// Edge that gradients for `t` should flow along (invalid if t needs no grad)
Edge gradient_edge(const Tensor& t);

// Build one edge per input tensor
std::vector<Edge> collect_next_edges(const std::vector<Tensor>& inputs);

inline bool any_requires_grad(const std::vector<Tensor>& inputs) {
    if (!GradMode::is_enabled()) return false;
    for (const auto& t : inputs)
        if (t.defined() && t.requires_grad()) return true;
    return false;
}

// Attach `node` to `output` as its grad_fn and wire the edges to `inputs`.
Tensor& attach_grad_fn(Tensor& output, const NodePtr& node,
                       const std::vector<Tensor>& inputs);

} // namespace autograd
} // namespace novatorch
