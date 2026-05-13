#pragma once
#include <vector>
#include <memory>
#include <functional>
#include <string>
#include "../core/tensor.h"

namespace novatorch {
namespace autograd {

// Forward declarations
class AutogradNode;
using NodePtr = std::shared_ptr<AutogradNode>;

// Saved tensor for backward pass
struct SavedTensor {
    Tensor t;
    SavedTensor() = default;
    explicit SavedTensor(const Tensor& t_) : t(t_.detach()) {}
};

// Edge in the computational graph
struct Edge {
    NodePtr   function;
    int       input_nr;   // which input of function this edge feeds into
    Edge() : input_nr(0) {}
    Edge(NodePtr fn, int nr) : function(std::move(fn)), input_nr(nr) {}
    bool is_valid() const { return function != nullptr; }
};

// Base class for all autograd functions
class AutogradNode : public std::enable_shared_from_this<AutogradNode> {
public:
    explicit AutogradNode(std::string name = "Unknown")
        : name_(std::move(name)), sequence_nr_(next_seq_nr_++) {}

    virtual ~AutogradNode() = default;

    // Apply: takes gradients w.r.t. outputs, returns gradients w.r.t. inputs
    virtual std::vector<Tensor> apply(std::vector<Tensor>&& grads) = 0;

    // Edges to inputs (next nodes in backward graph)
    std::vector<Edge>& next_edges()       { return next_edges_; }
    const std::vector<Edge>& next_edges() const { return next_edges_; }

    void add_next_edge(Edge e) { next_edges_.push_back(std::move(e)); }
    void set_next_edges(std::vector<Edge> edges) { next_edges_ = std::move(edges); }

    int  num_inputs()  const { return num_inputs_; }
    int  num_outputs() const { return static_cast<int>(next_edges_.size()); }
    void set_num_inputs(int n) { num_inputs_ = n; }

    uint64_t    sequence_nr() const { return sequence_nr_; }
    std::string name()        const { return name_; }

    // Gradient accumulator reference count
    int& ref_count() { return ref_count_; }

protected:
    std::string       name_;
    uint64_t          sequence_nr_;
    int               num_inputs_  = 0;
    int               ref_count_   = 0;
    std::vector<Edge> next_edges_;

    static uint64_t next_seq_nr_;
};

// Leaf accumulator: collects gradients for leaf tensors
class AccumulateGrad : public AutogradNode {
public:
    explicit AccumulateGrad(Tensor& var)
        : AutogradNode("AccumulateGrad"), variable_(var) {}

    std::vector<Tensor> apply(std::vector<Tensor>&& grads) override;

private:
    Tensor& variable_;
};

// Helper to build edges from input tensors
inline std::vector<Edge> collect_next_edges(const std::vector<Tensor>& inputs) {
    std::vector<Edge> edges;
    for (int i = 0; i < (int)inputs.size(); ++i) {
        const auto& inp = inputs[i];
        if (!inp.defined()) {
            edges.emplace_back(nullptr, 0);
            continue;
        }
        if (inp.grad_fn()) {
            edges.emplace_back(inp.grad_fn(), inp.impl()->output_nr);
        } else if (inp.requires_grad()) {
            // Leaf tensor - create accumulate grad node
            // (Would need a registry of leaf nodes in production)
            edges.emplace_back(nullptr, 0);
        } else {
            edges.emplace_back(nullptr, 0);
        }
    }
    return edges;
}

// Check if any input requires grad
inline bool any_requires_grad(const std::vector<Tensor>& inputs) {
    for (auto& t : inputs)
        if (t.defined() && t.requires_grad()) return true;
    return false;
}

} // namespace autograd
} // namespace novatorch
