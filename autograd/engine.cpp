#include "engine.h"
#include "node.h"
#include <queue>
#include <unordered_map>
#include <stdexcept>
#include <iostream>

namespace titancore {
namespace autograd {

uint64_t AutogradNode::next_seq_nr_ = 0;

// ---------------------------------------------------------------
// AccumulateGrad::apply
// ---------------------------------------------------------------
std::vector<Tensor> AccumulateGrad::apply(std::vector<Tensor>&& grads) {
    if (!grads[0].defined()) return {};
    if (!variable_.defined()) return {};

    // Thread-safe gradient accumulation
    if (!variable_.has_grad()) {
        // Create grad tensor
        auto g = Tensor::zeros(variable_.shape(), variable_.dtype(), variable_.device());
        variable_.impl()->grad = new Tensor(g);
    }
    *variable_.impl()->grad += grads[0];
    return {};
}

// ---------------------------------------------------------------
// Graph execution engine (reverse-mode AD)
// Implements topological sort + backward traversal
// ---------------------------------------------------------------
Engine& Engine::instance() {
    static Engine e;
    return e;
}

void Engine::run_backward(
    Tensor root,
    const Tensor& grad_root,
    bool retain_graph,
    bool create_graph)
{
    if (!root.grad_fn()) {
        // Leaf tensor - just accumulate if requires grad
        if (root.requires_grad()) {
            Tensor g = grad_root.defined() ? grad_root
                     : Tensor::ones(root.shape(), root.dtype(), root.device());
            if (!root.has_grad()) {
                root.impl()->grad = new Tensor(
                    Tensor::zeros(root.shape(), root.dtype(), root.device()));
            }
            *root.impl()->grad += g;
        }
        return;
    }

    // Initial gradient
    Tensor init_grad = grad_root.defined()
        ? grad_root
        : Tensor::ones(root.shape(), root.dtype(), root.device());

    // Topological sort via BFS to count reference counts
    std::unordered_map<AutogradNode*, int> ref_counts;
    std::queue<AutogradNode*> topo_queue;

    auto count_refs = [&](AutogradNode* node) {
        std::queue<AutogradNode*> bfs;
        bfs.push(node);
        while (!bfs.empty()) {
            auto* n = bfs.front(); bfs.pop();
            for (auto& edge : n->next_edges()) {
                if (!edge.is_valid()) continue;
                ref_counts[edge.function.get()]++;
                if (ref_counts[edge.function.get()] == 1)
                    bfs.push(edge.function.get());
            }
        }
    };
    count_refs(root.grad_fn().get());

    // gradient accumulator per node
    std::unordered_map<AutogradNode*, std::vector<Tensor>> grad_map;
    grad_map[root.grad_fn().get()].resize(root.grad_fn()->num_inputs());
    grad_map[root.grad_fn().get()][root.impl()->output_nr] = init_grad;

    // Execution queue (highest sequence_nr first = reverse topological)
    auto cmp = [](AutogradNode* a, AutogradNode* b) {
        return a->sequence_nr() < b->sequence_nr();
    };
    std::priority_queue<AutogradNode*, std::vector<AutogradNode*>, decltype(cmp)> exec_queue(cmp);
    exec_queue.push(root.grad_fn().get());

    // Map to keep shared_ptr alive during traversal
    std::unordered_map<AutogradNode*, NodePtr> node_refs;
    std::queue<AutogradNode*> keeper_bfs;
    keeper_bfs.push(root.grad_fn().get());
    node_refs[root.grad_fn().get()] = root.grad_fn();
    while (!keeper_bfs.empty()) {
        auto* n = keeper_bfs.front(); keeper_bfs.pop();
        for (auto& edge : n->next_edges()) {
            if (!edge.is_valid()) continue;
            if (!node_refs.count(edge.function.get())) {
                node_refs[edge.function.get()] = edge.function;
                keeper_bfs.push(edge.function.get());
            }
        }
    }

    std::unordered_map<AutogradNode*, bool> executed;

    while (!exec_queue.empty()) {
        auto* node = exec_queue.top(); exec_queue.pop();
        if (executed[node]) continue;
        executed[node] = true;

        // Gather input grads
        auto& inputs = grad_map[node];
        if (inputs.empty()) inputs.resize(node->num_inputs());

        // Zero-fill missing grads
        for (auto& g : inputs)
            if (!g.defined())
                g = Tensor::zeros({1}, DType::Float32,
                                   Device::cuda(0));

        // Execute backward
        auto output_grads = node->apply(std::move(inputs));

        // Distribute output grads to next nodes
        for (int i = 0; i < (int)node->next_edges().size(); ++i) {
            auto& edge = node->next_edges()[i];
            if (!edge.is_valid()) continue;
            Tensor g = (i < (int)output_grads.size()) ? output_grads[i] : Tensor();

            auto* next = edge.function.get();
            if (grad_map.find(next) == grad_map.end())
                grad_map[next].resize(next->num_inputs());

            auto& ng = grad_map[next][edge.input_nr];
            if (!ng.defined()) ng = g;
            else if (g.defined()) ng += g;

            if (--ref_counts[next] == 0)
                exec_queue.push(next);
        }

        if (!retain_graph) {
            // Clear saved tensors
            inputs.clear();
        }
    }
}

} // namespace autograd
} // namespace titancore
