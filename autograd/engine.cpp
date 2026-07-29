#include "engine.h"
#include "node.h"

#include <queue>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <stdexcept>
#include <algorithm>

namespace novatorch {
namespace autograd {

uint64_t AutogradNode::next_seq_nr_ = 0;

// ---------------------------------------------------------------
// Leaf gradient accumulation
// ---------------------------------------------------------------
std::vector<Tensor> AccumulateGrad::apply(std::vector<Tensor>&& grads) {
    if (grads.empty() || !grads[0].defined()) return {};
    if (!variable_) return {};

    NoGradGuard no_grad;
    Tensor incoming = grads[0];
    Tensor var(variable_);

    if (incoming.shape() != var.shape()) {
        if (incoming.numel() == var.numel()) incoming = incoming.reshape(var.shape());
        else throw std::runtime_error(
            "AccumulateGrad: gradient shape " + shape_to_string(incoming.shape()) +
            " does not match parameter shape " + shape_to_string(var.shape()));
    }

    if (!variable_->grad) {
        variable_->grad = std::make_shared<Tensor>(incoming.clone().detach());
    } else {
        variable_->grad->add_(incoming);
    }
    return {};
}

// ---------------------------------------------------------------
// Graph wiring helpers
// ---------------------------------------------------------------
NodePtr gradient_accumulator(const Tensor& t) {
    auto impl = t.impl_ptr();
    if (auto existing = impl->grad_accumulator.lock()) return existing;
    auto node = std::make_shared<AccumulateGrad>(impl);
    node->set_num_outputs(1);
    impl->grad_accumulator = node;
    return node;
}

Edge gradient_edge(const Tensor& t) {
    if (!t.defined()) return Edge();
    if (t.grad_fn())      return Edge(t.grad_fn(), t.impl()->output_nr);
    if (t.requires_grad()) return Edge(gradient_accumulator(t), 0);
    return Edge();
}

std::vector<Edge> collect_next_edges(const std::vector<Tensor>& inputs) {
    std::vector<Edge> edges;
    edges.reserve(inputs.size());
    for (const auto& t : inputs) edges.push_back(gradient_edge(t));
    return edges;
}

Tensor& attach_grad_fn(Tensor& output, const NodePtr& node,
                       const std::vector<Tensor>& inputs) {
    node->set_next_edges(collect_next_edges(inputs));
    output.impl()->grad_fn      = node;
    output.impl()->output_nr    = 0;
    output.impl()->requires_grad = true;
    return output;
}

// ---------------------------------------------------------------
// Engine
// ---------------------------------------------------------------
Engine& Engine::instance() {
    static Engine e;
    return e;
}

void Engine::run_backward(const Tensor& root, const Tensor& grad_root, bool retain_graph) {
    execute(root, grad_root, retain_graph, nullptr, nullptr);
}

std::vector<Tensor> Engine::grad(const Tensor& root, const std::vector<Tensor>& inputs,
                                 const Tensor& grad_root, bool retain_graph) {
    std::vector<Tensor> out(inputs.size());
    execute(root, grad_root, retain_graph, &inputs, &out);
    return out;
}

void Engine::execute(const Tensor& root, const Tensor& grad_root, bool retain_graph,
                     const std::vector<Tensor>* capture_inputs,
                     std::vector<Tensor>* captured_grads) {
    if (!root.defined())
        throw std::runtime_error("backward() called on an undefined tensor");

    NoGradGuard no_grad;   // the backward pass itself is not recorded

    Tensor seed = grad_root;
    if (!seed.defined()) {
        if (root.numel() != 1)
            throw std::runtime_error(
                "backward() on a non-scalar tensor requires an explicit gradient "
                "(shape " + shape_to_string(root.shape()) + ")");
        seed = Tensor::ones(root.shape(), root.dtype(), root.device());
    }

    // Leaf root: nothing to traverse
    if (!root.grad_fn()) {
        if (root.requires_grad()) {
            if (capture_inputs) {
                for (size_t i = 0; i < capture_inputs->size(); ++i)
                    if ((*capture_inputs)[i].impl() == root.impl())
                        (*captured_grads)[i] = seed.clone();
            } else {
                AccumulateGrad acc(root.impl_ptr());
                acc.apply({seed});
            }
        }
        return;
    }

    // Capture targets: (node, output slot) -> index into captured_grads
    std::unordered_map<AutogradNode*, std::unordered_map<int, size_t>> capture_map;
    if (capture_inputs) {
        for (size_t i = 0; i < capture_inputs->size(); ++i) {
            Edge e = gradient_edge((*capture_inputs)[i]);
            if (!e.is_valid())
                throw std::runtime_error("grad(): input does not require gradients");
            capture_map[e.function.get()][e.input_nr] = i;
        }
    }

    AutogradNode* root_node = root.grad_fn().get();

    // Keep every reachable node alive and count in-edges (dependencies)
    std::unordered_map<AutogradNode*, NodePtr> alive;
    std::unordered_map<AutogradNode*, int>     deps;
    {
        std::queue<AutogradNode*> bfs;
        alive[root_node] = root.grad_fn();
        bfs.push(root_node);
        while (!bfs.empty()) {
            AutogradNode* n = bfs.front(); bfs.pop();
            for (const auto& edge : n->next_edges()) {
                if (!edge.is_valid()) continue;
                AutogradNode* next = edge.function.get();
                deps[next] += 1;
                if (alive.find(next) == alive.end()) {
                    alive[next] = edge.function;
                    bfs.push(next);
                }
            }
        }
    }

    // Pending gradients per node output slot
    std::unordered_map<AutogradNode*, std::vector<Tensor>> buffers;
    auto buffer_for = [&](AutogradNode* n) -> std::vector<Tensor>& {
        auto it = buffers.find(n);
        if (it == buffers.end())
            it = buffers.emplace(n, std::vector<Tensor>(std::max(1, n->num_outputs()))).first;
        return it->second;
    };

    buffer_for(root_node)[root.impl()->output_nr] = seed;

    // Highest sequence number first keeps execution in reverse topological order
    auto cmp = [](AutogradNode* a, AutogradNode* b) { return a->sequence_nr() < b->sequence_nr(); };
    std::priority_queue<AutogradNode*, std::vector<AutogradNode*>, decltype(cmp)> ready(cmp);
    ready.push(root_node);

    std::unordered_set<AutogradNode*> done;

    while (!ready.empty()) {
        AutogradNode* node = ready.top(); ready.pop();
        if (done.count(node)) continue;
        done.insert(node);

        std::vector<Tensor> grad_outputs = std::move(buffer_for(node));
        buffers.erase(node);

        // No gradient ever reached this node: propagate nothing, but keep the
        // dependency counts consistent so downstream nodes still run.
        bool has_grad = false;
        for (const auto& g : grad_outputs) if (g.defined()) { has_grad = true; break; }
        if (!has_grad) {
            for (const auto& edge : node->next_edges())
                if (edge.is_valid() && --deps[edge.function.get()] == 0)
                    ready.push(edge.function.get());
            if (!retain_graph) node->release_saved();
            continue;
        }

        std::vector<Tensor> grad_inputs = node->apply(std::move(grad_outputs));

        const auto& edges = node->next_edges();
        for (size_t i = 0; i < edges.size(); ++i) {
            const Edge& edge = edges[i];
            if (!edge.is_valid()) continue;
            AutogradNode* next = edge.function.get();

            Tensor g = (i < grad_inputs.size()) ? grad_inputs[i] : Tensor();
            if (g.defined()) {
                auto cap = capture_map.find(next);
                bool captured = false;
                if (cap != capture_map.end()) {
                    auto slot = cap->second.find(edge.input_nr);
                    if (slot != cap->second.end()) {
                        Tensor& dst = (*captured_grads)[slot->second];
                        dst = dst.defined() ? dst.add(g) : g.clone();
                        captured = true;
                    }
                }
                // Capturing an AccumulateGrad target replaces normal accumulation
                if (!(captured && dynamic_cast<AccumulateGrad*>(next))) {
                    auto& buf = buffer_for(next);
                    Tensor& slot = buf[edge.input_nr];
                    slot = slot.defined() ? slot.add(g) : g;
                }
            }

            if (--deps[next] == 0) ready.push(next);
        }

        if (!retain_graph) node->release_saved();
    }
}

} // namespace autograd
} // namespace novatorch
