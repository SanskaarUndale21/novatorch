#pragma once
#include <vector>
#include "../core/tensor.h"
#include "node.h"

namespace novatorch {
namespace autograd {

// Reverse-mode execution engine: topological order over the graph built
// during the forward pass.
class Engine {
public:
    static Engine& instance();

    // Accumulates gradients into the .grad of every reachable leaf tensor.
    void run_backward(const Tensor& root,
                      const Tensor& grad_root = Tensor(),
                      bool retain_graph = false);

    // Returns gradients w.r.t. `inputs` without touching any .grad field.
    std::vector<Tensor> grad(const Tensor& root,
                             const std::vector<Tensor>& inputs,
                             const Tensor& grad_root = Tensor(),
                             bool retain_graph = false);

private:
    void execute(const Tensor& root, const Tensor& grad_root, bool retain_graph,
                 const std::vector<Tensor>* capture_inputs,
                 std::vector<Tensor>* captured_grads);
};

} // namespace autograd
} // namespace novatorch
