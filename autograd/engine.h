#pragma once
#include "../core/tensor.h"
#include "node.h"

namespace novatorch {
namespace autograd {

class Engine {
public:
    static Engine& instance();

    void run_backward(
        Tensor root,
        const Tensor& grad_root = Tensor(),
        bool retain_graph       = false,
        bool create_graph       = false);
};

} // namespace autograd
} // namespace novatorch
