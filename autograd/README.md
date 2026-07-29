# autograd/

Reverse-mode automatic differentiation: the graph nodes, the leaf accumulators
and the execution engine.

## How the graph is built

During the forward pass every differentiable op in `core/` does this:

```cpp
Tensor out = /* forward kernel */;
if (autograd::any_requires_grad({a, b})) {
    auto node = std::make_shared<autograd::MulBackward>(a, b);
    autograd::attach_grad_fn(out, node, {a, b});
}
```

`attach_grad_fn` records one `Edge` per input. An edge points at the node that
produced that input, or at the input's `AccumulateGrad` node when the input is a
leaf that requires gradients. The output stores the node as its `grad_fn`.

Nothing is recorded when `GradMode` is off (`NoGradGuard`, or `nt.no_grad()`
from Python), so inference and optimizer updates build no graph at all.

## Files

### `node.h`
- `GradMode` / `NoGradGuard` - thread-local switch for graph construction.
- `SavedTensor` - stores a detached view of a tensor needed by a backward pass,
  so saving an activation never creates a reference cycle through `grad_fn`.
- `Edge` - `{node, input_nr}`; `input_nr` selects which output slot of the
  target node the gradient belongs to.
- `AutogradNode` - base class. `apply(grad_outputs) -> grad_inputs`, one entry
  per `next_edges()`. `sequence_nr()` gives the creation order the engine uses
  to pick a valid reverse-topological order. `release_saved()` drops saved
  tensors once the node has run (skipped when `retain_graph` is set).
- `AccumulateGrad` - the leaf node; adds incoming gradients into
  `TensorImpl::grad`. It holds a `shared_ptr<TensorImpl>` while the tensor holds
  only a `weak_ptr` back, so parameters and their accumulators never leak.
- `gradient_edge`, `collect_next_edges`, `any_requires_grad`, `attach_grad_fn`.

### `functions.h`
One class per differentiable operation, each storing the minimum needed to
compute its backward pass:

- Arithmetic: `AddBackward`, `MulBackward`, `DivBackward`, `MaximumBackward`,
  `ScalarMulBackward`, `NegBackward`, `IdentityBackward`.
- Unary math: `PowBackward`, `SqrtBackward`, `RsqrtBackward`, `ExpBackward`,
  `LogBackward`, `AbsBackward`, `ReciprocalBackward`, `ClampBackward`.
- Matrix: `MatmulBackward` (`dA = dC B^T`, `dB = A^T dC`), `BmmBackward`
  (reduces over broadcast batch dimensions).
- Shape: `ReshapeBackward`, `TransposeBackward`, `PermuteBackward`,
  `ExpandBackward`, `SliceBackward` (scatters into a zero tensor),
  `CatBackward`, `IndexSelectBackward`.
- Reductions: `SumBackward`, `MeanBackward`, `MaxMinBackward` (routes the
  gradient to the arg position saved in the forward pass).
- Activations and layers: `ReluBackward`, `GeluBackward`, `SiluBackward`,
  `LeakyReluBackward`, `SigmoidBackward`, `TanhBackward`, `SoftmaxBackward`,
  `DropoutBackward`, `EmbeddingBackward`, `Im2ColBackward`,
  `MaxPool2dBackward`, `AvgPool2dBackward`, `NllLossBackward`.

`reduce_to()` at the top of the file is what makes broadcasting differentiable:
it sums a gradient back down to the shape of the operand that was broadcast.

### `engine.h` / `engine.cpp`
`Engine::run_backward(root, grad, retain_graph)`:

1. Seeds the root gradient (`ones` when the root is a scalar; an explicit
   gradient is required otherwise).
2. Walks the graph once to count how many edges point at each node and to keep
   every reachable node alive for the duration of the pass.
3. Runs nodes from a priority queue ordered by descending `sequence_nr`, so a
   node only executes after every consumer of its output has contributed.
   Gradients arriving at the same slot are summed.
4. Nodes that never received a gradient are skipped but still decrement their
   dependants' counters, so a partially connected graph cannot deadlock.
5. Calls `release_saved()` unless `retain_graph` is set.

`Engine::grad(root, inputs, ...)` runs the same traversal but captures the
gradients for the requested inputs instead of accumulating into `.grad`. It
backs `nt.grad(...)` in Python.

The whole backward pass runs under `NoGradGuard`, so the backward computation
itself is not recorded. Double backward (grad-of-grad) is therefore not
supported; that is the one deliberate limitation of this engine.

## Correctness

Every op in this directory is checked against central-difference numeric
gradients in `tests/test_tensor_cpp.cpp` and `tests/test_framework.py`.
