# nn/optimizers/

Optimizers. Every update is a single fused CUDA kernel per parameter tensor
(see `cuda/kernels/optim.cuh`), so a step allocates nothing and launches no
temporaries.

## Files

### `optimizer.h`
Declarations.

- `Optimizer(params, lr)` - holds tensor handles that share storage with the
  module's parameters, plus a lazily created per-parameter state map.
  - `step()` - apply the update using each parameter's `.grad`; parameters
    without a gradient are skipped.
  - `zero_grad(set_to_none = true)` - clearing to `None` is cheaper than zeroing
    and avoids stale gradients being reused.
  - `get_lr()` / `set_lr()` - what the Python schedulers drive.
  - `clip_grad_norm(max_norm)` - global L2 norm over all gradients; scales them
    in place if the norm exceeds the threshold and returns the norm before
    clipping.
  - `num_steps()` - step counter, used for Adam's bias correction and by
    checkpointing.

- `SGD(params, lr, momentum = 0, weight_decay = 0, nesterov = false,
  dampening = 0)`
- `Adam(params, lr = 1e-3, beta1 = 0.9, beta2 = 0.999, eps = 1e-8,
  weight_decay = 0, amsgrad = false, decoupled = false)`
- `AdamW(...)` - `Adam` with `decoupled = true`: weight decay is applied
  directly to the parameter instead of the gradient.
- `RMSprop(params, lr = 1e-2, alpha = 0.99, eps = 1e-8, weight_decay = 0)`

### `optimizer.cu`
Implementations. Each `step()` runs under a `NoGradGuard`, computes the bias
corrections on the host, and launches one kernel per parameter. State buffers
(`momentum`, `exp_avg`, `exp_avg_sq`, `max_exp_avg_sq`, `square_avg`) are
allocated zero-filled on first use and keyed by the parameter's `TensorImpl`.

## Usage

```cpp
nn::optim::AdamW opt(model.parameters_as_tensors(), 3e-4f);
opt.zero_grad();
loss.backward();
opt.clip_grad_norm(1.0f);
opt.step();
```

From Python the constructors accept either a module or a list of tensors:

```python
opt = nt.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
```

Learning-rate schedules live on the Python side in `novatorch/optim/schedulers.py`.

## Gotcha

Build the optimizer after moving the model to its final device. `Module::to()`
replaces the parameter tensors, and an optimizer created beforehand would keep
updating the old ones.
