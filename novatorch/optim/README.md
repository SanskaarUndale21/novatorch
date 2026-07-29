# novatorch/optim/

Optimizers (implemented in C++, re-exported here) and learning-rate schedulers
(pure Python).

## Files

### `__init__.py`
Re-exports `Optimizer`, `SGD`, `Adam`, `AdamW`, `RMSprop` from the extension and
the schedulers below.

### `schedulers.py`
Every scheduler computes the learning rate from `base_lr` and its step counter,
so calling `step()` never compounds a decay twice and a schedule can be resumed
from `state_dict()`.

| Scheduler | Behaviour |
| --- | --- |
| `StepLR(opt, step_size, gamma=0.1)` | multiply by `gamma` every `step_size` steps |
| `MultiStepLR(opt, milestones, gamma=0.1)` | multiply by `gamma` at each milestone |
| `ExponentialLR(opt, gamma=0.95)` | `base_lr * gamma^step` |
| `CosineAnnealingLR(opt, T_max, eta_min=0)` | cosine from `base_lr` to `eta_min` |
| `LinearWarmupCosineDecay(opt, warmup_steps, total_steps, min_lr=0)` | linear warmup then cosine decay; the usual transformer schedule |
| `OneCycleLR(opt, max_lr, total_steps, pct_start=0.3, div_factor=25, final_div_factor=1e4)` | 1cycle: warm up to `max_lr`, then cosine down to `max_lr/final_div_factor` |
| `ReduceLROnPlateau(opt, factor=0.1, patience=10, min_lr=0, mode="min")` | drop the LR when a monitored metric stops improving; call `step(metric)` |

## Usage

```python
opt = nt.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
sched = nt.optim.LinearWarmupCosineDecay(opt, warmup_steps=100, total_steps=5000)

for batch in loader:
    loss = loss_fn(model(x), y)
    opt.zero_grad()
    loss.backward()
    opt.clip_grad_norm(1.0)      # returns the pre-clip norm
    opt.step()
    sched.step()                 # once per optimizer step
```

Call `sched.step()` once per optimizer step if you set the schedule up in steps,
or once per epoch if you set it up in epochs. `ReduceLROnPlateau` is the
exception: it takes the validation metric as its argument.

## Notes

- `zero_grad(set_to_none=True)` is the default and is the cheaper path.
- `opt.lr` is a read/write property, so a custom schedule can just assign to it.
- Optimizer state (momentum, moment estimates) is created lazily on the first
  step and lives on the GPU next to the parameters.
