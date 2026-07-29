# novatorch/ (Python package)

The user-facing Python API. Thin by design: layers, optimizers and ops all live
in C++, and this package re-exports them, adds ergonomics (numpy conversion,
`no_grad`, schedulers, data loading, serialization) and hosts the compiled
extension.

## Files

### `__init__.py`
- Adds the CUDA `bin` directories to the Windows DLL search path before
  importing the extension (otherwise `nvrtc64_*.dll` is not found).
- Imports `_novatorch_C`; if the extension is missing, every symbol becomes a
  stub that raises a message explaining how to build it, so `import novatorch`
  itself never fails with a bare `ImportError`.
- Re-exports the core types, layers, losses, optimizers and transformer classes
  at the top level (`nt.Linear`, `nt.Adam`, ...).
- Tensor construction helpers: `tensor`, `from_numpy`, `zeros`, `ones`, `randn`,
  `rand`, `arange`, `randint`, `cat`, `stack`. `tensor()` picks int32 for
  integer arrays and float32 otherwise.
- `no_grad` / `enable_grad` (usable as context managers or decorators),
  `is_grad_enabled`, `grad(output, inputs)`.
- Functional shortcuts: `nt.relu`, `nt.softmax`, `nt.cross_entropy`,
  `nt.accuracy`, `nt.clip_grad_norm`, ...
- Device helpers: `device("cuda:0")`, `cuda_available()`, `manual_seed()`,
  `synchronize()`, `empty_cache()`, `device_properties()`,
  `cuda_memory_stats()`.

### `serialization.py`
`save` / `load` for state dicts and `save_checkpoint` / `load_checkpoint` for
weights plus training metadata (epoch, learning rate, step count, arbitrary
extras). The format is a compressed `.npz`, so checkpoints can be inspected with
plain numpy and moved between machines without novatorch installed.

### `jit.py`
Wrappers over the NVRTC compiler: `execute(expr, **tensors)`,
`compile(expr) -> callable`, `clear_cache()`. See `compiler/README.md` for the
supported expression grammar.

### `profiler.py`
`profile()` context manager, `report()`, `to_dict()`, `record_step()`,
`step_records()`, `gpu_stats()` and a wall-clock `timer()` helper.

### `_novatorch_C.*.pyd` / `.so`
The compiled extension, written here by CMake. Not checked into git.

## Subpackages

- **`nn/`** - `Module` base class for Python-defined models, the re-exported C++
  layers, and composite blocks (`ResidualBlock`, `ConvBnRelu`, `MLPBlock`).
- **`optim/`** - the C++ optimizers plus learning-rate schedulers.
- **`data/`** - `Dataset`, `TensorDataset`, `DataLoader` and the built-in MNIST,
  CIFAR-10 and synthetic datasets.

## Minimal example

```python
import numpy as np
import novatorch as nt

model = nt.nn.Sequential(nt.Linear(784, 128), nt.ReLU(), nt.Linear(128, 10))
opt = nt.Adam(model.parameters(), lr=1e-3)
loss_fn = nt.CrossEntropyLoss()

x = nt.tensor(np.random.randn(64, 784).astype(np.float32))
y = nt.tensor(np.random.randint(0, 10, 64).astype(np.int32))

loss = loss_fn(model(x), y)
opt.zero_grad()
loss.backward()
opt.step()

nt.save(model, "model.npz")
```
