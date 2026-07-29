# bindings/

The pybind11 layer that exposes the C++/CUDA core to Python as the
`_novatorch_C` extension module.

## `python_bindings.cpp`

Compiled as CUDA (CMake sets `LANGUAGE CUDA` on this file) so it can launch
kernels directly. It is the only file that includes both the whole C++ API and
`pybind11`.

Contents, in order:

1. **numpy interop** - `numpy_to_tensor` (c-style/forcecast, float32 or int32)
   and `tensor_to_numpy` (copies through the host, so the returned array owns
   its data).
2. **`opt_tensor`** - lets any optional tensor argument accept `None`.
3. **`as_param_list`** - optimizer constructors accept either a `Module` or an
   iterable of tensors.
4. **`DType` / `Device`** enums and classes.
5. **`Tensor`** - factories, properties, autograd (`requires_grad`, `backward`,
   `grad` as a read/write property, `detach`, `grad_fn` name), arithmetic and
   dunder operators, reductions, views, device/dtype conversion, in-place ops,
   `numpy()`, `item()`, `__repr__`.
6. **Autograd helpers** - `is_grad_enabled`, `set_grad_enabled` (backing
   `nt.no_grad()`), and `grad(output, inputs, ...)`.
7. **`functional` submodule** - every differentiable op from `core/ops.h`.
8. **Modules** - `Module` base plus `Sequential`, `Linear`, `Conv2d`, pooling,
   normalization, `Embedding`, activations and the losses. All are registered
   with `std::shared_ptr` holders and their C++ base, so Python can pass a
   `Linear` anywhere a `Module` is expected.
9. **Optimizers** - `SGD`, `Adam`, `AdamW`, `RMSprop`, `Optimizer` base with
   `lr` exposed as a property.
10. **Transformer** - `MultiHeadAttention`, `FeedForward`, `TransformerBlock`,
    `TransformerEncoderLayer`, `GPTConfig`, `GPT`.
11. **Profiler and JIT**.
12. **Device and memory management** - `set_device`, `synchronize`,
    `empty_cache`, `manual_seed`, `num_gpus`, `device_properties`,
    `cuda_memory_stats`, `__version__`, `__cuda_version__`.

## Conventions

- Everything returning a tensor returns by value; `Tensor` is a shared handle,
  so no copies of the underlying storage happen.
- Losses expose a two-argument `forward`/`__call__` because the base
  `Module.__call__` binding only takes one tensor.
- C++ exceptions become Python exceptions automatically, so shape errors surface
  as readable `RuntimeError`s.

## Rebuilding

Any change to this file (or to a header it includes) needs a rebuild:

```bash
cmake --build build --config Release
```

The module is written straight into `novatorch/`, so the Python package picks it
up without an install step.
