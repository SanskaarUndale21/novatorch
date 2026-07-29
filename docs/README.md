# docs/

Long-form documentation. Each folder in the repository also has its own README
describing the files inside it.

| File | Contents |
| --- | --- |
| [quickstart.md](quickstart.md) | install, tensors, autograd, a full training loop, saving, common gotchas |
| [api_reference.md](api_reference.md) | every public class and function, with signatures and defaults |
| [architecture.md](architecture.md) | how the engine is put together: tensor/view model, the autograd graph, memory, kernel strategy, how to add an op |
| [building.md](building.md) | requirements, CMake options, troubleshooting |

## Where to look for the code

| Topic | Directory |
| --- | --- |
| Tensors, views, ops | [`core/`](../core/README.md) |
| Autograd nodes and engine | [`autograd/`](../autograd/README.md) |
| CUDA kernels | [`cuda/kernels/`](../cuda/kernels/README.md) |
| Allocator, streams | [`cuda/`](../cuda/README.md) |
| Layers, losses, optimizers | [`nn/`](../nn/README.md) |
| Attention and GPT | [`transformer/`](../transformer/README.md) |
| NVRTC kernel fusion | [`compiler/`](../compiler/README.md) |
| Timing and metrics | [`profiler/`](../profiler/README.md) |
| Multi-GPU (NCCL) | [`distributed/`](../distributed/README.md) |
| Python bindings | [`bindings/`](../bindings/README.md) |
| Python package | [`novatorch/`](../novatorch/README.md) |
| Tests | [`tests/`](../tests/README.md) |
| Examples | [`examples/`](../examples/README.md) |
| Live dashboard | [`dashboard/`](../dashboard/README.md) |
