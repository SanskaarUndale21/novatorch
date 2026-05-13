# Architecture

NovaTorch is organized in layers that mirror the structure of production ML frameworks like PyTorch.

---

## Layers

```
Python API  (novatorch/)
    |
pybind11    (bindings/python_bindings.cpp)
    |
C++ / CUDA  (core/, nn/, transformer/, autograd/, compiler/, profiler/)
    |
CUDA Runtime / Driver API
```

---

## Memory allocator (`cuda/memory_pool.h`)

Mirrors PyTorch's `c10::CachingAllocator`.

- Every `cudaMalloc` is routed through `CachingAllocator::instance(device_id)`
- Freed blocks are placed in a free list keyed by size (in bytes)
- New allocations first do best-fit search in the free list before calling `cudaMalloc`
- `empty_cache()` releases all free blocks back to the OS

This eliminates most allocator overhead during training, where the same shapes repeat every step.

---

## Tensor (`core/tensor.h`, `core/tensor.cu`)

`Tensor` is a **value type** backed by a `shared_ptr<TensorImpl>`. Copies are shallow (shared storage). Use `.clone()` for a deep copy.

`TensorImpl` holds:
- `void* data_ptr` - raw GPU/CPU memory
- `Shape shape`
- `DType dtype`
- `Device device`
- `std::vector<int64_t> strides` - for non-contiguous views
- `shared_ptr<Tensor> grad` - gradient accumulator
- `shared_ptr<AutogradNode> grad_fn` - backward function

All elementwise ops dispatch to typed kernels via a `dispatch_dtype` helper that switches on `DType`.

---

## Autograd engine (`autograd/`)

Dynamic define-by-run graph, same model as PyTorch's `torch.autograd`.

### Forward pass

Every op that involves a `requires_grad=true` tensor:

```cpp
Tensor Tensor::add(const Tensor& other) const {
    auto out = /* compute forward */;
    if (requires_grad() || other.requires_grad()) {
        auto node = std::make_shared<AddBackward>();
        node->saved_a_requires_grad = requires_grad();
        node->saved_b_requires_grad = other.requires_grad();
        out.set_grad_fn(node);
        out.set_requires_grad(true);
        out.set_seq_nr(next_seq_nr());   // monotonically increasing
    }
    return out;
}
```

### Backward pass

`Engine::backward(root_tensor)`:

1. Walk the graph from `root_tensor` via `grad_fn` edges
2. Topological sort by `seq_nr` (higher = computed later = processed first in reverse)
3. Initialize root gradient to ones (or the passed-in grad)
4. For each node in reverse order: call `node->apply(incoming_grad)`, route results to input nodes
5. `AccumulateGrad` nodes write into `tensor.impl()->grad`

Reference counting via `shared_ptr` handles DAGs (tensors used in multiple ops) correctly.

---

## CUDA kernels (`cuda/kernels/`)

### Elementwise (`elementwise.cuh`)

Grid-stride loops with functor dispatch. All ops (add, mul, relu, gelu, etc.) share the same `elementwise_binary_kernel` and `elementwise_unary_kernel` templates; the functor is the only difference. This makes adding new activations trivial.

```cuda
template<typename T, typename Op>
__global__ void elementwise_unary_kernel(T* out, const T* in, int64_t n, Op op) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = gridDim.x * blockDim.x;
    for (; idx < n; idx += stride)
        out[idx] = op(in[idx]);
}
```

### Matrix multiply (`matmul.cuh`)

Two paths:

1. **FP32 SGEMM** (`sgemm_optimized`): Tiled shared-memory GEMM with 16x16 tiles, handles arbitrary M/N/K
2. **FP16 HGEMM with Tensor Cores** (`hgemm_tensor_core`): Uses `nvcuda::wmma` 16x16x16 fragments for 4-8x throughput on Volta+

Dispatch is automatic based on `DType`.

### FlashAttention-2 (`flash_attention.cuh`)

Implements the FA-2 algorithm:

- Splits Q into row tiles, K/V into column tiles that fit in shared memory (SRAM)
- Computes attention block-by-block with **online softmax** (running max + denominator)
- Accumulates weighted values in registers
- Never materializes the full N x N attention matrix -> O(N) memory vs O(N^2)
- Supports causal masking via triangular mask applied per tile

Both FP32 and FP16 paths are implemented.

### Reductions (`reduction.cuh`)

Two-pass warp-reduction pattern:
1. Each warp reduces its 32 elements using `__shfl_down_sync`
2. Warp results written to shared memory
3. First warp reduces the partial results

Used for: `sum`, `max`, `softmax`, `layernorm`, `batchnorm`, `rmsnorm`.

---

## JIT compiler (`compiler/jit.h`)

Enables fusing arbitrary expression trees into single CUDA kernels at runtime.

Pipeline:

```
"relu(add(x, b))"
    |
    v
Tokenize + Parse -> AST
    |
    v
Code generation -> inline CUDA device function
    |
    v
NVRTC compile -> PTX
    |
    v
cuModuleLoadData + cuModuleGetFunction
    |
    v
cuLaunchKernel (vectorized, grid-stride)
```

Compiled kernels are cached by expression string in a `std::unordered_map`. The second call with the same expression is essentially free.

---

## Neural network modules (`nn/`)

`Module` base class:

- `parameters()` - returns all leaf tensors (weights/biases) recursively
- `zero_grad()` - zeros all parameter gradients
- `train(mode)` / `eval()` - set training mode flag
- `to(device)` / `cuda()` / `cpu()` - move all parameters

All layers own their parameters as `Tensor` members. `Sequential` holds a `vector<shared_ptr<Module>>`.

---

## Python bindings (`bindings/python_bindings.cpp`)

Single pybind11 module `_novatorch_C` that exposes the full C++ API to Python. Key patterns:

- Classes use `shared_ptr` holders so Python and C++ share ownership
- Lambda wrappers handle overloaded methods that pybind11 can't resolve automatically
- `py::array_t<float>` ↔ `Tensor` conversion via `numpy_to_tensor` / `tensor_to_numpy` helpers
- Optimizer constructors take a `Module&` and extract parameters internally

---

## Multi-GPU (`distributed/nccl_comm.h`)

`NCCLProcessGroup` wraps NCCL communicators for collective ops (AllReduce, Broadcast, AllGather).

`DataParallel` wraps a `Module`, replicates it across GPUs, splits batches, runs forward on each GPU, all-reduces gradients, and averages them.

---

## Dashboard (`dashboard/server.py`)

FastAPI server with:
- `/api/metrics` - snapshot of GPU stats + training history (REST)
- `/ws` - WebSocket that pushes live metrics every second
- Inline HTML+JS frontend with Chart.js (no build step required)
- Falls back to simulated data if NovaTorch/NVML are not available
