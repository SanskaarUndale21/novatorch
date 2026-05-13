# NovaTorch - AI Agent Guide

This file is for AI coding agents (Claude, Copilot, Cursor, etc.) working on the NovaTorch codebase.

## Project overview

NovaTorch is a from-scratch CUDA deep learning framework. The codebase is C++17/CUDA on the backend, Python on the frontend, connected via pybind11.

**Key constraint:** Any change to `*.cpp`, `*.cu`, `*.cuh`, or `*.h` files requires a rebuild before Python can see the change:
```bash
cmake --build build --config Release --parallel
```

## Language map

| You see in Python | Lives in |
|---|---|
| `nt.Tensor` | `core/tensor.h`, `core/tensor.cu` |
| `nt.Linear`, `nt.Conv2d`, etc. | `nn/layers/*.h` |
| `nt.ReLU`, `nt.GELU`, etc. | `nn/activations/activations.h` |
| `nt.CrossEntropyLoss` | `nn/loss/loss.h` |
| `nt.AdamW`, `nt.SGD` | `nn/optimizers/optimizer.h` |
| `nt.MultiHeadAttention`, `nt.GPT` | `transformer/attention.h`, `transformer/gpt.h` |
| `nt.JITCompiler` | `compiler/jit.h` |
| `nt.Profiler` | `profiler/profiler.h` |
| Grad functions | `autograd/functions.h` |
| Backward engine | `autograd/engine.cpp` |
| All Python bindings | `bindings/python_bindings.cpp` |

## CUDA kernel files

| Kernel file | Contains |
|---|---|
| `cuda/kernels/elementwise.cuh` | add, mul, relu, gelu, silu, sigmoid, tanh, dropout, cast, random fill |
| `cuda/kernels/reduction.cuh` | sum, max, softmax, layernorm, batchnorm, rmsnorm |
| `cuda/kernels/matmul.cuh` | SGEMM + Tensor Core WMMA HGEMM + batched BMM |
| `cuda/kernels/conv.cuh` | Conv2d (direct), depthwise, MaxPool2d, AvgPool2d |
| `cuda/kernels/flash_attention.cuh` | FlashAttention-2 FP32 + FP16 |

## How autograd works

Every Tensor op calls a function like:
```cpp
Tensor Tensor::matmul(const Tensor& other) const {
    auto out = Tensor::from_data(...);           // compute forward
    if (requires_grad()) {
        auto node = std::make_shared<MatMulBackward>();
        node->saved_a = *this;
        node->saved_b = other;
        out.set_grad_fn(node);
    }
    return out;
}
```

`loss.backward()` calls `autograd::Engine::backward()` which:
1. Topologically sorts all `AutogradNode`s by `seq_nr` (assigned at creation time)
2. Calls `node->apply(grad)` in reverse order
3. Accumulates gradients via `AccumulateGrad` nodes

## How JIT works

`JITCompiler::execute("relu(add(x, b))", {x, b})`:
1. Parses the expression string into an AST
2. Generates inline CUDA device code for the fused kernel
3. Compiles via NVRTC (CUDA runtime compilation) to PTX
4. Loads via CUDA Driver API, launches the kernel
5. Caches result by expression string - second call skips steps 1-4

## Common patterns to follow

### Adding a new activation function

1. Add functor in `cuda/kernels/elementwise.cuh`:
```cpp
struct MyActivationOp {
    __device__ float operator()(float x) const { return ...; }
    __device__ __half operator()(__half x) const { return __float2half((*this)(__half2float(x))); }
};
```

2. Add module in `nn/activations/activations.h`:
```cpp
class MyActivation : public Module {
public:
    Tensor forward(const Tensor& x) override {
        return nn::functional::my_activation(x);
    }
    std::string name() const override { return "MyActivation"; }
};
```

3. Bind in `bindings/python_bindings.cpp`:
```cpp
py::class_<nn::MyActivation, nn::Module, std::shared_ptr<nn::MyActivation>>(m, "MyActivation")
    .def(py::init<>())
    .def("forward",  [](nn::MyActivation& a, const Tensor& x) { return a.forward(x); })
    .def("__call__", [](nn::MyActivation& a, const Tensor& x) { return a.forward(x); });
```

4. Export in `novatorch/__init__.py` and `novatorch/nn/__init__.py`.

## Testing

```bash
# Python tests
python tests/test_framework.py

# C++ tests (build first)
cmake --build build --target test_tensor --config Release
./build/Release/test_tensor.exe  # Windows

# Specific example
python examples/mnist_cnn.py
python examples/jit_demo.py
```

## What NOT to do

- Do not modify files in `build/` or `novatorch/__pycache__/`
- Do not add Python dependencies beyond `numpy` to the core package
- Do not break the `try: from . import _novatorch_C except ImportError: pass` pattern in Python files - the package must be importable even without the compiled extension
- Do not use `cudaDeviceSynchronize()` inside kernel implementations (only in test/benchmark code)
- Do not use `std::cout` inside kernel hot paths - use the profiler

## Environment requirements

- CUDA Toolkit >= 11.8 on PATH
- CMake >= 3.20
- Python >= 3.9 with numpy
- Windows: Visual Studio 2022 with CUDA workload
- Linux: gcc/g++ with CUDA toolkit

## Rebuild shortcut

```bash
cmake --build build --config Release --parallel $(nproc)  # Linux
cmake --build build --config Release --parallel           # Windows
```
