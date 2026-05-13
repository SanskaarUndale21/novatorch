# Contributing to NovaTorch

Thanks for your interest in contributing. NovaTorch is a CUDA deep learning framework built in C++/CUDA/Python, so contributions span kernel engineering, autograd math, Python API design, and documentation.

---

## Getting started

### Prerequisites

| Tool | Version |
|------|---------|
| CUDA Toolkit | >= 11.8 |
| CMake | >= 3.20 |
| MSVC 2022 / GCC 11+ / Clang 14+ | latest |
| Python | >= 3.9 |

### Build from source

```bash
git clone https://github.com/yourusername/novatorch.git
cd novatorch
pip install -e .
```

Verify:

```bash
python -c "import novatorch as nt; print(nt.__version__); print('CUDA:', nt.cuda_available())"
```

---

## Ways to contribute

### Bug reports

Open a GitHub issue with:
- NovaTorch version (`nt.__version__`)
- CUDA version (`nt.__cuda_version__`)
- GPU model and driver version
- Minimal reproducing script
- Full traceback

### Feature requests

Open an issue tagged `enhancement`. Describe the use case first, not the implementation.

### Pull requests

1. Fork the repo and create a branch: `git checkout -b feat/my-feature`
2. Make your changes (see guidelines below)
3. Run the test suite: `python tests/test_framework.py`
4. Run the C++ tests: `cmake --build build --target test_tensor --config Release && ./build/Release/test_tensor.exe`
5. Open a PR against `main` with a clear description

---

## Code guidelines

### CUDA kernels (`cuda/kernels/`)

- Keep kernel launch overhead low: prefer fused kernels over chained launches
- Use `__restrict__` on all pointer arguments
- Profile with `TITAN_PROFILE(name)` macro from `profiler/profiler.h`
- New kernels need a correctness test and a bandwidth note in the PR

### Autograd (`autograd/`)

- Every new op needs a forward + backward function in `autograd/functions.h`
- Follow existing patterns: save context in `AutogradNode::saved`, use in `backward()`
- Write a gradient check (finite differences) test

### Python bindings (`bindings/python_bindings.cpp`)

- Expose the same interface as PyTorch where possible for familiarity
- Use `py::arg("name") = default` for all optional args
- After changes, rebuild: `cmake --build build --config Release --parallel`

### Python API (`novatorch/`)

- Pure-Python modules must work without the C extension (use `try/except ImportError`)
- Match PyTorch naming conventions where practical
- No new dependencies beyond `numpy`

### Style

- C++: follow existing brace style, 4-space indent, `snake_case` for functions
- Python: PEP 8, `snake_case`, no type annotations required but welcomed
- No trailing whitespace, Unix line endings

---

## Project structure quick reference

```
novatorch/          Python package (pure Python + C extension wrapper)
core/               Tensor class (tensor.cu, tensor.h)
cuda/kernels/       CUDA kernel headers (.cuh)
autograd/           Reverse-mode AD engine
nn/                 Neural network layers, losses, optimizers
transformer/        Attention, GPT
compiler/           NVRTC JIT
profiler/           CUDA kernel profiler
bindings/           pybind11 module
dashboard/          FastAPI GPU dashboard
examples/           End-to-end training scripts
tests/              Python + C++ test suite
```

---

## Running benchmarks

```bash
pip install torch  # optional, for comparison
python examples/benchmark.py
```

---

## Commit message format

```
type(scope): short description

Longer explanation if needed. Reference issues with #N.
```

Types: `feat`, `fix`, `perf`, `refactor`, `docs`, `test`, `build`

Examples:
```
feat(kernels): add BF16 support to matmul kernel
fix(autograd): fix gradient accumulation for in-place ops
perf(attention): fuse Q/K/V projection into single kernel
```

---

## License

By contributing you agree that your contributions will be licensed under the MIT License.
