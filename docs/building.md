# Building NovaTorch

## Requirements

| Requirement | Version | Notes |
|---|---|---|
| CUDA Toolkit | >= 11.8 | Must be on PATH |
| CMake | >= 3.20 | |
| C++ compiler | MSVC 2022 / GCC 11+ / Clang 14+ | |
| Python | >= 3.9 | |
| numpy | any | Only Python dependency |

**Windows:** Visual Studio 2022 with "Desktop development with C++" workload + CUDA toolkit integration.

**Linux:** `sudo apt install build-essential nvidia-cuda-toolkit cmake`

---

## Quick build (recommended)

```bash
pip install numpy
pip install -e .
```

`setup.py` calls CMake automatically and installs the package in editable mode.

---

## Manual CMake build

### Linux

```bash
cd NovaTorch
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
```

### Windows (Developer Command Prompt)

```bash
cd NovaTorch
cmake -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release --parallel
```

The compiled `_novatorch_C.pyd` (Windows) or `_novatorch_C.so` (Linux) is placed in `novatorch/`.

---

## GPU architecture targeting

By default NovaTorch compiles for SM 75, 80, 86, 89, 90 (Turing through Hopper). This means a larger binary but maximum compatibility.

To target only your GPU (faster compile):

```bash
# RTX 3090 (SM 86)
cmake -B build -DCMAKE_CUDA_ARCHITECTURES=86

# RTX 4090 (SM 89)
cmake -B build -DCMAKE_CUDA_ARCHITECTURES=89

# A100 (SM 80)
cmake -B build -DCMAKE_CUDA_ARCHITECTURES=80

# V100 (SM 70)
cmake -B build -DCMAKE_CUDA_ARCHITECTURES=70
```

`setup.py` auto-detects via `nvidia-smi` if `CUDA_ARCHITECTURES` is not set.

---

## Verify the build

```bash
python -c "import novatorch as nt; print(nt.__version__); print('CUDA:', nt.cuda_available())"
```

Expected:
```
0.1.0
CUDA: True
```

---

## Rebuilding after changes

Any change to C++/CUDA source files requires a rebuild:

```bash
cmake --build build --config Release --parallel
```

Python-only changes (`novatorch/*.py`) take effect immediately without a rebuild.

---

## Troubleshooting

**`ModuleNotFoundError: No module named 'novatorch._novatorch_C'`**

The C extension was not compiled or is not on the Python path.

```bash
pip install -e .   # build and install in editable mode
```

**CUDA architecture mismatch (`no kernel image for this device`)**

Compile for your specific GPU SM version:

```bash
cmake -B build -DCMAKE_CUDA_ARCHITECTURES=86   # for RTX 3090
cmake --build build --config Release --parallel
```

**NVRTC not found (JIT compiler)**

Ensure `nvrtc64_*.dll` (Windows) or `libnvrtc.so` (Linux) is on PATH. It ships with the CUDA toolkit.

```bash
# Windows: check
where nvrtc64*.dll

# Linux: check
ldconfig -p | grep nvrtc
```

**Out of GPU memory**

```python
import novatorch as nt
nt.empty_cache()     # release cached allocator blocks
nt.synchronize()     # wait for all kernels
```

Reduce batch size, or switch to FP16:

```python
model.to(nt.DType.float16)
```

**pybind11 not found**

CMake will auto-download it via `FetchContent`. If that fails:

```bash
pip install pybind11
cmake -B build -Dpybind11_DIR=$(python -c "import pybind11; print(pybind11.get_cmake_dir())")
```

**Windows: CUDA compiler not found**

Open a "Developer Command Prompt for VS 2022" (or run `vcvarsall.bat x64`). The CUDA toolkit must be installed with VS integration checked.

---

## Running tests

### Python tests

```bash
python tests/test_framework.py
# or
pip install pytest && pytest tests/ -v
```

### C++ tests

```bash
cmake --build build --target test_tensor --config Release
./build/Release/test_tensor.exe   # Windows
./build/test_tensor               # Linux
```

### Examples

```bash
python examples/mnist_cnn.py     # CNN on MNIST (~99% in 5 epochs)
python examples/gpt_lm.py        # Tiny GPT language model
python examples/jit_demo.py      # JIT kernel compiler
python examples/benchmark.py     # Throughput vs PyTorch
```
