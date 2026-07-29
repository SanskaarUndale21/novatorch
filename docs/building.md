# Building novatorch

## Requirements

| Requirement | Version | Notes |
| --- | --- | --- |
| NVIDIA GPU | compute capability 7.5+ | Turing or newer (Volta and older were dropped by CUDA 13) |
| CUDA Toolkit | 11.8+ | 13.2 is what this is developed against |
| CMake | 3.20+ | `pip install cmake` if it is not on PATH |
| C++ compiler | MSVC 2019+ / GCC 9+ / Clang 10+ | must be a host compiler your nvcc supports |
| Python | 3.9+ | 3.14 is what this is developed against |
| pybind11 | 2.12+ (3.x works) | `pip install pybind11`; CMake fetches it otherwise |
| numpy | 1.21+ | the only runtime dependency |

## The easy path

```bash
pip install pybind11 cmake numpy
pip install -e .
```

`setup.py` detects the local GPU's compute capability with `nvidia-smi`,
configures CMake, builds the extension and copies it next to the Python package.

Verify:

```bash
python -c "import novatorch as nt; print(nt.__version__, nt.device_properties(0))"
python tests/test_framework.py
```

## Building with CMake directly

```bash
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build --config Release --parallel
```

Targets:

| Target | Output |
| --- | --- |
| `novatorch_cuda` | the static core library |
| `_novatorch_C` | the Python extension, written into `novatorch/` |
| `test_tensor` | the C++ test binary |

Useful options:

| Option | Meaning |
| --- | --- |
| `-DCMAKE_CUDA_ARCHITECTURES=89` | build for one architecture (fastest build) |
| `-DCMAKE_CUDA_ARCHITECTURES="75;80;86;89;90"` | portable fat binary |
| `-DCMAKE_BUILD_TYPE=Debug` | `-G -g` device debug info |
| `-Dpybind11_DIR=$(python -c "import pybind11; print(pybind11.get_cmake_dir())")` | use the installed pybind11 |

Compute capabilities: 7.5 Turing, 8.0 A100, 8.6 RTX 30xx, 8.9 RTX 40xx / Ada,
9.0 H100.

## Environment

- `NOVATORCH_CUDA_ARCH=89` overrides the architecture detection in `setup.py`.
- `CUDA_PATH` is used on Windows to locate the runtime DLLs at import time.

## Troubleshooting

**`cmake` not found**
`pip install cmake`, or use the copy that ships with Visual Studio.

**`No CUDA toolset found` (Windows)**
The CUDA MSBuild integration was not installed into your Visual Studio version.
Copy `CUDA <ver>.props/.targets` from
`C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v<ver>\extras\visual_studio_integration\MSBuildExtensions`
into your VS `BuildCustomizations` folder, or reinstall the toolkit with the VS
integration option.

**`ImportError: DLL load failed` (Windows)**
The CUDA `bin` directory is not on the DLL search path. `novatorch/__init__.py`
adds it automatically from `CUDA_PATH` and the standard install locations; set
`CUDA_PATH` if your install is elsewhere.

**`the provided PTX was compiled with an unsupported toolchain`**
Your driver is older than your CUDA toolkit. The JIT compiler already works
around this by emitting a cubin for the local architecture instead of PTX; if
you hit it elsewhere, either update the driver or build with
`-DCMAKE_CUDA_ARCHITECTURES=<your exact arch>`.

**`unsupported Microsoft Visual Studio version`**
nvcc only accepts specific MSVC versions. Either install the matching toolset or
point nvcc at an older one with `-ccbin`.

**Out of memory while compiling**
Build one architecture at a time and lower the parallelism
(`cmake --build build --parallel 2`).

## Clean rebuild

```bash
rm -rf build novatorch/_novatorch_C*
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel
```

## Running the tests

```bash
python tests/test_framework.py                       # Python suite
cmake --build build --config Release --target test_tensor
./build/Release/test_tensor.exe                      # C++ suite
```

Both need a CUDA device.
