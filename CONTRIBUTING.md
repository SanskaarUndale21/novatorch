# Contributing to novatorch

Contributions span kernel engineering, autograd math, Python API design and
documentation.

## Getting started

| Tool | Version |
| --- | --- |
| CUDA Toolkit | >= 11.8 |
| CMake | >= 3.20 |
| MSVC 2019+ / GCC 9+ / Clang 10+ | |
| Python | >= 3.9 |

```bash
pip install pybind11 cmake numpy
pip install -e .
python tests/test_framework.py
```

Every directory has a README describing its files; read the one next to the code
you are changing. [AGENT.md](AGENT.md) has the end-to-end checklists.

## Bug reports

Include:

- `nt.__version__` and `nt.__cuda_version__`
- `nt.device_properties(0)`
- OS, compiler and CUDA driver version
- a minimal script that reproduces the problem
- the full error, including any CUDA error message

## Pull requests

1. Branch off `master`.
2. Make the change, following the conventions below.
3. Rebuild: `cmake --build build --config Release --parallel`.
4. Run both suites; they must be green:
   ```bash
   python tests/test_framework.py
   ./build/Release/test_tensor.exe
   ```
5. Add a test for what you changed. For a new op that means a numeric gradient
   check; for a new layer, shapes plus a value check against numpy.
6. Update the README of the directory you touched if the file list or behaviour
   changed.

## Adding an operation

1. Kernel in `cuda/kernels/*.cuh` - grid-stride loop, `__restrict__` pointers,
   `int64_t` element counts.
2. Forward launcher in `core/ops.cu` (a `Tensor` method) or
   `core/functional.cu` (an `ops::` function), ending with `CUDA_CHECK_LAST()`.
3. Backward node in `autograd/functions.h`, saving only what it needs and
   implementing `release_saved()`.
4. Attach it: `if (any_requires_grad({...})) attach_grad_fn(out, node, {...});`
5. Bind it in `bindings/python_bindings.cpp`.
6. Gradient check in `tests/test_framework.py`.

The returned gradients must line up with `next_edges()` and already be reduced
to each input's shape (use `reduce_to`).

## Code style

**C++/CUDA**
- 4 spaces, `snake_case`, `#pragma once`, trailing underscore on members.
- `static __global__` for kernels defined in headers.
- Errors are exceptions with a message naming the op and the shapes involved.
- No silent fallbacks: an unsupported dtype or device must throw.

**Python**
- PEP 8, 4 spaces, no type annotations required.
- numpy is the only runtime dependency; anything else goes in `extras_require`.

**Comments**
- Explain why, not what. Do not restate the code.

## Performance work

Include before/after numbers from `examples/benchmark.py` on the same machine,
and say which GPU. Correctness first: a faster kernel that fails a gradient
check is not an improvement.

## Testing philosophy

Assert against an independent reference - numpy, a closed-form value, or a
central-difference gradient. A test that only checks the framework agrees with
itself catches nothing.

## License

Contributions are made under the MIT license (see [LICENSE](LICENSE)).
