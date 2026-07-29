# compiler/

Runtime kernel fusion for elementwise expressions, using NVRTC.

## `jit.h`

Pipeline: expression string -> AST -> inline CUDA C -> NVRTC -> cubin ->
`cuLaunchKernel`, with the compiled kernel cached by expression text.

- **`ASTNode`** - variable / constant / unary / binary nodes.
- **`ExprParser`** - recursive-descent parser for the call syntax
  `op(arg, arg)`. Identifiers become tensor inputs; numeric literals become
  constants.
- **`CodeGen`** - lowers the AST to a single expression, mapping each op to its
  CUDA intrinsic (`relu -> fmaxf(0.f, x)`, `sigmoid -> 1/(1+expf(-x))`, and so
  on). Variables become `name[idx]`.
- **`JITKernel`** - holds the `CUfunction` and the ordered argument names, and
  launches with a 256-thread grid-stride configuration.
- **`JITCompiler`** - the singleton. `compile(expr)` builds and caches;
  `execute(expr, inputs)` compiles, validates the inputs (float32, contiguous,
  same device, same element count) and runs; `clear_cache()` unloads every
  module.

Supported ops: `add`, `sub`, `mul`, `div`, `max`, `min`, `relu`, `gelu`, `silu`,
`sigmoid`, `tanh`, `exp`, `log`, `sqrt`, `abs`, `neg`.

## Why it is fast

Each eager elementwise op is its own kernel, so a chain like
`relu(x * y + b)` moves the intermediates through global memory twice. The
fused kernel reads the inputs once and writes the output once:

```
eager  (3 kernels):   3.139 ms    85.5 GB/s
fused  (1 kernel):    1.733 ms   154.9 GB/s      1.81x
```

(2^24 floats, RTX 4050 laptop; reproduce with `python examples/jit_demo.py`.)

## Implementation notes

- The kernel is compiled to **cubin** for the exact compute capability of the
  current device rather than PTX. Loading a cubin skips the driver's PTX JIT,
  which otherwise rejects PTX produced by a CUDA toolkit newer than the
  installed driver.
- NVRTC has no standard headers; the generated source uses only built-in
  intrinsics, so it never includes `<math.h>`.
- JIT kernels are **forward only**: they do not build an autograd graph. Use
  them for inference or for hand-written fused blocks where you also supply the
  backward pass.

## Usage

```python
out = nt.jit.execute("relu(add(mul(x, w), b))", x=x, w=w, b=b)

kernel = nt.jit.compile("mul(sigmoid(x), y)")   # compile once
for batch in data:
    out = kernel(x=batch, y=gate)
```
