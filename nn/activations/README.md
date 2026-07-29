# nn/activations/

Stateless activation modules. Each is a one-line wrapper over the matching
function in `ops::` so it can be dropped into a `Sequential`; call the `ops::`
function directly if you are writing `forward()` by hand.

## `activations.h`

| Module | Function | Notes |
| --- | --- | --- |
| `ReLU(inplace = false)` | `ops::relu` | `inplace` is accepted for API compatibility; ops are always out-of-place |
| `GELU()` | `ops::gelu` | tanh approximation, matching PyTorch's `approximate="tanh"` |
| `SiLU()` | `ops::silu` | `x * sigmoid(x)` |
| `ELU(alpha = 1)` | `ops::elu` | composed from clamp/exp |
| `Sigmoid()` | `ops::sigmoid` | backward reuses the saved output |
| `Tanh()` | `ops::tanh` | backward reuses the saved output |
| `LeakyReLU(negative_slope = 0.01)` | `ops::leaky_relu` | |
| `Softmax(dim = -1)` | `ops::softmax` | row-wise, max-subtracted |
| `LogSoftmax(dim = -1)` | `ops::log_softmax` | prefer this + `NLLLoss` over `log(softmax(x))` |
| `Dropout(p = 0.5)` | `ops::dropout` | inverted dropout: scales by `1/(1-p)` during training, identity in eval mode |

ReLU, GELU, SiLU and LeakyReLU run as single fused kernels with dedicated
backward kernels (`GeluGradOp`, `SiluGradOp`, `MaskMulOp`, `LeakyReluGradOp`),
so they cost one read and one write per element in each direction.

`Softmax` and `LogSoftmax` accept any `dim`: the tensor is permuted so the
reduced axis is last, processed row-wise, and permuted back.
