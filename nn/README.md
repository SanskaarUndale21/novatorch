# nn/

The neural-network API: the `Module` base class, layers, losses and optimizers.
Layers are thin wrappers around the differentiable functions in `core/ops.h` -
all the real work (and all the autograd) happens there.

## Files

### `module.h`
- `Parameter` - a tensor with `requires_grad = true`, plus `grad()` and
  `zero_grad(set_to_none)`.
- `Module` - the base class:
  - `register_parameter`, `register_buffer` (non-trainable state such as
    BatchNorm running statistics), `register_module`.
  - `parameters()` / `named_parameters()` - recursive, ordered by name.
  - `state_dict()` / `load_state_dict()` - flat `name -> tensor` maps including
    buffers; the Python `save`/`load` helpers sit on top of these.
  - `train(mode)` / `eval()` - propagates to children; `Dropout` and
    `BatchNorm2d` read `is_training()`.
  - `to(Device)` / `cuda()` / `cpu()` - moves parameters and buffers and
    re-enables `requires_grad` on the moved tensors.
  - `num_parameters()`, `apply(fn)`, `get_submodule<T>(name)`.
- `Sequential`, `ModuleList` containers.
- `nn::init` - `kaiming_uniform_`, `xavier_uniform_`, `xavier_normal_`,
  `uniform_`, `normal_`, `zeros_`, `ones_`, and `compute_fans` for weights of
  any rank.

## Subdirectories

- `layers/` - Linear, Conv2d, pooling, normalization, Embedding, Flatten.
- `activations/` - ReLU, GELU, SiLU, ELU, Sigmoid, Tanh, LeakyReLU, Softmax,
  LogSoftmax, Dropout.
- `loss/` - MSE, L1, CrossEntropy, NLL, BCEWithLogits.
- `optimizers/` - SGD, Adam, AdamW, RMSprop and gradient clipping.

## Writing a model

```cpp
class Net : public nn::Module {
public:
    Net() {
        fc1_ = register_module("fc1", std::make_shared<nn::Linear>(784, 128));
        fc2_ = register_module("fc2", std::make_shared<nn::Linear>(128, 10));
    }
    Tensor forward(const Tensor& x) override {
        return fc2_->forward(ops::relu(fc1_->forward(x)));
    }
private:
    std::shared_ptr<nn::Linear> fc1_, fc2_;
};
```

Create the optimizer after the model is on its final device, since `to()`
replaces the parameter tensors.
