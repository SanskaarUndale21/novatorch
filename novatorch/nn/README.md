# novatorch/nn/

The Python side of the layer API.

## Files

### `__init__.py`
Re-exports the C++ layers (`Linear`, `Conv2d`, `LayerNorm`, `Embedding`, the
activations, the losses, the transformer blocks and `functional`) and exposes
the Python `Module` base class. The raw C++ base is available as `CModule` if
you need to distinguish the two.

### `module.py`
`Module` - the base class for models written in Python.

Assign layers as attributes and they are discovered automatically:

```python
class Net(nt.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nt.Linear(784, 128)      # C++ module -> tracked as a child
        self.fc2 = nt.Linear(128, 10)
        self.scale = nt.randn(10)           # tensor with requires_grad -> parameter
        self.scale.requires_grad = True

    def forward(self, x):
        return self.fc2(nt.relu(self.fc1(x))) * self.scale
```

`__setattr__` routes C++ modules and Python modules into `_children` and
gradient-requiring tensors into `_parameters`. From that it provides
`parameters()`, `named_parameters()`, `num_parameters()`, `state_dict()`,
`load_state_dict()`, `train()` / `eval()` (propagated to children, so `Dropout`
and `BatchNorm2d` switch behaviour), `zero_grad()`, `to()` / `cuda()` / `cpu()`
and a readable `__repr__`.

`ModuleList` holds an indexable list of sub-modules for repeated blocks.

Note: assign a tensor **after** setting `requires_grad = True` if you want it
tracked as a parameter, since the check happens at assignment time.

### `modules.py`
Composite blocks:

- `ConvBnRelu(in_ch, out_ch, k, stride, padding)` - conv without bias, batch
  norm, ReLU.
- `ResidualBlock(channels, kernel_size=3)` - the ResNet basic block
  (`conv-bn-relu-conv-bn` plus a skip connection).
- `MLPBlock(d_in, d_hidden, d_out, dropout)` - `Linear -> GELU -> Dropout ->
  Linear`, the standard transformer feed-forward.

All of them extend the Python `Module`, so they compose with user models and
respect `train()` / `eval()`.

## Which Module should I use?

- Writing a model in Python: subclass `novatorch.nn.Module` (this one).
- Writing a layer in C++: subclass `novatorch::nn::Module` (see `nn/README.md`).
- Stacking existing layers with no custom logic: `nt.nn.Sequential`, which is
  the C++ container and slightly faster since the whole forward stays in C++.
