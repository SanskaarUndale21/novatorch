# Quickstart

## Install

```bash
pip install -e .
python -c "import novatorch as nt; print(nt.__version__, nt.device_properties(0)['name'])"
```

See [building.md](building.md) if the build fails.

## Tensors

```python
import numpy as np
import novatorch as nt

a = nt.zeros(2, 3)                      # on the GPU by default
b = nt.randn(2, 3)
c = nt.tensor(np.arange(6, dtype=np.float32).reshape(2, 3))

c + b, c * 2.0, c @ b.t()               # arithmetic, broadcasting, matmul
c.sum(), c.mean(1), c.max(1)            # dim=-1 (the default) reduces everything
c.transpose(0, 1), c.reshape([3, 2]), c.slice(1, 0, 2)

c.numpy()                               # back to numpy
c.item()                                # single element to a Python float
```

Views (`transpose`, `permute`, `slice`, `expand`, `reshape`) share storage and
cost nothing. Ops materialize them automatically when a kernel needs a dense
buffer.

## Autograd

```python
x = nt.tensor(np.array([1.0, 2.0, 3.0], dtype=np.float32), requires_grad=True)
y = (x * x).sum()
y.backward()
print(x.grad.numpy())                   # [2. 4. 6.]

x.grad = None                           # gradients accumulate until cleared

with nt.no_grad():                      # no graph is built
    z = (x * x).sum()

g = nt.grad((x * x).sum(), x)           # gradients without touching .grad
```

`backward()` on a non-scalar tensor needs an explicit gradient:
`out.backward(nt.ones(*out.shape))`.

## A model

Stack existing layers:

```python
model = nt.nn.Sequential(
    nt.Linear(784, 256), nt.ReLU(), nt.Dropout(0.1),
    nt.Linear(256, 10),
)
```

or write one in Python:

```python
class Net(nt.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nt.Linear(784, 256)
        self.fc2 = nt.Linear(256, 10)

    def forward(self, x):
        return self.fc2(nt.relu(self.fc1(x)))

model = Net()
print(model.num_parameters())
```

## Training loop

```python
from novatorch.data import DataLoader, MNISTDataset

train = MNISTDataset("./data/mnist", train=True)
loader = DataLoader(train, batch_size=128, shuffle=True)

model = Net()
opt = nt.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
sched = nt.optim.CosineAnnealingLR(opt, T_max=len(loader) * 3)
loss_fn = nt.CrossEntropyLoss()

for epoch in range(3):
    for images, labels in loader:
        logits = model(images.flatten(1))
        loss = loss_fn(logits, labels)

        opt.zero_grad()
        loss.backward()
        opt.clip_grad_norm(1.0)
        opt.step()
        sched.step()

    print(epoch, loss.item())
```

Evaluation:

```python
model.eval()
with nt.no_grad():
    acc = nt.accuracy(model(x.flatten(1)), y)
model.train()
```

## Saving

```python
nt.save(model, "model.npz")
nt.load(model, "model.npz")

nt.save_checkpoint("ckpt.npz", model, opt, epoch=3)
meta = nt.load_checkpoint("ckpt.npz", model, opt)
```

The format is a compressed `.npz`, readable with plain numpy.

## Transformers

```python
cfg = nt.GPTConfig()
cfg.vocab_size, cfg.max_seq_len = 65, 128
cfg.d_model, cfg.num_heads, cfg.num_layers, cfg.d_ff = 256, 8, 6, 1024

model = nt.GPT(cfg)
loss = model.compute_loss(tokens, targets)     # int32 [B, T]
loss.backward()

out = model.generate(prompt, 100, temperature=0.8, top_k=10)
```

## Kernel fusion

```python
out = nt.jit.execute("relu(add(mul(x, w), b))", x=x, w=w, b=b)   # one kernel
```

## Profiling

```python
with nt.profiler.profile():
    loss = model(x).sum()
    loss.backward()
nt.profiler.report()

print(nt.cuda_memory_stats(0))
```

## Gotchas

- Labels for `CrossEntropyLoss` must be **int32**; `nt.tensor` converts integer
  numpy arrays for you.
- Pass **logits** to `CrossEntropyLoss`, not softmax output.
- Build the optimizer **after** moving the model to its final device.
- `dim=-1` on a reduction means "all dimensions"; pass an explicit index to
  reduce a single axis.
- Ops run on CUDA float32. CPU tensors are for I/O only.

## Next

- [api_reference.md](api_reference.md) - the full API
- [architecture.md](architecture.md) - how the engine works
- `examples/` - MNIST, GPT, benchmarks, JIT
