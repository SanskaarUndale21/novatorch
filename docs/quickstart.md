# Quickstart

## Install

```bash
git clone https://github.com/yourusername/novatorch.git
cd novatorch
pip install -e .
```

Requires: CUDA >= 11.8, Python >= 3.9, CMake >= 3.20.

## Verify

```python
import novatorch as nt

print(nt.__version__)          # 0.1.0
print(nt.cuda_available())     # True
print(nt.num_gpus())           # 1 (or more)
```

---

## Tensors

```python
import novatorch as nt

x = nt.Tensor.randn([32, 512])      # random normal on GPU
z = nt.Tensor.zeros([32, 512])
o = nt.Tensor.ones([32, 512])

import numpy as np
a = nt.Tensor.from_numpy(np.random.randn(4, 4).astype(np.float32))

# Arithmetic
y = x + z
y = x * 2.0
y = x - z
y = x / 2.0

# Matrix multiply
w = nt.Tensor.randn([512, 256])
y = x.matmul(w)     # [32, 256]
y = x @ w           # same

# Reductions
s = x.sum()
m = x.mean(dim=1, keepdim=True)
mx = x.max(dim=-1)

# Shape ops
y = x.reshape([16, -1])
y = x.transpose(0, 1)
y = x.unsqueeze(0)
y = x.flatten(1)

# Device transfer
x_cpu = x.cpu()
np_arr = x.cpu().numpy()
x_gpu = nt.Tensor.from_numpy(np_arr, cuda=True)
```

---

## Autograd

```python
x = nt.Tensor.randn([4, 8])
x.requires_grad = True

w = nt.Tensor.randn([8, 4])
w.requires_grad = True

y = x.matmul(w)
loss = y.mean()
loss.backward()

print(x.grad)   # [4, 8]
print(w.grad)   # [8, 4]
```

---

## Neural Network

```python
import novatorch as nt

# Build a CNN for MNIST
model = nt.Sequential()
model.add(nt.Conv2d(1, 32, 3, padding=1))
model.add(nt.BatchNorm2d(32))
model.add(nt.ReLU())
model.add(nt.MaxPool2d(2))
model.add(nt.Flatten())
model.add(nt.Linear(32 * 14 * 14, 10))

model.cuda()
model.train()

x = nt.Tensor.randn([8, 1, 28, 28])
logits = model(x)           # [8, 10]

targets = nt.Tensor.zeros([8, 1])
criterion = nt.CrossEntropyLoss()
loss = criterion(logits, targets)
loss.backward()

optimizer = nt.AdamW(model, lr=1e-3, weight_decay=0.01)
optimizer.step()
optimizer.zero_grad()

print(f"Loss: {loss.item():.4f}")
print(f"Parameters: {model.num_parameters():,}")
```

---

## GPT / Transformer

```python
import novatorch as nt

cfg = nt.GPTConfig()
cfg.vocab_size  = 50257
cfg.max_seq_len = 1024
cfg.d_model     = 768
cfg.num_heads   = 12
cfg.num_layers  = 12
cfg.d_ff        = 3072
cfg.use_flash_attn = True   # FlashAttention-2

model = nt.GPT(cfg)
model.cuda()

print(f"Parameters: {model.num_params():,}")

tokens  = nt.Tensor.from_numpy(token_ids)    # [B, S]
targets = nt.Tensor.from_numpy(target_ids)
logits  = model(tokens)                       # [B, S, V]
loss    = model.compute_loss(logits, targets)
loss.backward()
```

---

## Training loop

```python
import novatorch as nt
from novatorch.data import MNISTDataset, DataLoader
from novatorch.optim import LinearWarmupCosineDecay

train_ds = MNISTDataset(root="./data", train=True, download=True)
loader   = DataLoader(train_ds, batch_size=64, shuffle=True,
                      device_str="cuda", num_prefetch=2)

model     = build_model()
optimizer = nt.AdamW(model, lr=3e-4, weight_decay=0.01)
scheduler = LinearWarmupCosineDecay(optimizer, warmup_steps=100, total_steps=5000)
criterion = nt.CrossEntropyLoss()

model.cuda()
model.train()

for epoch in range(5):
    for images, labels in loader:
        optimizer.zero_grad()
        logits = model(images)
        loss   = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        scheduler.step()
    print(f"Epoch {epoch+1} | Loss: {loss.item():.4f} | LR: {scheduler.get_last_lr():.2e}")
```

---

## JIT Kernel Compiler

```python
jit = nt.JITCompiler.instance()

x = nt.Tensor.randn([1024 * 1024])
b = nt.Tensor.ones([1024 * 1024]) * 0.5

# Fuse operations into a single kernel at runtime
out = jit.execute("relu(add(x, b))", {"x": x, "b": b})
out = jit.execute("gelu(mul(x, 2.0))", {"x": x})
# Compiled kernels are cached - repeat calls are free
```

Or use the convenience wrapper:

```python
from novatorch import jit as nt_jit

fused = nt_jit.compile("relu(add(x, b))")
out   = fused(x=x, b=b)
```

---

## Profiler

```python
import novatorch as nt
from novatorch import profiler_module as ntprof

with ntprof.profile():
    for images, labels in loader:
        logits = model(images)
        loss   = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        nt.Profiler.instance().record_step(loss.item(), optimizer.get_lr())

ntprof.report()
```

---

## Dashboard

```bash
pip install fastapi uvicorn websockets pynvml
python dashboard/server.py
```

Open **http://localhost:8000** to see live GPU metrics, training loss, throughput, and kernel timings.

---

## Next steps

- [Architecture overview](architecture.md)
- [API reference](api_reference.md)
- [Building from source](building.md)
- [Contributing](../CONTRIBUTING.md)
