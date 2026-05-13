# API Reference

## Top-level (`import novatorch as nt`)

### Tensor

```python
# Factories
nt.Tensor.empty(shape, dtype=nt.DType.float32, device=Device.cuda())
nt.Tensor.zeros(shape, dtype=..., device=...)
nt.Tensor.ones(shape, dtype=..., device=...)
nt.Tensor.rand(shape, dtype=..., device=...)
nt.Tensor.randn(shape, dtype=..., device=...)
nt.Tensor.arange(start, stop, step=1.0, dtype=..., device=...)
nt.Tensor.from_numpy(array, cuda=True)
nt.Tensor.cat(tensors, dim=0)
nt.Tensor.stack(tensors, dim=0)

# Properties
t.shape       -> list[int]
t.dtype       -> DType
t.device      -> Device
t.ndim        -> int
t.numel       -> int
t.requires_grad  -> bool (settable)

# Math ops
t + other    t - other    t * other    t / other    -t
t.add(other, alpha=1.0)
t.sub(other, alpha=1.0)
t.mul(other)
t.div(other)
t.matmul(other)    t @ other
t.mm(other)        # 2D matmul
t.bmm(other)       # batched matmul [B, M, K] x [B, K, N]
t.pow(exp)
t.sqrt()
t.exp()
t.log()
t.abs()
t.neg()
t.clamp(min, max)

# Reductions
t.sum(dim=-1, keepdim=False)
t.mean(dim=-1, keepdim=False)
t.max(dim=-1, keepdim=False)
t.argmax(dim=-1)

# Shape
t.reshape(shape)
t.view(shape)
t.squeeze(dim=-1)
t.unsqueeze(dim)
t.flatten(start=0, end=-1)
t.transpose(dim0, dim1)
t.permute(dims)
t.contiguous()
t.expand(shape)
t.clone()

# Device / dtype
t.to(device_or_dtype)
t.cuda(idx=0)
t.cpu()
t.float()      # -> float32
t.half()       # -> float16

# In-place
t.fill_(value)
t.zero_()
t.copy_(other)

# Autograd
t.backward()
t.detach()
t.grad          # gradient tensor or None
t.zero_grad()   # zero this tensor's grad

# Conversion
t.numpy()       # must be on CPU
t.item()        # scalar value as Python float
```

### DType

```python
nt.DType.float32
nt.DType.float16
nt.DType.bfloat16
nt.DType.int32
nt.DType.int8
nt.DType.bool_
```

### Device

```python
nt.Device.cpu()
nt.Device.cuda(idx=0)
d.is_cuda()
d.is_cpu()
```

### Device management

```python
nt.set_device(idx)
nt.current_device() -> int
nt.synchronize()
nt.empty_cache(device=0)
nt.num_gpus() -> int
nt.cuda_available() -> bool
nt.cuda_memory_stats(device=0) -> dict
    # keys: current_bytes, peak_bytes, total_reserved, num_alloc

nt.device("cuda")      # -> Device.cuda(0)
nt.device("cuda:1")    # -> Device.cuda(1)
nt.device("cpu")       # -> Device.cpu()

nt.manual_seed(seed)
```

---

## nn (`novatorch.nn` / top-level `nt.*`)

### Module (base class)

```python
m.forward(x) -> Tensor
m(x)         -> Tensor           # calls forward
m.parameters() -> list[Tensor]
m.zero_grad()
m.train(mode=True)
m.eval()
m.to(device)
m.cuda(idx=0)
m.cpu()
m.num_parameters() -> int
```

### Layers

```python
nt.Linear(in_features, out_features, bias=True)
nt.Conv2d(in_channels, out_channels, kernel_size,
          stride=1, padding=0, dilation=1, groups=1, bias=True)
nt.Embedding(num_embeddings, embedding_dim, padding_idx=-1, max_norm=0.0)
```

### Normalization

```python
nt.LayerNorm(normalized_shape, eps=1e-5, elementwise_affine=True)
nt.BatchNorm2d(num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True)
nt.RMSNorm(dim, eps=1e-6)
```

### Activations

```python
nt.ReLU(inplace=False)
nt.GELU()
nt.SiLU()
nt.Sigmoid()
nt.Tanh()
nt.LeakyReLU(negative_slope=0.01)
nt.Softmax(dim=-1)
nt.LogSoftmax(dim=-1)
nt.Dropout(p=0.5)
nt.Flatten(start_dim=1, end_dim=-1)
```

### Pooling

```python
nt.MaxPool2d(kernel_size, stride=-1, padding=0)
nt.AvgPool2d(kernel_size, stride=-1, padding=0)
```

### Container

```python
nt.Sequential()
s.add(module) -> self
s(x) -> Tensor
len(s)
```

### Loss

```python
nt.MSELoss()(pred, target) -> Tensor
nt.CrossEntropyLoss(label_smoothing=0.0)(logits, targets) -> Tensor
nt.BCEWithLogitsLoss()(pred, target) -> Tensor
```

### Functional (`nt.functional`)

```python
nt.functional.relu(x)
nt.functional.sigmoid(x)
nt.functional.tanh(x)
nt.functional.gelu(x)
nt.functional.silu(x)
nt.functional.leaky_relu(x, neg_slope=0.01)
nt.functional.softmax(x, dim=-1)
nt.functional.log_softmax(x, dim=-1)
nt.functional.dropout(x, p=0.5, training=True)
```

### Python-level composites (`novatorch.nn`)

```python
from novatorch.nn import ResidualBlock, ConvBnRelu, MLPBlock

ResidualBlock(channels, kernel_size=3)
ConvBnRelu(in_ch, out_ch, kernel_size, stride=1, padding=0)
MLPBlock(d_in, d_hidden, d_out, dropout=0.1)
```

---

## Optimizers (`nt.*`)

```python
nt.SGD(model, lr, momentum=0.0, weight_decay=0.0, nesterov=False)
nt.Adam(model, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0)
nt.AdamW(model, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.01)

# All optimizers
opt.step()
opt.zero_grad()
opt.get_lr() -> float
opt.set_lr(lr)
```

### LR schedulers (`novatorch.optim`)

```python
from novatorch.optim import StepLR, CosineAnnealingLR, LinearWarmupCosineDecay, OneCycleLR

StepLR(optimizer, step_size, gamma=0.1)
CosineAnnealingLR(optimizer, T_max, eta_min=0.0)
LinearWarmupCosineDecay(optimizer, warmup_steps, total_steps, min_lr=0.0)
OneCycleLR(optimizer, max_lr, total_steps, pct_start=0.3)

# All schedulers
sched.step()
sched.get_lr() -> float
sched.get_last_lr() -> float
```

---

## Transformer (`nt.*`)

```python
nt.MultiHeadAttention(embed_dim, num_heads, dropout=0.0, bias=True, use_flash=True)
mha(x, causal=False) -> Tensor    # x: [B, T, C]

nt.TransformerEncoderLayer(d_model, nhead, d_ff=2048, dropout=0.1, use_flash=True)
layer(x) -> Tensor

cfg = nt.GPTConfig()
cfg.vocab_size   = 50257
cfg.max_seq_len  = 1024
cfg.d_model      = 768
cfg.num_heads    = 12
cfg.num_layers   = 12
cfg.d_ff         = 3072
cfg.dropout      = 0.1
cfg.use_flash_attn = True

model = nt.GPT(cfg)
model(tokens) -> Tensor                    # [B, S, V]
model.compute_loss(logits, targets) -> Tensor
model.num_params() -> int
model.config -> GPTConfig
```

---

## JIT Compiler

```python
jit = nt.JITCompiler.instance()
out = jit.execute(expr_string, inputs_dict)

# Supported ops in expression DSL:
# relu, gelu, silu, sigmoid, tanh
# add(a, b), mul(a, b), sub(a, b), div(a, b)
# Scalars can be embedded: mul(x, 2.0)

# Convenience wrappers (novatorch.jit)
from novatorch import jit as nt_jit
out    = nt_jit.execute("relu(add(x, b))", x=x, b=b)
kernel = nt_jit.compile("gelu(mul(x, 2.0))")
out    = kernel(x=x)
```

---

## Profiler

```python
prof = nt.Profiler.instance()
prof.enable()
prof.disable()
prof.reset()
prof.record_step(loss, lr, throughput=0.0)
prof.step_records() -> list[dict]   # loss, lr, throughput, timestamp
prof.to_json() -> str
prof.print_report()
prof.sample_gpu(device_id=0) -> GPUMetrics

# Context manager (novatorch.profiler_module)
from novatorch import profiler_module as ntprof
with ntprof.profile():
    ...
ntprof.report()
data = ntprof.to_dict()
```

---

## Data (`novatorch.data`)

```python
from novatorch.data import DataLoader, Dataset, TensorDataset
from novatorch.data import MNISTDataset, CIFAR10Dataset, RandomDataset

MNISTDataset(root="./data/mnist", train=True, download=True, normalize=True)
CIFAR10Dataset(root="./data/cifar10", train=True, download=True, normalize=True)
RandomDataset(num_samples=1000, input_shape=(3,32,32), num_classes=10, seed=42)
TensorDataset(*arrays)

DataLoader(dataset, batch_size=32, shuffle=True, drop_last=False,
           num_prefetch=2, device_str="cuda")
# Yields batches as nt.Tensor (on CUDA if device_str starts with "cuda")
```
