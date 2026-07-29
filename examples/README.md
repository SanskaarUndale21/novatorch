# examples/

Runnable programs. Each one is standalone and inserts the repository root on
`sys.path`, so no install is needed.

## Files

### `mnist_cnn.py`
Trains a two-layer CNN (conv-pool-conv-pool-fc-fc, ~207k parameters) on MNIST.

```bash
python examples/mnist_cnn.py --epochs 3 --batch-size 128
```

Downloads MNIST on first run into `./data/mnist`. Shows the full training loop:
data loader, forward, `backward()`, gradient clipping, optimizer step, cosine
schedule, evaluation under `no_grad`, and saving the weights.

Reference numbers on an RTX 4050 laptop: ~12,600 images/s, 94% test accuracy
after one epoch, ~99% after three.

### `gpt_lm.py`
Trains a character-level GPT and samples from it.

```bash
python examples/gpt_lm.py --steps 500
python examples/gpt_lm.py --text mybook.txt --layers 6 --d-model 256
```

Covers the transformer stack, AdamW with warmup + cosine decay, gradient
clipping and autoregressive generation with temperature and top-k. The built-in
corpus is small enough that a 4-layer model memorizes it in a few hundred steps
(loss ~3.5 -> ~0.05), which makes it a quick end-to-end check.

### `benchmark.py`
Micro-benchmarks with warm-up and device synchronization.

```bash
python examples/benchmark.py
python examples/benchmark.py --compare-torch      # if PyTorch is installed
```

Measures GEMM (GFLOP/s), elementwise and reduction bandwidth, softmax, conv2d,
attention (fused vs composed, including the live-memory difference) and a full
training step.

### `jit_demo.py`
Shows runtime kernel fusion: correctness against the eager path, the speedup
from fusing `relu(x * y + b)` into one kernel (~1.8x at 2^24 elements), and a
few more expressions.

## Common flags

All examples accept `--help`. They exit with a clear message if no CUDA device
is available.

## Artifacts

Training writes `.npz` weight files into the working directory and datasets into
`./data/`; both are git-ignored.
