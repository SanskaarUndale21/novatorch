"""
Train a small character-level GPT.

    python examples/gpt_lm.py --steps 500

By default it trains on a built-in snippet of text; pass --text to point at any
UTF-8 file. After training it samples a continuation from the model.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import novatorch as nt

SAMPLE_TEXT = (
    "the quick brown fox jumps over the lazy dog. "
    "pack my box with five dozen liquor jugs. "
    "how vexingly quick daft zebras jump! "
    "the five boxing wizards jump quickly. "
) * 40


class CharDataset:
    """Maps text to integer ids and yields (input, target) windows."""

    def __init__(self, text, block_size):
        self.chars = sorted(set(text))
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        self.itos = {i: c for c, i in self.stoi.items()}
        self.data = np.array([self.stoi[c] for c in text], dtype=np.int32)
        self.block_size = block_size

    @property
    def vocab_size(self):
        return len(self.chars)

    def batch(self, batch_size, rng):
        starts = rng.randint(0, len(self.data) - self.block_size - 1, batch_size)
        x = np.stack([self.data[s:s + self.block_size] for s in starts])
        y = np.stack([self.data[s + 1:s + 1 + self.block_size] for s in starts])
        return nt.tensor(x), nt.tensor(y)

    def decode(self, ids):
        return "".join(self.itos[int(i)] for i in ids)

    def encode(self, text):
        return np.array([self.stoi[c] for c in text if c in self.stoi], dtype=np.int32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", default=None, help="path to a UTF-8 training file")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--save", default="gpt_char.npz")
    args = parser.parse_args()

    if not nt.cuda_available():
        print("This example needs a CUDA GPU.")
        return 1

    text = SAMPLE_TEXT
    if args.text:
        with open(args.text, encoding="utf-8") as handle:
            text = handle.read()

    dataset = CharDataset(text, args.block_size)
    print(f"corpus: {len(text):,} characters, vocabulary: {dataset.vocab_size}")

    cfg = nt.GPTConfig()
    cfg.vocab_size = dataset.vocab_size
    cfg.max_seq_len = args.block_size
    cfg.d_model = args.d_model
    cfg.num_heads = args.heads
    cfg.num_layers = args.layers
    cfg.d_ff = 4 * args.d_model
    cfg.dropout = 0.1

    model = nt.GPT(cfg)
    print(f"model parameters: {model.num_params():,}")

    optimizer = nt.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = nt.optim.LinearWarmupCosineDecay(
        optimizer, warmup_steps=max(args.steps // 20, 1), total_steps=args.steps)

    rng = np.random.RandomState(0)
    start = time.time()
    for step in range(args.steps):
        x, y = dataset.batch(args.batch_size, rng)
        loss = model.compute_loss(x, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.clip_grad_norm(1.0)
        optimizer.step()
        scheduler.step()

        if step % 50 == 0 or step == args.steps - 1:
            nt.synchronize()
            tokens = (step + 1) * args.batch_size * args.block_size
            print(f"step {step:5d}  loss {loss.item():.4f}  "
                  f"lr {optimizer.get_lr():.2e}  "
                  f"{tokens / (time.time() - start):,.0f} tok/s")

    nt.save(model, args.save)
    print(f"saved weights to {args.save}")

    prompt = "the quick"
    context = nt.tensor(dataset.encode(prompt).reshape(1, -1))
    generated = model.generate(context, 120, temperature=0.8, top_k=10)
    print("\nsample:")
    print(dataset.decode(generated.numpy().ravel()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
