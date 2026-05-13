"""
Train a tiny GPT language model using novatorch.

Trains on a simple synthetic character-level dataset.
Demonstrates: transformer, flash attention, AdamW, cosine LR schedule.

Usage:
    python examples/gpt_lm.py
"""
import sys, time, math
sys.path.insert(0, ".")

import numpy as np
import novatorch as tc
from novatorch import GPT, GPTConfig
from novatorch.optim.schedulers import LinearWarmupCosineDecay


def make_batch(text_ids: np.ndarray, block_size: int, batch_size: int,
               device_str: str = "cuda"):
    """Sample random contiguous blocks from text corpus."""
    n     = len(text_ids) - block_size
    idxs  = np.random.randint(0, n, size=batch_size)
    x_np  = np.stack([text_ids[i:i + block_size]     for i in idxs]).astype(np.float32)
    y_np  = np.stack([text_ids[i+1:i + block_size+1] for i in idxs]).astype(np.float32)

    if device_str == "cuda" and tc.cuda_available():
        x = tc.Tensor.from_numpy(x_np, cuda=True)
        y = tc.Tensor.from_numpy(y_np, cuda=True)
    else:
        x = tc.Tensor.from_numpy(x_np, cuda=False)
        y = tc.Tensor.from_numpy(y_np, cuda=False)
    return x, y


def main():
    print("=" * 60)
    print("novatorch - Tiny GPT Language Model Training")
    print("=" * 60)

    device_str = "cuda" if tc.cuda_available() else "cpu"
    print(f"Device: {device_str}")

    # ----------------------------------------------------------------
    # Synthetic character-level corpus
    # ----------------------------------------------------------------
    # Shakespeare-like text (truncated)
    corpus = (
        "To be or not to be that is the question "
        "Whether tis nobler in the mind to suffer "
        "The slings and arrows of outrageous fortune "
        "Or to take arms against a sea of troubles "
        "And by opposing end them To die to sleep "
        "No more and by a sleep to say we end "
        "The heartache and the thousand natural shocks "
        "That flesh is heir to tis a consummation "
        "Devoutly to be wished To die to sleep "
        "To sleep perchance to dream ay there is the rub "
    ) * 200  # Repeat to get decent corpus size

    # Character tokenization
    chars    = sorted(list(set(corpus)))
    vocab    = {c: i for i, c in enumerate(chars)}
    inv_vocab= {i: c for c, i in vocab.items()}
    vocab_size = len(chars)
    text_ids   = np.array([vocab[c] for c in corpus], dtype=np.int32)

    print(f"Corpus: {len(corpus)} chars | Vocab: {vocab_size}")

    # ----------------------------------------------------------------
    # Model config (nano-GPT: ~10M params)
    # ----------------------------------------------------------------
    cfg = GPTConfig()
    cfg.vocab_size  = vocab_size
    cfg.max_seq_len = 128
    cfg.d_model     = 256
    cfg.num_heads   = 8
    cfg.num_layers  = 6
    cfg.d_ff        = 1024
    cfg.dropout     = 0.1
    cfg.use_flash_attn = True  # Use FlashAttention kernel

    model = GPT(cfg)
    if device_str == "cuda":
        model.cuda()

    n_params = model.num_params()
    print(f"Model parameters: {n_params:,}")

    # ----------------------------------------------------------------
    # Training config
    # ----------------------------------------------------------------
    block_size   = 64
    batch_size   = 16
    max_iters    = 500
    eval_every   = 50
    lr           = 3e-4
    weight_decay = 0.1
    warmup_iters = 50

    optimizer = tc.AdamW(model, lr=lr, weight_decay=weight_decay)
    scheduler = LinearWarmupCosineDecay(optimizer, warmup_iters, max_iters, min_lr=lr * 0.1)

    # ----------------------------------------------------------------
    # Training loop
    # ----------------------------------------------------------------
    print(f"\nTraining: {max_iters} iters | block_size={block_size} | batch={batch_size}")
    print()

    tc.Profiler.instance().enable()
    t0       = time.time()
    losses   = []

    for iteration in range(max_iters):
        model.train()

        x, y = make_batch(text_ids, block_size, batch_size, device_str)
        optimizer.zero_grad()

        # Forward
        logits = model(x)                          # [B, S, V]
        loss   = model.compute_loss(logits, y)

        # Backward
        loss.backward()
        optimizer.step()
        scheduler.step()

        loss_val = loss.item()
        losses.append(loss_val)

        # Logging
        if iteration % 10 == 0:
            dt = time.time() - t0
            tokens_per_sec = (iteration + 1) * batch_size * block_size / max(dt, 1e-6)
            perplexity     = math.exp(min(loss_val, 100))
            print(f"iter {iteration:4d}/{max_iters} | "
                  f"loss {loss_val:.4f} | "
                  f"ppl {perplexity:.2f} | "
                  f"lr {scheduler.get_last_lr():.2e} | "
                  f"{tokens_per_sec:.0f} tok/s")

            tc.Profiler.instance().record_step(loss_val, optimizer.get_lr(), tokens_per_sec)

        # Evaluation: generate text
        if (iteration + 1) % eval_every == 0:
            model.eval()
            sample = generate(model, vocab, inv_vocab, device_str,
                               prompt="To be or", max_tokens=50)
            print(f"\n[Sample @ iter {iteration+1}]: {sample}\n")

    total_time = time.time() - t0
    print(f"\nTraining done: {total_time:.1f}s total")
    print(f"Final loss: {losses[-1]:.4f} | Perplexity: {math.exp(min(losses[-1], 100)):.2f}")

    # Final profiler report
    tc.Profiler.instance().print_report()

    # Generate final sample
    model.eval()
    print("\n--- Generated Text ---")
    print(generate(model, vocab, inv_vocab, device_str, "Whether tis", max_tokens=100))
    print()


def generate(model, vocab, inv_vocab, device_str, prompt, max_tokens=100,
             temperature=0.8, top_k=20):
    """Greedy / temperature sampling from GPT model."""
    ids = [vocab.get(c, 0) for c in prompt]
    block_size = model.config().max_seq_len

    for _ in range(max_tokens):
        # Use last block_size tokens as context
        ctx = ids[-block_size:]
        x   = np.array([ctx], dtype=np.float32)
        if device_str == "cuda":
            x_t = tc.Tensor.from_numpy(x, cuda=True)
        else:
            x_t = tc.Tensor.from_numpy(x, cuda=False)

        logits = model(x_t)  # [1, S, V]

        # Get last token logits
        if device_str == "cuda":
            logits_np = logits.cpu().numpy()
        else:
            logits_np = logits.numpy()

        last_logits = logits_np[0, -1, :] / temperature  # [V]

        # Top-k sampling
        if top_k > 0:
            top_idx = np.argsort(last_logits)[-top_k:]
            probs = np.exp(last_logits[top_idx] - last_logits[top_idx].max())
            probs /= probs.sum()
            next_id = np.random.choice(top_idx, p=probs)
        else:
            probs = np.exp(last_logits - last_logits.max())
            probs /= probs.sum()
            next_id = np.random.choice(len(probs), p=probs)

        ids.append(int(next_id))

    return "".join(inv_vocab.get(i, "?") for i in ids)


if __name__ == "__main__":
    main()
