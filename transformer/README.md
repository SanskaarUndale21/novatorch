# transformer/

Attention and the GPT architecture, built entirely from `nn` layers and `ops::`
functions.

## Files

### `attention.h`

- **`MultiHeadAttention(embed_dim, num_heads, dropout = 0, bias = true,
  use_flash = true)`**
  Input and output `[batch, seq, embed_dim]`.
  One fused `Linear(embed_dim, 3 * embed_dim)` produces Q, K and V in a single
  GEMM; they are split with `narrow`, reshaped to `[B, heads, seq, head_dim]`
  and passed to `ops::scaled_dot_product_attention`, which
  - uses the fused FlashAttention kernel when no gradient is needed and
    `head_dim <= 64`, and
  - otherwise runs the differentiable `matmul -> mask -> softmax -> matmul`
    path.
  Causal masking is applied as an additive `-inf` mask so the gradient through
  masked positions is exactly zero. `forward(x, causal)` selects the mode.

- **`FeedForward(d_model, d_ff, dropout)`** - `Linear -> GELU -> Dropout ->
  Linear`.

- **`TransformerBlock(d_model, nhead, d_ff = 4*d_model, dropout = 0.1,
  causal = true, use_flash = true)`** - pre-norm residual block:
  `x + Dropout(Attn(LN(x)))` then `h + Dropout(FF(LN(h)))`. Pre-norm is what
  makes deep stacks trainable without a warmup-heavy schedule.

- **`TransformerEncoderLayer(d_model, nhead, d_ff = 2048, dropout = 0.1)`** -
  the same block with `causal = false`.

### `gpt.h`

- **`GPTConfig`** - `vocab_size`, `max_seq_len`, `d_model`, `num_heads`,
  `num_layers`, `d_ff`, `dropout`, `use_flash_attn`.

- **`GPT(config)`** - token embedding + learned positional embedding, a
  `ModuleList` of causal `TransformerBlock`s, a final LayerNorm and an unbiased
  output projection. `forward(tokens)` takes int32 `[batch, seq]` and returns
  `[batch, seq, vocab]`.

- **`compute_loss(tokens, targets)`** - flattens to `[batch*seq, vocab]` and
  applies cross entropy. For next-token prediction pass `targets` shifted one
  position left.

- **`generate(tokens, max_new_tokens, temperature = 1.0, top_k = 0)`** -
  autoregressive sampling under a no-grad guard and in eval mode (dropout off),
  cropping the context to `max_seq_len`. `temperature = 0` is greedy;
  `top_k > 0` restricts sampling to the k most likely tokens.

## Shapes

```
tokens          [B, T]              int32
token+pos emb   [B, T, D]
per block:
  qkv           [B, T, 3D]
  q, k, v       [B, H, T, D/H]
  scores        [B, H, T, T]        (composed path only)
  out           [B, T, D]
logits          [B, T, vocab]
```

## Example

```python
cfg = nt.GPTConfig()
cfg.vocab_size, cfg.max_seq_len = 65, 128
cfg.d_model, cfg.num_heads, cfg.num_layers, cfg.d_ff = 256, 8, 6, 1024
model = nt.GPT(cfg)

loss = model.compute_loss(x, y)
loss.backward()
```

`examples/gpt_lm.py` trains a character-level model end to end.
