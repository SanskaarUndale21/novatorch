#pragma once
#include <cmath>
#include <memory>
#include "../nn/module.h"
#include "../nn/layers/linear.h"
#include "../nn/layers/normalization.h"
#include "../nn/activations/activations.h"
#include "../core/ops.h"

namespace novatorch {
namespace transformer {

// ---------------------------------------------------------------
// Multi-head self attention with a fused QKV projection.
// Input/output: [batch, seq, embed_dim]
// ---------------------------------------------------------------
class MultiHeadAttention : public nn::Module {
public:
    MultiHeadAttention(int embed_dim, int num_heads, float dropout = 0.f,
                       bool bias = true, bool use_flash = true)
        : embed_dim_(embed_dim), num_heads_(num_heads),
          head_dim_(embed_dim / num_heads), dropout_(dropout), use_flash_(use_flash) {
        if (embed_dim % num_heads)
            throw std::runtime_error("MultiHeadAttention: embed_dim must be divisible by num_heads");
        qkv_  = register_module("qkv",  std::make_shared<nn::Linear>(embed_dim, 3 * embed_dim, bias));
        proj_ = register_module("proj", std::make_shared<nn::Linear>(embed_dim, embed_dim, bias));
    }

    Tensor forward(const Tensor& x) override { return forward(x, false); }

    Tensor forward(const Tensor& x, bool causal) {
        if (x.ndim() != 3)
            throw std::runtime_error("MultiHeadAttention: expected [batch, seq, embed]");
        const int64_t B = x.size(0), T = x.size(1), E = x.size(2);
        if (E != embed_dim_)
            throw std::runtime_error("MultiHeadAttention: embedding size mismatch");

        Tensor qkv = qkv_->forward(x);                       // [B, T, 3E]
        Tensor q = split_heads(qkv.narrow(2, 0,          embed_dim_), B, T);
        Tensor k = split_heads(qkv.narrow(2, embed_dim_, embed_dim_), B, T);
        Tensor v = split_heads(qkv.narrow(2, 2 * embed_dim_, embed_dim_), B, T);

        Tensor out = ops::scaled_dot_product_attention(
            q, k, v, causal, dropout_, is_training());       // [B, H, T, hd]

        out = out.permute({0, 2, 1, 3}).reshape({B, T, E});
        return proj_->forward(out);
    }

    int embed_dim() const { return embed_dim_; }
    int num_heads() const { return num_heads_; }
    std::string name() const override {
        return "MultiHeadAttention(dim=" + std::to_string(embed_dim_) +
               ", heads=" + std::to_string(num_heads_) + ")";
    }

private:
    Tensor split_heads(const Tensor& t, int64_t B, int64_t T) const {
        return t.reshape({B, T, static_cast<int64_t>(num_heads_),
                          static_cast<int64_t>(head_dim_)}).permute({0, 2, 1, 3});
    }

    int   embed_dim_, num_heads_, head_dim_;
    float dropout_;
    bool  use_flash_;
    std::shared_ptr<nn::Linear> qkv_, proj_;
};

// ---------------------------------------------------------------
// Position-wise feed forward network
// ---------------------------------------------------------------
class FeedForward : public nn::Module {
public:
    FeedForward(int d_model, int d_ff, float dropout = 0.1f)
        : dropout_(dropout) {
        fc1_ = register_module("fc1", std::make_shared<nn::Linear>(d_model, d_ff));
        fc2_ = register_module("fc2", std::make_shared<nn::Linear>(d_ff, d_model));
    }

    Tensor forward(const Tensor& x) override {
        Tensor h = ops::gelu(fc1_->forward(x));
        h = ops::dropout(h, dropout_, is_training());
        return fc2_->forward(h);
    }
    std::string name() const override { return "FeedForward"; }

private:
    float dropout_;
    std::shared_ptr<nn::Linear> fc1_, fc2_;
};

// ---------------------------------------------------------------
// Pre-norm transformer block
// ---------------------------------------------------------------
class TransformerBlock : public nn::Module {
public:
    TransformerBlock(int d_model, int nhead, int d_ff = 0, float dropout = 0.1f,
                     bool causal = true, bool use_flash = true)
        : dropout_(dropout), causal_(causal) {
        if (d_ff <= 0) d_ff = 4 * d_model;
        ln1_  = register_module("ln1",  std::make_shared<nn::LayerNorm>(d_model));
        attn_ = register_module("attn", std::make_shared<MultiHeadAttention>(
                                            d_model, nhead, dropout, true, use_flash));
        ln2_  = register_module("ln2",  std::make_shared<nn::LayerNorm>(d_model));
        ff_   = register_module("ff",   std::make_shared<FeedForward>(d_model, d_ff, dropout));
    }

    Tensor forward(const Tensor& x) override {
        Tensor h = x.add(ops::dropout(attn_->forward(ln1_->forward(x), causal_),
                                      dropout_, is_training()));
        return h.add(ops::dropout(ff_->forward(ln2_->forward(h)), dropout_, is_training()));
    }
    std::string name() const override { return "TransformerBlock"; }

private:
    float dropout_;
    bool  causal_;
    std::shared_ptr<nn::LayerNorm>        ln1_, ln2_;
    std::shared_ptr<MultiHeadAttention>   attn_;
    std::shared_ptr<FeedForward>          ff_;
};

// Bidirectional (non-causal) encoder layer
class TransformerEncoderLayer : public nn::Module {
public:
    TransformerEncoderLayer(int d_model, int nhead, int d_ff = 2048,
                            float dropout = 0.1f, bool use_flash = true) {
        block_ = register_module("block", std::make_shared<TransformerBlock>(
                                              d_model, nhead, d_ff, dropout, false, use_flash));
    }
    Tensor forward(const Tensor& x) override { return block_->forward(x); }
    std::string name() const override { return "TransformerEncoderLayer"; }

private:
    std::shared_ptr<TransformerBlock> block_;
};

} // namespace transformer
} // namespace novatorch
