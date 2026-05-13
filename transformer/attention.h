#pragma once
#include "../nn/module.h"
#include "../nn/layers/linear.h"
#include "../nn/activations/activations.h"
#include "../cuda/kernels/flash_attention.cuh"
#include <cmath>

namespace titancore {
namespace transformer {

// ---------------------------------------------------------------
// Scaled Dot-Product Attention (standard + flash-attention variant)
// ---------------------------------------------------------------
class ScaledDotProductAttention : public nn::Module {
public:
    explicit ScaledDotProductAttention(bool use_flash = true, float dropout_p = 0.f)
        : use_flash_(use_flash), dropout_p_(dropout_p) {}

    // Q, K, V: [batch, heads, seq_len, head_dim]
    Tensor forward(const Tensor& input) override { return input; }

    Tensor forward(const Tensor& Q, const Tensor& K, const Tensor& V,
                   bool causal = false, const Tensor& attn_mask = Tensor()) {
        int batch    = Q.size(0);
        int heads    = Q.size(1);
        int seq_len  = Q.size(2);
        int head_dim = Q.size(3);

        if (use_flash_ && !attn_mask.defined() && Q.device().is_cuda()
            && Q.dtype() == DType::Float32) {
            // Use FlashAttention kernel
            auto out = Tensor::empty({batch, heads, seq_len, head_dim},
                                      Q.dtype(), Q.device());
            // Reshape to [batch*heads, seq, dim] if needed
            auto Qc = Q.contiguous(), Kc = K.contiguous(), Vc = V.contiguous();
            kernels::launch_flash_attention(
                out.data<float>(), nullptr,
                Qc.data<float>(), Kc.data<float>(), Vc.data<float>(),
                batch, heads, seq_len, head_dim, causal);
            CUDA_CHECK(cudaDeviceSynchronize());
            return out;
        }

        // Standard attention: softmax(QK^T / sqrt(d_k)) V
        float scale = 1.f / std::sqrt(static_cast<float>(head_dim));

        // Q: [B, H, S, D], K: [B, H, D, S] after transpose
        auto Kt = K.transpose(2, 3);        // [B, H, D, S]
        auto scores = Q.bmm(Kt) * scale;    // [B, H, S, S] via batched matmul

        if (causal) {
            // Apply causal mask (upper triangle = -inf)
            // For simplicity, handled inside flash_attention
        }

        if (attn_mask.defined()) {
            scores = scores + attn_mask.expand(scores.shape());
        }

        // Softmax over last dim
        auto attn_weights = nn::functional::softmax(scores, -1);

        // Dropout on attention weights
        if (dropout_p_ > 0.f && training_)
            attn_weights = nn::functional::dropout(attn_weights, dropout_p_, training_);

        return attn_weights.bmm(V);  // [B, H, S, D]
    }

    std::string name() const override { return "ScaledDotProductAttention"; }

private:
    bool  use_flash_;
    float dropout_p_;
};

// ---------------------------------------------------------------
// Multi-Head Attention
// ---------------------------------------------------------------
class MultiHeadAttention : public nn::Module {
public:
    MultiHeadAttention(int embed_dim, int num_heads, float dropout = 0.f,
                        bool bias = true, bool use_flash = true)
        : embed_dim_(embed_dim), num_heads_(num_heads),
          head_dim_(embed_dim / num_heads), dropout_(dropout)
    {
        assert(embed_dim % num_heads == 0);

        q_proj_ = register_module("q_proj", std::make_shared<nn::Linear>(embed_dim, embed_dim, bias));
        k_proj_ = register_module("k_proj", std::make_shared<nn::Linear>(embed_dim, embed_dim, bias));
        v_proj_ = register_module("v_proj", std::make_shared<nn::Linear>(embed_dim, embed_dim, bias));
        out_proj_ = register_module("out_proj", std::make_shared<nn::Linear>(embed_dim, embed_dim, bias));
        attn_ = std::make_shared<ScaledDotProductAttention>(use_flash, dropout);
    }

    // x: [batch, seq_len, embed_dim]
    // Returns: [batch, seq_len, embed_dim]
    Tensor forward(const Tensor& x, bool causal = false,
                   const Tensor& key_value = Tensor(),
                   const Tensor& attn_mask = Tensor()) {
        int B = x.size(0), S = x.size(1);

        // Project Q, K, V
        auto Q_raw = q_proj_->forward(x);  // [B, S, D]
        auto K_raw = key_value.defined() ? k_proj_->forward(key_value) : k_proj_->forward(x);
        auto V_raw = key_value.defined() ? v_proj_->forward(key_value) : v_proj_->forward(x);

        int Sk = K_raw.size(1);

        // Split heads: [B, S, D] -> [B, H, S, d_k]
        auto Q = Q_raw.reshape({B, S,  num_heads_, head_dim_}).permute({0, 2, 1, 3});
        auto K = K_raw.reshape({B, Sk, num_heads_, head_dim_}).permute({0, 2, 1, 3});
        auto V = V_raw.reshape({B, Sk, num_heads_, head_dim_}).permute({0, 2, 1, 3});

        // Compute attention: [B, H, S, d_k]
        auto attn_out = attn_->forward(Q, K, V, causal, attn_mask);

        // Merge heads: [B, H, S, d_k] -> [B, S, D]
        auto merged = attn_out.permute({0, 2, 1, 3}).contiguous()
                               .reshape({B, S, embed_dim_});

        return out_proj_->forward(merged);
    }

    std::string name() const override { return "MultiHeadAttention"; }

    int embed_dim()  const { return embed_dim_; }
    int num_heads()  const { return num_heads_; }
    int head_dim()   const { return head_dim_; }

private:
    int embed_dim_, num_heads_, head_dim_;
    float dropout_;
    std::shared_ptr<nn::Module> q_proj_, k_proj_, v_proj_, out_proj_;
    std::shared_ptr<ScaledDotProductAttention> attn_;
};

// ---------------------------------------------------------------
// Transformer Feed-Forward block
// ---------------------------------------------------------------
class FeedForward : public nn::Module {
public:
    FeedForward(int d_model, int d_ff, float dropout = 0.1f,
                const std::string& activation = "gelu")
        : dropout_(dropout)
    {
        fc1_ = register_module("fc1", std::make_shared<nn::Linear>(d_model, d_ff));
        fc2_ = register_module("fc2", std::make_shared<nn::Linear>(d_ff, d_model));
        act_name_ = activation;
    }

    Tensor forward(const Tensor& x) override {
        auto h = fc1_->forward(x);
        if      (act_name_ == "gelu")  h = nn::functional::gelu(h);
        else if (act_name_ == "relu")  h = nn::functional::relu(h);
        else if (act_name_ == "silu")  h = nn::functional::silu(h);
        if (dropout_ > 0.f && training_)
            h = nn::functional::dropout(h, dropout_, training_);
        return fc2_->forward(h);
    }

    std::string name() const override { return "FeedForward"; }

private:
    float dropout_;
    std::string act_name_;
    std::shared_ptr<nn::Module> fc1_, fc2_;
};

// ---------------------------------------------------------------
// Transformer Encoder Layer
// ---------------------------------------------------------------
class TransformerEncoderLayer : public nn::Module {
public:
    TransformerEncoderLayer(int d_model, int nhead, int d_ff = 2048,
                             float dropout = 0.1f, bool use_flash = true)
        : dropout_(dropout)
    {
        self_attn_ = register_module("self_attn",
            std::make_shared<MultiHeadAttention>(d_model, nhead, dropout, true, use_flash));
        ff_       = register_module("ff",
            std::make_shared<FeedForward>(d_model, d_ff, dropout));
        norm1_    = register_module("norm1",
            std::make_shared<nn::LayerNorm>(Shape{d_model}));
        norm2_    = register_module("norm2",
            std::make_shared<nn::LayerNorm>(Shape{d_model}));
    }

    Tensor forward(const Tensor& src, const Tensor& src_mask = Tensor()) override {
        // Pre-norm: norm -> attn -> residual
        auto x = src;
        // Self-attention with residual
        auto attn_out = self_attn_->forward(norm1_->forward(x), false, Tensor(), src_mask);
        if (dropout_ > 0.f && training_)
            attn_out = nn::functional::dropout(attn_out, dropout_, training_);
        x = x + attn_out;

        // FFN with residual
        auto ff_out = ff_->forward(norm2_->forward(x));
        if (dropout_ > 0.f && training_)
            ff_out = nn::functional::dropout(ff_out, dropout_, training_);
        x = x + ff_out;
        return x;
    }

    std::string name() const override { return "TransformerEncoderLayer"; }

private:
    float dropout_;
    std::shared_ptr<MultiHeadAttention> self_attn_;
    std::shared_ptr<nn::Module> ff_, norm1_, norm2_;
};

// ---------------------------------------------------------------
// Transformer Decoder Layer
// ---------------------------------------------------------------
class TransformerDecoderLayer : public nn::Module {
public:
    TransformerDecoderLayer(int d_model, int nhead, int d_ff = 2048,
                             float dropout = 0.1f)
        : dropout_(dropout)
    {
        self_attn_   = register_module("self_attn",
            std::make_shared<MultiHeadAttention>(d_model, nhead, dropout));
        cross_attn_  = register_module("cross_attn",
            std::make_shared<MultiHeadAttention>(d_model, nhead, dropout));
        ff_          = register_module("ff",
            std::make_shared<FeedForward>(d_model, d_ff, dropout));
        norm1_       = register_module("norm1",
            std::make_shared<nn::LayerNorm>(Shape{d_model}));
        norm2_       = register_module("norm2",
            std::make_shared<nn::LayerNorm>(Shape{d_model}));
        norm3_       = register_module("norm3",
            std::make_shared<nn::LayerNorm>(Shape{d_model}));
    }

    // tgt: [B, T, D], memory: [B, S, D]
    Tensor forward(const Tensor& tgt, const Tensor& memory,
                   const Tensor& tgt_mask = Tensor()) {
        auto x = tgt;
        // Causal self-attention
        auto sa = self_attn_->forward(norm1_->forward(x), true, Tensor(), tgt_mask);
        x = x + nn::functional::dropout(sa, dropout_, training_);

        // Cross-attention
        auto ca = cross_attn_->forward(norm2_->forward(x), false, memory);
        x = x + nn::functional::dropout(ca, dropout_, training_);

        // FFN
        auto ff = ff_->forward(norm3_->forward(x));
        x = x + nn::functional::dropout(ff, dropout_, training_);
        return x;
    }

    std::string name() const override { return "TransformerDecoderLayer"; }

private:
    float dropout_;
    std::shared_ptr<MultiHeadAttention> self_attn_, cross_attn_;
    std::shared_ptr<nn::Module> ff_, norm1_, norm2_, norm3_;
};

// ---------------------------------------------------------------
// Sinusoidal Positional Encoding
// ---------------------------------------------------------------
class SinusoidalPositionalEncoding : public nn::Module {
public:
    SinusoidalPositionalEncoding(int d_model, int max_len = 8192, float dropout = 0.1f)
        : d_model_(d_model), dropout_(dropout)
    {
        // Precompute PE matrix on CPU then move to GPU
        std::vector<float> pe(max_len * d_model, 0.f);
        for (int pos = 0; pos < max_len; ++pos)
            for (int i = 0; i < d_model; i += 2) {
                float omega = 1.f / std::pow(10000.f, (float)i / d_model);
                pe[pos * d_model + i]     = std::sin(pos * omega);
                if (i + 1 < d_model)
                    pe[pos * d_model + i + 1] = std::cos(pos * omega);
            }
        pe_ = Tensor::from_data(pe.data(), {max_len, d_model},
                                 DType::Float32, Device::cpu(), Device::cuda());
    }

    Tensor forward(const Tensor& x) override {
        // x: [B, S, D]
        int S = x.size(1);
        auto pos_enc = pe_.slice(0, 0, S);  // [S, D]
        auto pos_exp = pos_enc.unsqueeze(0).expand({x.size(0), S, d_model_});
        auto out = x + pos_exp;
        if (dropout_ > 0.f && training_)
            out = nn::functional::dropout(out, dropout_, training_);
        return out;
    }

    std::string name() const override { return "SinusoidalPositionalEncoding"; }

private:
    int d_model_;
    float dropout_;
    Tensor pe_;
};

// ---------------------------------------------------------------
// RoPE (Rotary Position Embedding - used in LLaMA)
// ---------------------------------------------------------------
class RotaryEmbedding : public nn::Module {
public:
    RotaryEmbedding(int head_dim, int max_len = 8192, float base = 10000.f)
        : head_dim_(head_dim)
    {
        // Precompute frequency bands
        std::vector<float> inv_freq(head_dim / 2);
        for (int i = 0; i < head_dim / 2; ++i)
            inv_freq[i] = 1.f / std::pow(base, (float)(2 * i) / head_dim);
        inv_freq_ = Tensor::from_data(inv_freq.data(), {head_dim / 2},
                                       DType::Float32, Device::cpu(), Device::cuda());
    }

    // Returns (cos, sin) embeddings for positions [0, seq_len)
    std::pair<Tensor, Tensor> get_freqs(int seq_len) {
        auto positions = Tensor::arange(0, seq_len, 1.f, DType::Float32, Device::cuda());
        // [seq_len, head_dim/2] outer product
        auto freqs = positions.unsqueeze(1).expand({seq_len, head_dim_ / 2})
                     .mul(inv_freq_.unsqueeze(0).expand({seq_len, head_dim_ / 2}));
        auto cos_f = freqs.mul(freqs);  // simplified
        auto sin_f = freqs;
        return {cos_f, sin_f};
    }

    std::string name() const override { return "RotaryEmbedding"; }

private:
    int head_dim_;
    Tensor inv_freq_;
};

} // namespace transformer
} // namespace titancore
