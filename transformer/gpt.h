#pragma once
#include "attention.h"
#include "../nn/layers/embedding.h"
#include "../nn/layers/normalization.h"
#include "../nn/layers/linear.h"

namespace novatorch {
namespace transformer {

// ---------------------------------------------------------------
// GPT Block (Decoder-only transformer layer)
// ---------------------------------------------------------------
class GPTBlock : public nn::Module {
public:
    GPTBlock(int d_model, int nhead, int d_ff, float dropout = 0.1f, bool use_flash = true)
    {
        attn_  = register_module("attn",  std::make_shared<MultiHeadAttention>(
                                     d_model, nhead, dropout, true, use_flash));
        ff_    = register_module("ff",    std::make_shared<FeedForward>(d_model, d_ff, dropout));
        norm1_ = register_module("norm1", std::make_shared<nn::RMSNorm>(d_model));
        norm2_ = register_module("norm2", std::make_shared<nn::RMSNorm>(d_model));
        drop_  = dropout;
    }

    Tensor forward(const Tensor& x) override {
        // Pre-norm (RMSNorm before each sub-layer)
        auto h = attn_->forward(norm1_->forward(x), true);  // causal
        if (drop_ > 0.f && training_)
            h = nn::functional::dropout(h, drop_, training_);
        auto x1 = x + h;

        auto h2 = ff_->forward(norm2_->forward(x1));
        if (drop_ > 0.f && training_)
            h2 = nn::functional::dropout(h2, drop_, training_);
        return x1 + h2;
    }

    std::string name() const override { return "GPTBlock"; }

private:
    float drop_;
    std::shared_ptr<MultiHeadAttention> attn_;
    std::shared_ptr<nn::Module> ff_, norm1_, norm2_;
};

// ---------------------------------------------------------------
// GPT Model (nano-GPT style)
// ---------------------------------------------------------------
struct GPTConfig {
    int vocab_size      = 50257;
    int max_seq_len     = 1024;
    int d_model         = 768;
    int num_heads       = 12;
    int num_layers      = 12;
    int d_ff            = 3072;   // 4 * d_model
    float dropout       = 0.1f;
    bool use_flash_attn = true;
};

class GPT : public nn::Module {
public:
    explicit GPT(const GPTConfig& cfg) : cfg_(cfg) {
        tok_emb_ = register_module("tok_emb",
            std::make_shared<nn::Embedding>(cfg.vocab_size, cfg.d_model));
        pos_emb_ = register_module("pos_emb",
            std::make_shared<nn::Embedding>(cfg.max_seq_len, cfg.d_model));
        drop_    = std::make_shared<nn::Dropout>(cfg.dropout);

        blocks_ = std::make_shared<nn::ModuleList>();
        for (int i = 0; i < cfg.num_layers; ++i) {
            auto block = std::make_shared<GPTBlock>(
                cfg.d_model, cfg.num_heads, cfg.d_ff, cfg.dropout, cfg.use_flash_attn);
            blocks_->append(block);
            register_module("block_" + std::to_string(i), block);
        }

        norm_f_  = register_module("norm_f",
            std::make_shared<nn::RMSNorm>(cfg.d_model));
        lm_head_ = register_module("lm_head",
            std::make_shared<nn::Linear>(cfg.d_model, cfg.vocab_size, false));
    }

    // input: [B, S] (integer token ids as float)
    // returns: [B, S, vocab_size] logits
    Tensor forward(const Tensor& idx) override {
        int B = idx.size(0);
        int S = idx.size(1);

        // Token + position embeddings
        auto tok = tok_emb_->forward(idx);  // [B, S, d_model]

        // Positions: [0, 1, ..., S-1]
        auto pos_ids = Tensor::arange(0, S, 1.f, DType::Float32, idx.device());
        pos_ids = pos_ids.unsqueeze(0).expand({B, S});
        auto pos = pos_emb_->forward(pos_ids);  // [B, S, d_model]

        auto x = nn::functional::dropout(tok + pos, cfg_.dropout, training_);

        // Transformer blocks
        for (int i = 0; i < cfg_.num_layers; ++i)
            x = (*blocks_)[i].forward(x);

        // Final norm + head
        x = norm_f_->forward(x);
        auto logits = lm_head_->forward(x);  // [B, S, vocab_size]
        return logits;
    }

    // Language model loss
    Tensor compute_loss(const Tensor& logits, const Tensor& targets) {
        // logits: [B, S, V], targets: [B, S]
        int B = logits.size(0), S = logits.size(1), V = logits.size(2);
        auto logits_2d  = logits.reshape({B * S, V});
        auto targets_1d = targets.reshape({B * S});

        nn::CrossEntropyLoss ce;
        return ce.forward(logits_2d, targets_1d);
    }

    int64_t num_params() const { return num_parameters(); }

    std::string name() const override { return "GPT"; }
    const GPTConfig& config() const { return cfg_; }

private:
    GPTConfig cfg_;
    std::shared_ptr<nn::Module> tok_emb_, pos_emb_, norm_f_, lm_head_;
    std::shared_ptr<nn::ModuleList> blocks_;
    std::shared_ptr<nn::Dropout> drop_;
};

} // namespace transformer
} // namespace novatorch
