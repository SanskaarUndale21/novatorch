#pragma once
#include <vector>
#include <memory>
#include <random>
#include <algorithm>
#include "attention.h"
#include "../autograd/node.h"
#include "../nn/layers/embedding.h"
#include "../nn/layers/normalization.h"
#include "../nn/layers/linear.h"
#include "../core/ops.h"

namespace novatorch {
namespace transformer {

struct GPTConfig {
    int   vocab_size     = 50257;
    int   max_seq_len    = 1024;
    int   d_model        = 768;
    int   num_heads      = 12;
    int   num_layers     = 12;
    int   d_ff           = 3072;
    float dropout        = 0.1f;
    bool  use_flash_attn = true;
};

// ---------------------------------------------------------------
// Decoder-only transformer (GPT style)
//   tokens [B, T] (int32) -> logits [B, T, vocab]
// ---------------------------------------------------------------
class GPT : public nn::Module {
public:
    explicit GPT(GPTConfig config) : cfg_(config) {
        tok_emb_ = register_module("tok_emb",
            std::make_shared<nn::Embedding>(cfg_.vocab_size, cfg_.d_model));
        pos_emb_ = register_module("pos_emb",
            std::make_shared<nn::Embedding>(cfg_.max_seq_len, cfg_.d_model));

        blocks_ = register_module("blocks", std::make_shared<nn::ModuleList>());
        for (int i = 0; i < cfg_.num_layers; ++i)
            blocks_->append(std::make_shared<TransformerBlock>(
                cfg_.d_model, cfg_.num_heads,
                cfg_.d_ff > 0 ? cfg_.d_ff : 4 * cfg_.d_model,
                cfg_.dropout, true, cfg_.use_flash_attn));

        ln_f_ = register_module("ln_f", std::make_shared<nn::LayerNorm>(cfg_.d_model));
        head_ = register_module("head",
            std::make_shared<nn::Linear>(cfg_.d_model, cfg_.vocab_size, false));

        // cached [0, 1, ..., max_seq_len-1] for the positional lookup
        register_buffer("positions",
            Tensor::arange(0.f, static_cast<float>(cfg_.max_seq_len), 1.f,
                           DType::Int32, Device::cuda()));
    }

    Tensor forward(const Tensor& tokens) override {
        if (tokens.ndim() != 2)
            throw std::runtime_error("GPT: expected token ids of shape [batch, seq]");
        const int64_t T = tokens.size(1);
        if (T > cfg_.max_seq_len)
            throw std::runtime_error("GPT: sequence length exceeds max_seq_len");

        Tensor h = tok_emb_->forward(tokens);                       // [B, T, D]
        Tensor pos = pos_emb_->forward(buffer("positions").narrow(0, 0, T));  // [T, D]
        h = h.add(pos.reshape({1, T, static_cast<int64_t>(cfg_.d_model)}));
        h = ops::dropout(h, cfg_.dropout, is_training());

        for (size_t i = 0; i < blocks_->size(); ++i)
            h = blocks_->at(static_cast<int>(i))->forward(h);

        h = ln_f_->forward(h);
        return head_->forward(h);                                    // [B, T, vocab]
    }

    // Next-token prediction loss: targets are the inputs shifted by one
    Tensor compute_loss(const Tensor& tokens, const Tensor& targets) {
        Tensor logits = forward(tokens);
        return ops::cross_entropy(
            logits.reshape({logits.numel() / cfg_.vocab_size, cfg_.vocab_size}),
            targets.reshape({targets.numel()}));
    }

    // Greedy / temperature sampling. `tokens` is [1, T] int32 on the GPU.
    Tensor generate(const Tensor& tokens, int max_new_tokens,
                    float temperature = 1.0f, int top_k = 0) {
        autograd::NoGradGuard no_grad;
        bool was_training = is_training();
        eval();

        Tensor idx = tokens.clone();
        std::mt19937 gen(std::random_device{}());
        for (int step = 0; step < max_new_tokens; ++step) {
            int64_t T = idx.size(1);
            Tensor window = (T <= cfg_.max_seq_len)
                ? idx : idx.narrow(1, T - cfg_.max_seq_len, cfg_.max_seq_len);
            Tensor logits = forward(window);
            Tensor last = logits.narrow(1, logits.size(1) - 1, 1)
                                .reshape({logits.size(0), static_cast<int64_t>(cfg_.vocab_size)});
            if (temperature > 0.f && temperature != 1.f)
                last = last.mul_scalar(1.f / temperature);

            std::vector<float> probs = ops::softmax(last, -1).to_vector();
            int32_t next = sample_from(probs, top_k, gen, temperature);

            Tensor next_t = Tensor::from_data(&next, {1, 1}, DType::Int32,
                                              Device::cpu(), idx.device());
            idx = Tensor::cat({idx, next_t}, 1);
        }

        if (was_training) train();
        return idx;
    }

    int64_t num_params() const { return num_parameters(); }
    const GPTConfig& config() const { return cfg_; }
    std::string name() const override {
        return "GPT(layers=" + std::to_string(cfg_.num_layers) +
               ", d_model=" + std::to_string(cfg_.d_model) +
               ", heads=" + std::to_string(cfg_.num_heads) +
               ", vocab=" + std::to_string(cfg_.vocab_size) + ")";
    }

private:
    static int32_t sample_from(const std::vector<float>& probs, int top_k,
                               std::mt19937& gen, float temperature) {
        if (temperature <= 0.f)
            return static_cast<int32_t>(
                std::max_element(probs.begin(), probs.end()) - probs.begin());

        std::vector<std::pair<float, int>> ranked;
        ranked.reserve(probs.size());
        for (size_t i = 0; i < probs.size(); ++i)
            ranked.emplace_back(probs[i], static_cast<int>(i));
        if (top_k > 0 && top_k < static_cast<int>(ranked.size())) {
            std::partial_sort(ranked.begin(), ranked.begin() + top_k, ranked.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
            ranked.resize(top_k);
        }
        float total = 0.f;
        for (const auto& r : ranked) total += r.first;
        std::uniform_real_distribution<float> dist(0.f, total);
        float pick = dist(gen), acc = 0.f;
        for (const auto& r : ranked) {
            acc += r.first;
            if (acc >= pick) return static_cast<int32_t>(r.second);
        }
        return static_cast<int32_t>(ranked.back().second);
    }

    GPTConfig cfg_;
    std::shared_ptr<nn::Embedding> tok_emb_, pos_emb_;
    std::shared_ptr<nn::ModuleList> blocks_;
    std::shared_ptr<nn::LayerNorm>  ln_f_;
    std::shared_ptr<nn::Linear>     head_;
};

} // namespace transformer
} // namespace novatorch
