#pragma once
#include "../module.h"
#include "../../core/ops.h"

namespace novatorch {
namespace nn {

// Lookup table: int32 indices [...] -> float [..., embedding_dim]
class Embedding : public Module {
public:
    Embedding(int num_embeddings, int embedding_dim, int padding_idx = -1, float max_norm = 0.f)
        : num_(num_embeddings), dim_(embedding_dim), padding_idx_(padding_idx), max_norm_(max_norm) {
        Tensor w = Tensor::empty({num_embeddings, embedding_dim}, DType::Float32, Device::cuda());
        w.normal_(0.f, 0.02f);
        // narrow() of a contiguous tensor along dim 0 is itself contiguous,
        // so this zeroes the padding row in place
        if (padding_idx >= 0 && padding_idx < num_embeddings)
            w.narrow(0, padding_idx, 1).zero_();
        register_parameter("weight", w);
    }

    Tensor forward(const Tensor& indices) override {
        return ops::embedding(params_["weight"].tensor(), indices, padding_idx_);
    }

    Tensor& weight() { return params_["weight"].tensor(); }
    int num_embeddings() const { return num_; }
    int embedding_dim()  const { return dim_; }

    std::string name() const override {
        return "Embedding(" + std::to_string(num_) + ", " + std::to_string(dim_) + ")";
    }

private:
    int   num_, dim_, padding_idx_;
    float max_norm_;
};

} // namespace nn
} // namespace novatorch
