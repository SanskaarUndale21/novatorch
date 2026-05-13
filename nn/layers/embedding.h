#pragma once
#include "../module.h"

namespace novatorch {
namespace nn {

// Global (free function) kernel - __global__ cannot be a class member
__global__ void embed_gather_kernel(
    float* dst, const float* src, const float* idx,
    int N, int D)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N) return;
    int id = static_cast<int>(idx[tid]);
    const float* row = src + id * D;
    float*       out = dst + tid * D;
    for (int d = 0; d < D; ++d)
        out[d] = row[d];
}

class Embedding : public Module {
public:
    Embedding(int num_embeddings, int embedding_dim, int padding_idx = -1,
              float max_norm = 0.f)
        : num_embeddings_(num_embeddings), embedding_dim_(embedding_dim),
          padding_idx_(padding_idx), max_norm_(max_norm)
    {
        weight_ = &register_parameter("weight",
            Tensor::randn({num_embeddings, embedding_dim}));
    }

    Tensor forward(const Tensor& input) override {
        auto& W    = weight_->tensor();
        auto  idx  = input.cpu();
        int64_t N  = input.numel();

        Shape out_shape(input.shape().begin(), input.shape().end());
        out_shape.push_back(embedding_dim_);
        auto out = Tensor::empty(out_shape, DType::Float32, W.device());

        if (W.device().is_cuda()) {
            const float* src = W.data<float>();
            float*       dst = out.data<float>();
            const float* ind = idx.data<float>();
            embed_gather_kernel<<<(N + 255) / 256, 256>>>(
                dst, src, ind, (int)N, embedding_dim_);
        }
        return out;
    }

    std::string name() const override { return "Embedding"; }
    int num_embeddings()  const { return num_embeddings_; }
    int embedding_dim()   const { return embedding_dim_; }
    Tensor& weight()            { return weight_->tensor(); }

private:
    int num_embeddings_, embedding_dim_, padding_idx_;
    float max_norm_;
    Parameter* weight_ = nullptr;
};

} // namespace nn
} // namespace novatorch
