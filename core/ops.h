#pragma once
// Differentiable functional operations. These are the building blocks the
// nn::Module layers are written against; every one of them records an autograd
// node when any input requires gradients.
#include <vector>
#include "tensor.h"

namespace novatorch {
namespace ops {

// ---- activations ----
Tensor relu(const Tensor& x);
Tensor sigmoid(const Tensor& x);
Tensor tanh(const Tensor& x);
Tensor gelu(const Tensor& x);
Tensor silu(const Tensor& x);
Tensor leaky_relu(const Tensor& x, float negative_slope = 0.01f);
Tensor elu(const Tensor& x, float alpha = 1.0f);
Tensor softmax(const Tensor& x, int dim = -1);
Tensor log_softmax(const Tensor& x, int dim = -1);
Tensor dropout(const Tensor& x, float p = 0.5f, bool training = true);

// ---- layers ----
Tensor linear(const Tensor& x, const Tensor& weight, const Tensor& bias = Tensor());
Tensor conv2d(const Tensor& x, const Tensor& weight, const Tensor& bias = Tensor(),
              int stride = 1, int padding = 0, int dilation = 1, int groups = 1);
Tensor max_pool2d(const Tensor& x, int kernel_size, int stride = -1, int padding = 0);
Tensor avg_pool2d(const Tensor& x, int kernel_size, int stride = -1, int padding = 0);
Tensor embedding(const Tensor& weight, const Tensor& indices, int padding_idx = -1);
Tensor layer_norm(const Tensor& x, const Shape& normalized_shape,
                  const Tensor& weight = Tensor(), const Tensor& bias = Tensor(),
                  float eps = 1e-5f);
Tensor rms_norm(const Tensor& x, const Tensor& weight = Tensor(), float eps = 1e-6f);
Tensor batch_norm(const Tensor& x, const Tensor& weight, const Tensor& bias,
                  Tensor& running_mean, Tensor& running_var,
                  bool training, float momentum = 0.1f, float eps = 1e-5f);

// ---- losses (reduction: "mean" | "sum" | "none") ----
Tensor mse_loss(const Tensor& pred, const Tensor& target, const std::string& reduction = "mean");
Tensor l1_loss(const Tensor& pred, const Tensor& target, const std::string& reduction = "mean");
Tensor nll_loss(const Tensor& log_probs, const Tensor& targets,
                int ignore_index = -100, const std::string& reduction = "mean");
Tensor cross_entropy(const Tensor& logits, const Tensor& targets,
                     int ignore_index = -100, float label_smoothing = 0.f,
                     const std::string& reduction = "mean");
Tensor binary_cross_entropy_with_logits(const Tensor& logits, const Tensor& targets,
                                        const std::string& reduction = "mean");

// ---- attention ----
// q/k/v: [B, heads, seq, head_dim].  Returns [B, heads, seq, head_dim].
// Uses the fused FlashAttention kernel when no gradient is required, and the
// differentiable matmul/softmax path otherwise.
Tensor scaled_dot_product_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                                    bool causal = false, float dropout_p = 0.f,
                                    bool training = false);

// Forward-only fused attention (no autograd). head_dim must be <= 64.
Tensor flash_attention(const Tensor& q, const Tensor& k, const Tensor& v, bool causal = false);
bool   flash_attention_supported(const Tensor& q);

// ---- misc ----
Tensor one_hot(const Tensor& indices, int64_t num_classes);
float  accuracy(const Tensor& logits, const Tensor& targets);
Tensor clip_grad_norm(const std::vector<Tensor>& params, float max_norm);

} // namespace ops

// The Python bindings and the nn layers use this alias
namespace nn { namespace functional = ::novatorch::ops; }

} // namespace novatorch
