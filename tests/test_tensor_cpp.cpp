// C++ smoke tests for the tensor engine and autograd.
// Build:  cmake --build build --config Release --target test_tensor
// Run:    build/Release/test_tensor.exe
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>
#include <functional>
#include <algorithm>

#include "../core/tensor.h"
#include "../core/ops.h"
#include "../autograd/engine.h"

using namespace novatorch;

static int g_failures = 0;
static int g_checks   = 0;

static void check(bool cond, const std::string& what) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::printf("  FAIL  %s\n", what.c_str());
    } else {
        std::printf("  ok    %s\n", what.c_str());
    }
}

static void check_close(float a, float b, float tol, const std::string& what) {
    bool ok = std::fabs(a - b) <= tol * (1.f + std::fabs(b));
    check(ok, what + "  (got " + std::to_string(a) + ", expected " + std::to_string(b) + ")");
}

static Tensor from_vec(const std::vector<float>& v, const Shape& shape) {
    return Tensor::from_data(v.data(), shape, DType::Float32, Device::cpu(), Device::cuda());
}

// Central-difference gradient of a scalar function
static std::vector<float> numeric_grad(const std::function<Tensor(Tensor)>& f,
                                       const Tensor& x, float eps = 1e-3f) {
    std::vector<float> base = x.to_vector();
    std::vector<float> grad(base.size());
    for (size_t i = 0; i < base.size(); ++i) {
        std::vector<float> plus = base, minus = base;
        plus[i]  += eps;
        minus[i] -= eps;
        float lp = f(from_vec(plus,  x.shape())).item();
        float lm = f(from_vec(minus, x.shape())).item();
        grad[i] = (lp - lm) / (2.f * eps);
    }
    return grad;
}

static void check_grad(const std::string& name, const std::function<Tensor(Tensor)>& f,
                       const Tensor& x0, float tol = 2e-2f) {
    Tensor x = x0.clone();
    x.set_requires_grad(true);
    Tensor loss = f(x);
    loss.backward();
    std::vector<float> analytic = x.grad().to_vector();
    std::vector<float> numeric  = numeric_grad(f, x0);
    float max_err = 0.f;
    for (size_t i = 0; i < analytic.size(); ++i)
        max_err = std::max(max_err, std::fabs(analytic[i] - numeric[i]));
    check(max_err < tol, "gradcheck " + name + " (max error " + std::to_string(max_err) + ")");
}

int main() {
    std::printf("novatorch C++ tests\n===================\n");

    std::printf("\n[tensor basics]\n");
    {
        Tensor a = Tensor::zeros({2, 3});
        check(a.numel() == 6 && a.ndim() == 2, "zeros shape");
        check_close(a.sum(-1, false).item(), 0.f, 1e-6f, "zeros sum");

        Tensor b = Tensor::ones({2, 3});
        check_close(b.sum(-1, false).item(), 6.f, 1e-6f, "ones sum");

        Tensor c = from_vec({1, 2, 3, 4, 5, 6}, {2, 3});
        check_close(c.mean(-1, false).item(), 3.5f, 1e-5f, "mean");
        check_close(c.max(-1, false).item(), 6.f, 1e-5f, "max");
        check_close(c.min(-1, false).item(), 1.f, 1e-5f, "min");

        Tensor t = c.transpose(0, 1).contiguous();
        check(t.to_vector() == std::vector<float>({1, 4, 2, 5, 3, 6}), "transpose + contiguous");

        Tensor s = c.slice(1, 1, 3, 1).contiguous();
        check(s.to_vector() == std::vector<float>({2, 3, 5, 6}), "slice");

        Tensor e = from_vec({1, 2}, {2, 1}).expand({2, 3}).contiguous();
        check(e.to_vector() == std::vector<float>({1, 1, 1, 2, 2, 2}), "expand");

        Tensor cat = Tensor::cat({c, c}, 0);
        check(cat.shape() == Shape({4, 3}), "cat shape");
        check_close(cat.sum(-1, false).item(), 42.f, 1e-5f, "cat values");

        Tensor rowsum = c.sum(1, false);
        check(rowsum.to_vector() == std::vector<float>({6, 15}), "sum over dim 1");
        Tensor colsum = c.sum(0, false);
        check(colsum.to_vector() == std::vector<float>({5, 7, 9}), "sum over dim 0");
    }

    std::printf("\n[broadcasting]\n");
    {
        Tensor a = from_vec({1, 2, 3, 4, 5, 6}, {2, 3});
        Tensor b = from_vec({10, 20, 30}, {1, 3});
        check(a.add(b).to_vector() == std::vector<float>({11, 22, 33, 14, 25, 36}), "row broadcast");
        Tensor d = from_vec({1, 2}, {2, 1});
        check(a.mul(d).to_vector() == std::vector<float>({1, 2, 3, 8, 10, 12}), "column broadcast");
    }

    std::printf("\n[matmul]\n");
    {
        Tensor a = from_vec({1, 2, 3, 4, 5, 6}, {2, 3});
        Tensor b = from_vec({1, 2, 3, 4, 5, 6}, {3, 2});
        check(a.matmul(b).to_vector() == std::vector<float>({22, 28, 49, 64}), "2x3 @ 3x2");

        int M = 129, K = 65, N = 33;
        std::vector<float> ha(M * K), hb(K * N);
        for (int i = 0; i < M * K; ++i) ha[i] = std::sin(i * 0.1f);
        for (int i = 0; i < K * N; ++i) hb[i] = std::cos(i * 0.07f);
        Tensor A = from_vec(ha, {M, K}), B = from_vec(hb, {K, N});
        std::vector<float> got = A.matmul(B).to_vector();
        float err = 0.f;
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n) {
                float acc = 0.f;
                for (int k = 0; k < K; ++k) acc += ha[m * K + k] * hb[k * N + n];
                err = std::max(err, std::fabs(acc - got[m * N + n]));
            }
        check(err < 1e-3f, "large gemm vs cpu reference (err " + std::to_string(err) + ")");

        Tensor big = Tensor::randn({256, 256});
        check_close(big.matmul(Tensor::zeros({256, 256})).sum(-1, false).item(), 0.f, 1e-4f,
                    "blocked gemm path");
    }

    std::printf("\n[autograd]\n");
    {
        Tensor x = from_vec({1, 2, 3}, {3});
        x.set_requires_grad(true);
        x.mul(x).sum(-1, false).backward();
        check(x.grad().to_vector() == std::vector<float>({2, 4, 6}), "d(sum x^2)/dx");

        x.mul(x).sum(-1, false).backward();
        check(x.grad().to_vector() == std::vector<float>({4, 8, 12}), "gradient accumulation");

        Tensor a = from_vec({1, 2, 3, 4}, {2, 2});
        Tensor b = from_vec({5, 6, 7, 8}, {2, 2});
        a.set_requires_grad(true);
        b.set_requires_grad(true);
        a.matmul(b).sum(-1, false).backward();
        check(a.grad().to_vector() == std::vector<float>({11, 15, 11, 15}), "dA of A@B");
        check(b.grad().to_vector() == std::vector<float>({4, 4, 6, 6}), "dB of A@B");

        // shared input: gradients from both branches must add up
        Tensor s = from_vec({2, 3}, {2});
        s.set_requires_grad(true);
        s.mul(s).add(s.mul_scalar(3.f)).sum(-1, false).backward();
        check(s.grad().to_vector() == std::vector<float>({7, 9}), "diamond graph");
    }

    std::printf("\n[gradcheck]\n");
    {
        Tensor x = from_vec({0.3f, -0.7f, 1.2f, 0.5f, -1.1f, 0.9f}, {2, 3});

        check_grad("sum(x*x)",     [](Tensor t) { return t.mul(t).sum(-1, false); }, x);
        check_grad("mean(exp)",    [](Tensor t) { return t.exp().mean(-1, false); }, x);
        check_grad("sum(relu)",    [](Tensor t) { return ops::relu(t).sum(-1, false); }, x);
        check_grad("sum(gelu)",    [](Tensor t) { return ops::gelu(t).sum(-1, false); }, x);
        check_grad("sum(silu)",    [](Tensor t) { return ops::silu(t).sum(-1, false); }, x);
        check_grad("sum(tanh)",    [](Tensor t) { return ops::tanh(t).sum(-1, false); }, x);
        check_grad("sum(sigmoid)", [](Tensor t) { return ops::sigmoid(t).sum(-1, false); }, x);
        check_grad("sum(sqrt(x^2+1))", [](Tensor t) {
            return t.mul(t).add_scalar(1.f).sqrt().sum(-1, false);
        }, x);
        check_grad("sum(softmax*w)", [](Tensor t) {
            return ops::softmax(t, 1).mul(from_vec({1, 2, 3, 4, 5, 6}, {2, 3})).sum(-1, false);
        }, x);
        check_grad("sum(log_softmax*w)", [](Tensor t) {
            return ops::log_softmax(t, 1).mul(from_vec({1, 2, 3, 4, 5, 6}, {2, 3})).sum(-1, false);
        }, x);
        check_grad("layer_norm", [](Tensor t) {
            return ops::layer_norm(t, {3}).mul(from_vec({1, 2, 3, 4, 5, 6}, {2, 3})).sum(-1, false);
        }, x);
        check_grad("rms_norm", [](Tensor t) {
            return ops::rms_norm(t).mul(from_vec({1, 2, 3, 4, 5, 6}, {2, 3})).sum(-1, false);
        }, x);
        check_grad("x.t() @ x",  [](Tensor t) { return t.transpose(0, 1).matmul(t).sum(-1, false); }, x);
        check_grad("max(dim=1)", [](Tensor t) { return t.max(1, false).sum(-1, false); }, x);
        check_grad("linear",     [](Tensor t) {
            Tensor w = from_vec({0.5f, -0.2f, 0.3f, 0.1f, 0.7f, -0.4f}, {2, 3});
            Tensor b = from_vec({0.1f, -0.1f}, {2});
            return ops::linear(t, w, b).sum(-1, false);
        }, x);
        check_grad("cross_entropy", [](Tensor t) {
            std::vector<int32_t> tgt = {2, 0};
            Tensor targets = Tensor::from_data(tgt.data(), {2}, DType::Int32,
                                               Device::cpu(), Device::cuda());
            return ops::cross_entropy(t, targets);
        }, x);
        check_grad("mse_loss", [](Tensor t) {
            return ops::mse_loss(t, from_vec({0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f}, {2, 3}));
        }, x);
        check_grad("bce_with_logits", [](Tensor t) {
            return ops::binary_cross_entropy_with_logits(
                t, from_vec({1, 0, 1, 0, 1, 0}, {2, 3}));
        }, x);
        check_grad("slice + cat", [](Tensor t) {
            Tensor a = t.slice(1, 0, 2, 1);
            Tensor b = t.slice(1, 1, 3, 1);
            return Tensor::cat({a, b}, 1).sum(-1, false);
        }, x);
    }

    std::printf("\n[linear layer gradients]\n");
    {
        Tensor w = from_vec({0.5f, -0.2f, 0.3f, 0.1f, 0.7f, -0.4f}, {2, 3});
        Tensor b = from_vec({0.1f, -0.1f}, {2});
        Tensor x = from_vec({1, 2, 3, 4, 5, 6}, {2, 3});
        w.set_requires_grad(true);
        b.set_requires_grad(true);
        ops::linear(x, w, b).sum(-1, false).backward();
        // dW = ones^T @ x   ->  each row is the column sum of x
        check(w.grad().to_vector() == std::vector<float>({5, 7, 9, 5, 7, 9}), "linear dW");
        check(b.grad().to_vector() == std::vector<float>({2, 2}), "linear db");
    }

    std::printf("\n[conv / pooling gradcheck]\n");
    {
        Tensor img = Tensor::randn({1, 2, 5, 5});
        Tensor w   = Tensor::randn({3, 2, 3, 3});
        check_grad("conv2d wrt input", [&w](Tensor t) {
            return ops::conv2d(t, w, Tensor(), 1, 1).sum(-1, false);
        }, img, 5e-2f);
        Tensor pool_w = from_vec({1, -2, 3, 0.5f, -1, 2, 0.25f, 4}, {1, 2, 2, 2});
        check_grad("max_pool2d", [&pool_w](Tensor t) {
            return ops::max_pool2d(t, 2, 2, 0).mul(pool_w).sum(-1, false);
        }, img, 5e-2f);
        check_grad("avg_pool2d", [](Tensor t) {
            return ops::avg_pool2d(t, 2, 2, 0).sum(-1, false);
        }, img, 5e-2f);
    }

    std::printf("\n[embedding / attention gradcheck]\n");
    {
        std::vector<int32_t> ids = {0, 2, 1};
        Tensor idx = Tensor::from_data(ids.data(), {3}, DType::Int32, Device::cpu(), Device::cuda());
        Tensor table = from_vec({1, 2, 3, 4, 5, 6, 7, 8}, {4, 2});
        table.set_requires_grad(true);
        ops::embedding(table, idx).sum(-1, false).backward();
        check(table.grad().to_vector() == std::vector<float>({1, 1, 1, 1, 1, 1, 0, 0}),
              "embedding gradient scatter");

        Tensor q = Tensor::randn({1, 2, 4, 3});
        Tensor k = Tensor::randn({1, 2, 4, 3});
        Tensor v = Tensor::randn({1, 2, 4, 3});
        check_grad("attention wrt q", [&k, &v](Tensor t) {
            return ops::scaled_dot_product_attention(t, k, v, true).sum(-1, false);
        }, q, 5e-2f);
    }

    std::printf("\n===================\n%d/%d checks passed\n", g_checks - g_failures, g_checks);
    return g_failures == 0 ? 0 : 1;
}
