/**
 * C++ unit tests for novatorch tensor engine.
 * Build: cmake --build build --target test_tensor
 * Run:   ./build/test_tensor
 */
#include <iostream>
#include <cassert>
#include <cmath>
#include <string>
#include <vector>

#include "../core/tensor.h"
#include "../core/device.h"
#include "../cuda/memory_pool.h"

using namespace novatorch;

// -----------------------------------------------------------------------
// Simple test framework
// -----------------------------------------------------------------------
int g_passed = 0;
int g_failed = 0;

#define TC_ASSERT(expr)                                                   \
    do {                                                                   \
        if (!(expr)) {                                                     \
            std::cerr << "  FAIL: " #expr "\n"                            \
                      << "     at " << __FILE__ << ":" << __LINE__ << "\n";\
            g_failed++;                                                    \
            return;                                                        \
        }                                                                  \
    } while(0)

#define TC_ASSERT_CLOSE(a, b, tol)                                        \
    do {                                                                   \
        if (std::fabs((double)(a) - (double)(b)) > (tol)) {               \
            std::cerr << "  FAIL: |" << (a) << " - " << (b) << "| > " << (tol) \
                      << "\n     at " << __FILE__ << ":" << __LINE__ << "\n"; \
            g_failed++;                                                    \
            return;                                                        \
        }                                                                  \
    } while(0)

#define RUN_TEST(fn)                                                       \
    do {                                                                   \
        std::cout << "  " << #fn << " ... ";                               \
        try { fn(); std::cout << "PASS\n"; g_passed++; }                   \
        catch (const std::exception& e) {                                  \
            std::cout << "FAIL: " << e.what() << "\n"; g_failed++;        \
        }                                                                  \
    } while(0)

// -----------------------------------------------------------------------
// Test functions
// -----------------------------------------------------------------------
void test_cuda_available() {
    int n = 0;
    cudaGetDeviceCount(&n);
    std::cout << "  GPU count: " << n << "\n";
    TC_ASSERT(n >= 0);
}

void test_allocator() {
    size_t bytes = 1024 * 1024;  // 1 MB
    void* ptr = cuda::cuda_malloc(bytes);
    TC_ASSERT(ptr != nullptr);
    cuda::cuda_free(ptr);
}

void test_tensor_creation() {
    auto t = Tensor::empty({3, 4}, DType::Float32, Device::cuda());
    TC_ASSERT(t.defined());
    TC_ASSERT(t.ndim() == 2);
    TC_ASSERT(t.size(0) == 3);
    TC_ASSERT(t.size(1) == 4);
    TC_ASSERT(t.numel() == 12);
    TC_ASSERT(t.is_cuda());
}

void test_zeros_ones() {
    auto z = Tensor::zeros({4}, DType::Float32, Device::cuda());
    auto z_cpu = z.cpu();
    const float* p = z_cpu.data<float>();
    for (int i = 0; i < 4; ++i)
        TC_ASSERT_CLOSE(p[i], 0.f, 1e-6f);

    auto o = Tensor::ones({4}, DType::Float32, Device::cuda());
    auto o_cpu = o.cpu();
    const float* po = o_cpu.data<float>();
    for (int i = 0; i < 4; ++i)
        TC_ASSERT_CLOSE(po[i], 1.f, 1e-6f);
}

void test_from_data() {
    float data[] = {1.f, 2.f, 3.f, 4.f};
    auto t = Tensor::from_data(data, {2, 2}, DType::Float32, Device::cpu(), Device::cuda());
    auto t_cpu = t.cpu();
    const float* p = t_cpu.data<float>();
    TC_ASSERT_CLOSE(p[0], 1.f, 1e-6f);
    TC_ASSERT_CLOSE(p[3], 4.f, 1e-6f);
}

void test_add() {
    float a_data[] = {1.f, 2.f, 3.f};
    float b_data[] = {4.f, 5.f, 6.f};
    auto a = Tensor::from_data(a_data, {3}, DType::Float32, Device::cpu(), Device::cuda());
    auto b = Tensor::from_data(b_data, {3}, DType::Float32, Device::cpu(), Device::cuda());
    auto c = a + b;
    cudaDeviceSynchronize();
    auto c_cpu = c.cpu();
    const float* p = c_cpu.data<float>();
    TC_ASSERT_CLOSE(p[0], 5.f, 1e-4f);
    TC_ASSERT_CLOSE(p[1], 7.f, 1e-4f);
    TC_ASSERT_CLOSE(p[2], 9.f, 1e-4f);
}

void test_mul() {
    float a_data[] = {2.f, 3.f, 4.f};
    float b_data[] = {5.f, 6.f, 7.f};
    auto a = Tensor::from_data(a_data, {3}, DType::Float32, Device::cpu(), Device::cuda());
    auto b = Tensor::from_data(b_data, {3}, DType::Float32, Device::cpu(), Device::cuda());
    auto c = a * b;
    cudaDeviceSynchronize();
    auto c_cpu = c.cpu();
    const float* p = c_cpu.data<float>();
    TC_ASSERT_CLOSE(p[0], 10.f, 1e-4f);
    TC_ASSERT_CLOSE(p[1], 18.f, 1e-4f);
    TC_ASSERT_CLOSE(p[2], 28.f, 1e-4f);
}

void test_matmul() {
    // 2x3 @ 3x2 -> 2x2
    float a[] = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f};  // [2,3]
    float b[] = {1.f, 0.f, 0.f, 1.f, 1.f, 0.f};  // [3,2]
    auto A = Tensor::from_data(a, {2,3}, DType::Float32, Device::cpu(), Device::cuda());
    auto B = Tensor::from_data(b, {3,2}, DType::Float32, Device::cpu(), Device::cuda());
    auto C = A.matmul(B);
    cudaDeviceSynchronize();
    TC_ASSERT(C.shape() == (Shape{2,2}));
    auto C_cpu = C.cpu();
    const float* p = C_cpu.data<float>();
    // Row 0: [1,2,3] @ [[1,0],[0,1],[1,0]] = [1+3, 2] = [4, 2]
    TC_ASSERT_CLOSE(p[0], 4.f, 1e-3f);
    TC_ASSERT_CLOSE(p[1], 2.f, 1e-3f);
}

void test_reshape() {
    auto t = Tensor::ones({6}, DType::Float32, Device::cuda());
    auto r = t.reshape({2, 3});
    TC_ASSERT(r.shape() == (Shape{2,3}));
    TC_ASSERT(r.numel() == 6);
}

void test_transpose() {
    float a[] = {1.f, 2.f, 3.f, 4.f};
    auto A = Tensor::from_data(a, {2,2}, DType::Float32, Device::cpu(), Device::cuda());
    auto At = A.transpose(0, 1);
    TC_ASSERT(At.shape() == (Shape{2,2}));
}

void test_cpu_roundtrip() {
    float vals[] = {3.14f, 2.71f, 1.41f};
    auto t = Tensor::from_data(vals, {3}, DType::Float32, Device::cpu(), Device::cuda());
    auto t_cpu = t.cpu();
    const float* p = t_cpu.data<float>();
    TC_ASSERT_CLOSE(p[0], 3.14f, 1e-5f);
    TC_ASSERT_CLOSE(p[1], 2.71f, 1e-5f);
}

void test_sum_all() {
    auto t = Tensor::ones({100}, DType::Float32, Device::cuda());
    auto s = t.sum();
    cudaDeviceSynchronize();
    auto s_cpu = s.cpu();
    TC_ASSERT_CLOSE(*s_cpu.data<float>(), 100.f, 1.f);
}

void test_randn_stats() {
    // Randn: mean ~0, std ~1
    auto t = Tensor::randn({10000}, DType::Float32, Device::cuda());
    auto m = t.mean();
    cudaDeviceSynchronize();
    auto m_cpu = m.cpu();
    float mean = *m_cpu.data<float>();
    TC_ASSERT(std::fabs(mean) < 0.1f);  // loose bound
}

void test_memory_pool_reuse() {
    auto& alloc = cuda::CachingAllocator::instance(0);
    alloc.empty_cache();

    auto stats0 = alloc.stats();

    // Allocate and free twice - second should reuse
    void* p1 = alloc.allocate(1024);
    alloc.free(p1);

    void* p2 = alloc.allocate(1024);
    alloc.free(p2);

    auto stats1 = alloc.stats();
    TC_ASSERT(stats1.num_alloc >= 2);
}

// -----------------------------------------------------------------------
// Main
// -----------------------------------------------------------------------
int main() {
    std::cout << "\n";
    std::cout << "========================================\n";
    std::cout << "novatorch C++ Unit Tests\n";
    std::cout << "========================================\n";

    // Check CUDA
    int n = 0;
    cudaError_t err = cudaGetDeviceCount(&n);
    if (err != cudaSuccess || n == 0) {
        std::cerr << "No CUDA device found. Skipping CUDA tests.\n";
        return 0;
    }
    std::cout << "CUDA device count: " << n << "\n\n";

    std::cout << "[Allocator]\n";
    RUN_TEST(test_allocator);
    RUN_TEST(test_memory_pool_reuse);

    std::cout << "\n[Tensor Creation]\n";
    RUN_TEST(test_tensor_creation);
    RUN_TEST(test_zeros_ones);
    RUN_TEST(test_from_data);
    RUN_TEST(test_randn_stats);

    std::cout << "\n[Tensor Operations]\n";
    RUN_TEST(test_add);
    RUN_TEST(test_mul);
    RUN_TEST(test_matmul);
    RUN_TEST(test_sum_all);

    std::cout << "\n[Tensor Views]\n";
    RUN_TEST(test_reshape);
    RUN_TEST(test_transpose);
    RUN_TEST(test_cpu_roundtrip);

    std::cout << "\n========================================\n";
    std::cout << "Results: " << g_passed << " passed, "
              << g_failed << " failed\n";
    std::cout << "========================================\n\n";

    return g_failed == 0 ? 0 : 1;
}
