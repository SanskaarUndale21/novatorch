#include "tensor.h"
#include "device.h"
#include "internal.h"
#include "../cuda/memory_pool.h"
#include "../cuda/kernels/common.cuh"
#include "../cuda/kernels/elementwise.cuh"
#include "../autograd/node.h"
#include "../autograd/engine.h"

#include <sstream>
#include <iostream>
#include <iomanip>
#include <random>
#include <cstring>
#include <algorithm>
#include <stdexcept>
#include <mutex>

namespace novatorch {

// ===============================================================
// Shape helpers
// ===============================================================
int64_t numel_of(const Shape& shape) {
    int64_t n = 1;
    for (auto d : shape) n *= d;
    return n;
}

Strides contiguous_strides(const Shape& shape) {
    int nd = static_cast<int>(shape.size());
    Strides s(nd, 1);
    for (int i = nd - 2; i >= 0; --i) s[i] = s[i + 1] * shape[i + 1];
    return s;
}

std::string shape_to_string(const Shape& s) {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < s.size(); ++i) {
        if (i) oss << ", ";
        oss << s[i];
    }
    oss << "]";
    return oss.str();
}

int normalize_dim(int dim, int64_t ndim) {
    int nd = static_cast<int>(ndim);
    if (dim < 0) dim += nd;
    if (dim < 0 || dim >= nd)
        throw std::runtime_error("dimension " + std::to_string(dim) +
                                 " out of range for a " + std::to_string(nd) + "-D tensor");
    return dim;
}

Shape broadcast_shapes(const Shape& a, const Shape& b) {
    size_t nd = std::max(a.size(), b.size());
    Shape out(nd);
    for (size_t i = 0; i < nd; ++i) {
        int64_t da = (i < nd - a.size()) ? 1 : a[i - (nd - a.size())];
        int64_t db = (i < nd - b.size()) ? 1 : b[i - (nd - b.size())];
        if (da != db && da != 1 && db != 1)
            throw std::runtime_error("shapes " + shape_to_string(a) + " and " +
                                     shape_to_string(b) + " are not broadcastable");
        out[i] = std::max(da, db);
    }
    return out;
}

// ===============================================================
// Storage
// ===============================================================
Storage::Storage(size_t bytes, Device dev, bool pinned)
    : nbytes(bytes), device(dev), is_pinned(pinned) {
    if (bytes == 0) return;
    if (dev.is_cuda()) {
        CUDA_CHECK(cudaSetDevice(dev.index));
        data_ptr = cuda::cuda_malloc(bytes, dev.index);
    } else if (pinned) {
        CUDA_CHECK(cudaMallocHost(&data_ptr, bytes));
    } else {
        data_ptr = std::malloc(bytes);
        if (!data_ptr) throw std::bad_alloc();
    }
}

Storage::~Storage() {
    if (!data_ptr) return;
    if (device.is_cuda())      cuda::cuda_free(data_ptr, device.index);
    else if (is_pinned)        cudaFreeHost(data_ptr);
    else                       std::free(data_ptr);
}

// ===============================================================
// TensorImpl
// ===============================================================
TensorImpl::TensorImpl(const Shape& shape, DType dtype, Device device)
    : shape_(shape), dtype_(dtype), device_(device) {
    if (static_cast<int>(shape.size()) > kMaxDims)
        throw std::runtime_error("tensors with more than " + std::to_string(kMaxDims) +
                                 " dimensions are not supported");
    for (auto d : shape)
        if (d < 0) throw std::runtime_error("negative dimension in " + shape_to_string(shape));
    strides_ = contiguous_strides(shape);
    storage_ = std::make_shared<Storage>(numel() * dtype_size(dtype), device);
}

TensorImpl::TensorImpl(const Shape& shape, const Strides& strides, DType dtype, Device device,
                       std::shared_ptr<Storage> storage, int64_t offset)
    : shape_(shape), strides_(strides), dtype_(dtype), device_(device),
      storage_(std::move(storage)), storage_offset_(offset) {}

int64_t TensorImpl::numel() const { return numel_of(shape_); }

int64_t TensorImpl::size(int dim) const {
    return shape_[normalize_dim(dim, ndim())];
}

bool TensorImpl::is_contiguous() const {
    int64_t expected = 1;
    for (int i = static_cast<int>(shape_.size()) - 1; i >= 0; --i) {
        if (shape_[i] == 1) continue;          // size-1 dims may hold any stride
        if (strides_[i] != expected) return false;
        expected *= shape_[i];
    }
    return true;
}

void* TensorImpl::data_ptr() const {
    if (!storage_ || !storage_->data_ptr) return nullptr;
    char* base = static_cast<char*>(storage_->data_ptr);
    return base + storage_offset_ * static_cast<int64_t>(dtype_size(dtype_));
}

// ===============================================================
// Internal helpers shared with ops.cu
// ===============================================================
namespace detail {

kernels::DimArray to_dim_array(const std::vector<int64_t>& v) {
    kernels::DimArray a{};
    for (int i = 0; i < kMaxDims; ++i) a[i] = (i < static_cast<int>(v.size())) ? v[i] : 1;
    return a;
}

Tensor make_view(const Tensor& src, const Shape& shape, const Strides& strides, int64_t offset) {
    auto impl = std::make_shared<TensorImpl>(shape, strides, src.dtype(), src.device(),
                                             src.impl()->storage(), offset);
    return Tensor(impl);
}

void check_cuda(const Tensor& t, const char* op) {
    if (!t.is_cuda())
        throw std::runtime_error(std::string(op) + ": tensor must live on a CUDA device "
                                 "(call .cuda() first)");
}

void check_float(const Tensor& t, const char* op) {
    if (t.dtype() != DType::Float32)
        throw std::runtime_error(std::string(op) + ": only float32 tensors are supported, got " +
                                 dtype_name(t.dtype()));
}

// Host-side strided copy used for CPU tensors
template<typename T>
static void host_strided_copy(T* dst, const T* src, const Shape& shape, const Strides& strides) {
    int64_t n = numel_of(shape);
    int nd = static_cast<int>(shape.size());
    for (int64_t i = 0; i < n; ++i) {
        int64_t rem = i, off = 0;
        for (int d = nd - 1; d >= 0; --d) {
            off += (rem % shape[d]) * strides[d];
            rem /= shape[d];
        }
        dst[i] = src[off];
    }
}

// Materialize any (possibly strided) tensor into a fresh contiguous tensor
Tensor materialize(const Tensor& src) {
    Tensor dst = Tensor::empty(src.shape(), src.dtype(), src.device());
    int64_t n = src.numel();
    if (n == 0) return dst;

    if (src.is_cuda()) {
        auto shape   = detail::to_dim_array(src.shape());
        auto strides = detail::to_dim_array(src.strides());
        int nd = static_cast<int>(src.ndim());
        if (src.dtype() == DType::Int32) {
            kernels::strided_copy_kernel<int32_t><<<kernels::grid1d(n), kernels::kBlockSize>>>(
                dst.data<int32_t>(), src.data<int32_t>(), shape, strides, nd, n);
        } else if (dtype_size(src.dtype()) == 4) {
            kernels::strided_copy_kernel<float><<<kernels::grid1d(n), kernels::kBlockSize>>>(
                dst.data<float>(), src.data<float>(), shape, strides, nd, n);
        } else if (dtype_size(src.dtype()) == 2) {
            kernels::strided_copy_kernel<uint16_t><<<kernels::grid1d(n), kernels::kBlockSize>>>(
                dst.data<uint16_t>(), src.data<uint16_t>(), shape, strides, nd, n);
        } else {
            kernels::strided_copy_kernel<uint8_t><<<kernels::grid1d(n), kernels::kBlockSize>>>(
                dst.data<uint8_t>(), src.data<uint8_t>(), shape, strides, nd, n);
        }
        CUDA_CHECK_LAST();
    } else {
        size_t esz = dtype_size(src.dtype());
        if (esz == 4)      host_strided_copy(static_cast<uint32_t*>(dst.data_ptr()),
                                             static_cast<const uint32_t*>(src.data_ptr()),
                                             src.shape(), src.strides());
        else if (esz == 2) host_strided_copy(static_cast<uint16_t*>(dst.data_ptr()),
                                             static_cast<const uint16_t*>(src.data_ptr()),
                                             src.shape(), src.strides());
        else               host_strided_copy(static_cast<uint8_t*>(dst.data_ptr()),
                                             static_cast<const uint8_t*>(src.data_ptr()),
                                             src.shape(), src.strides());
    }
    return dst;
}

// Raw device-to-device / host copy of identically shaped contiguous tensors
void raw_copy(const Tensor& dst, const Tensor& src) {
    size_t bytes = static_cast<size_t>(src.numel()) * dtype_size(src.dtype());
    if (bytes == 0) return;
    cudaMemcpyKind kind;
    if (dst.device().is_cuda() && src.device().is_cuda())      kind = cudaMemcpyDeviceToDevice;
    else if (dst.device().is_cuda() && src.device().is_cpu())  kind = cudaMemcpyHostToDevice;
    else if (dst.device().is_cpu()  && src.device().is_cuda()) kind = cudaMemcpyDeviceToHost;
    else {
        std::memcpy(dst.data_ptr(), src.data_ptr(), bytes);
        return;
    }
    CUDA_CHECK(cudaMemcpy(dst.data_ptr(), src.data_ptr(), bytes, kind));
}

unsigned long long next_seed() {
    static std::mt19937_64 gen(std::random_device{}());
    static std::mutex mu;
    std::lock_guard<std::mutex> lock(mu);
    return gen();
}

void manual_seed(unsigned long long seed);

} // namespace detail

// A user-settable RNG seed (0 = nondeterministic)
namespace {
unsigned long long g_seed = 0;
unsigned long long g_counter = 0;
}

namespace detail {
void manual_seed(unsigned long long seed) { g_seed = seed; g_counter = 0; }
unsigned long long rng_seed() {
    if (g_seed == 0) return next_seed();
    return g_seed * 6364136223846793005ULL + (++g_counter);
}
} // namespace detail

// ===============================================================
// Factories
// ===============================================================
Tensor Tensor::empty(const Shape& shape, DType dtype, Device device) {
    return Tensor(std::make_shared<TensorImpl>(shape, dtype, device));
}

Tensor Tensor::zeros(const Shape& shape, DType dtype, Device device) {
    Tensor t = empty(shape, dtype, device);
    size_t bytes = static_cast<size_t>(t.numel()) * dtype_size(dtype);
    if (bytes) {
        if (device.is_cuda()) CUDA_CHECK(cudaMemset(t.data_ptr(), 0, bytes));
        else                  std::memset(t.data_ptr(), 0, bytes);
    }
    return t;
}

Tensor Tensor::full(const Shape& shape, float value, DType dtype, Device device) {
    Tensor t = empty(shape, dtype, device);
    t.fill_(value);
    return t;
}

Tensor Tensor::ones(const Shape& shape, DType dtype, Device device) {
    return full(shape, 1.f, dtype, device);
}

Tensor Tensor::rand(const Shape& shape, DType dtype, Device device) {
    Tensor t = empty(shape, dtype, device);
    t.uniform_(0.f, 1.f);
    return t;
}

Tensor Tensor::randn(const Shape& shape, DType dtype, Device device) {
    Tensor t = empty(shape, dtype, device);
    t.normal_(0.f, 1.f);
    return t;
}

Tensor Tensor::randint(int64_t low, int64_t high, const Shape& shape, DType dtype, Device device) {
    if (high <= low) throw std::runtime_error("randint: high must be greater than low");
    Tensor t = empty(shape, dtype, device);
    int64_t n = t.numel();
    if (n == 0) return t;
    if (device.is_cuda() && dtype == DType::Int32) {
        kernels::randint_kernel<<<kernels::grid1d(n), kernels::kBlockSize>>>(
            t.data<int32_t>(), n, low, high, detail::rng_seed());
        CUDA_CHECK_LAST();
        return t;
    }
    // CPU / other dtypes: generate on the host
    std::mt19937_64 gen(detail::rng_seed());
    std::uniform_int_distribution<int64_t> dist(low, high - 1);
    if (dtype == DType::Int32) {
        std::vector<int32_t> host(n);
        for (auto& v : host) v = static_cast<int32_t>(dist(gen));
        return from_data(host.data(), shape, dtype, Device::cpu(), device);
    }
    std::vector<float> host(n);
    for (auto& v : host) v = static_cast<float>(dist(gen));
    return from_data(host.data(), shape, dtype, Device::cpu(), device);
}

Tensor Tensor::from_data(const void* data, const Shape& shape, DType dtype,
                         Device src_device, Device dst_device) {
    Tensor t = empty(shape, dtype, dst_device);
    size_t bytes = static_cast<size_t>(t.numel()) * dtype_size(dtype);
    if (!bytes) return t;
    if (dst_device.is_cuda()) {
        cudaMemcpyKind kind = src_device.is_cuda() ? cudaMemcpyDeviceToDevice
                                                   : cudaMemcpyHostToDevice;
        CUDA_CHECK(cudaMemcpy(t.data_ptr(), data, bytes, kind));
    } else if (src_device.is_cuda()) {
        CUDA_CHECK(cudaMemcpy(t.data_ptr(), data, bytes, cudaMemcpyDeviceToHost));
    } else {
        std::memcpy(t.data_ptr(), data, bytes);
    }
    return t;
}

Tensor Tensor::arange(float start, float stop, float step, DType dtype, Device device) {
    if (step == 0.f) throw std::runtime_error("arange: step must be non-zero");
    int64_t n = static_cast<int64_t>(std::ceil((stop - start) / step));
    if (n < 0) n = 0;
    if (dtype == DType::Int32) {
        std::vector<int32_t> host(n);
        for (int64_t i = 0; i < n; ++i) host[i] = static_cast<int32_t>(start + i * step);
        return from_data(host.data(), {n}, dtype, Device::cpu(), device);
    }
    std::vector<float> host(n);
    for (int64_t i = 0; i < n; ++i) host[i] = start + i * step;
    return from_data(host.data(), {n}, dtype, Device::cpu(), device);
}

Tensor Tensor::scalar(float value, Device device) {
    return from_data(&value, {1}, DType::Float32, Device::cpu(), device);
}

Tensor Tensor::empty_like(const Tensor& o) { return empty(o.shape(), o.dtype(), o.device()); }
Tensor Tensor::zeros_like(const Tensor& o) { return zeros(o.shape(), o.dtype(), o.device()); }
Tensor Tensor::ones_like(const Tensor& o)  { return ones(o.shape(), o.dtype(), o.device()); }

// ===============================================================
// Autograd plumbing
// ===============================================================
Tensor& Tensor::set_requires_grad(bool v) {
    if (v && dtype() != DType::Float32)
        throw std::runtime_error("only float32 tensors can require gradients");
    impl_->requires_grad = v;
    if (!v) impl_->grad_fn = nullptr;
    return *this;
}

Tensor Tensor::grad() const {
    if (!impl_ || !impl_->grad) return Tensor();
    return *impl_->grad;
}

void Tensor::set_grad(const Tensor& g) {
    impl_->grad = g.defined() ? std::make_shared<Tensor>(g) : nullptr;
}

void Tensor::backward(const Tensor& grad, bool retain_graph) const {
    autograd::Engine::instance().run_backward(*this, grad, retain_graph);
}

Tensor Tensor::detach() const {
    auto impl = std::make_shared<TensorImpl>(shape(), strides(), dtype(), device(),
                                             impl_->storage(), impl_->storage_offset());
    impl->requires_grad = false;
    impl->name = impl_->name;
    return Tensor(impl);
}

Tensor& Tensor::detach_() {
    impl_->requires_grad = false;
    impl_->grad_fn = nullptr;
    return *this;
}

// ===============================================================
// Device / dtype conversion
// ===============================================================
Tensor Tensor::to(Device dev) const {
    if (device() == dev) return *this;
    Tensor src = is_contiguous() ? *this : detail::materialize(*this);
    Tensor dst = Tensor::empty(src.shape(), src.dtype(), dev);
    detail::raw_copy(dst, src);
    dst.impl()->requires_grad = impl_->requires_grad;
    return dst;
}

Tensor Tensor::to(DType dt) const {
    if (dtype() == dt) return *this;
    Tensor src = is_contiguous() ? *this : detail::materialize(*this);
    Tensor dst = Tensor::empty(shape(), dt, device());
    int64_t n = numel();
    if (n == 0) return dst;

    if (!is_cuda()) {
        // Host conversion path (float32 <-> int32 only)
        if (dtype() == DType::Float32 && dt == DType::Int32) {
            const float* s = src.data<float>();
            int32_t* d = dst.data<int32_t>();
            for (int64_t i = 0; i < n; ++i) d[i] = static_cast<int32_t>(s[i]);
            return dst;
        }
        if (dtype() == DType::Int32 && dt == DType::Float32) {
            const int32_t* s = src.data<int32_t>();
            float* d = dst.data<float>();
            for (int64_t i = 0; i < n; ++i) d[i] = static_cast<float>(s[i]);
            return dst;
        }
        throw std::runtime_error("unsupported CPU dtype conversion: " +
                                 dtype_name(dtype()) + " -> " + dtype_name(dt));
    }

    int grid = kernels::grid1d(n), block = kernels::kBlockSize;
    if (dtype() == DType::Float32 && dt == DType::Float16)
        kernels::cast_f32_to_f16<<<grid, block>>>(dst.data<__half>(), src.data<float>(), n);
    else if (dtype() == DType::Float16 && dt == DType::Float32)
        kernels::cast_f16_to_f32<<<grid, block>>>(dst.data<float>(), src.data<__half>(), n);
    else if (dtype() == DType::Float32 && dt == DType::BFloat16)
        kernels::cast_f32_to_bf16<<<grid, block>>>(dst.data<__nv_bfloat16>(), src.data<float>(), n);
    else if (dtype() == DType::BFloat16 && dt == DType::Float32)
        kernels::cast_bf16_to_f32<<<grid, block>>>(dst.data<float>(), src.data<__nv_bfloat16>(), n);
    else if (dtype() == DType::Float32 && dt == DType::Int32)
        kernels::cast_kernel<float, int32_t><<<grid, block>>>(dst.data<int32_t>(), src.data<float>(), n);
    else if (dtype() == DType::Int32 && dt == DType::Float32)
        kernels::cast_kernel<int32_t, float><<<grid, block>>>(dst.data<float>(), src.data<int32_t>(), n);
    else
        throw std::runtime_error("unsupported dtype conversion: " +
                                 dtype_name(dtype()) + " -> " + dtype_name(dt));
    CUDA_CHECK_LAST();
    return dst;
}

// ===============================================================
// In-place operations (not tracked by autograd)
// ===============================================================
Tensor& Tensor::fill_(float val) {
    int64_t n = numel();
    if (n == 0) return *this;
    if (!is_contiguous())
        throw std::runtime_error("fill_: tensor must be contiguous");
    if (is_cuda()) {
        int grid = kernels::grid1d(n), block = kernels::kBlockSize;
        switch (dtype()) {
            case DType::Float32:
                kernels::fill_kernel<float><<<grid, block>>>(data<float>(), val, n); break;
            case DType::Int32:
                kernels::fill_kernel<int32_t><<<grid, block>>>(data<int32_t>(),
                    static_cast<int32_t>(val), n); break;
            default:
                throw std::runtime_error("fill_: unsupported dtype " + dtype_name(dtype()));
        }
        CUDA_CHECK_LAST();
    } else {
        if (dtype() == DType::Float32) {
            float* p = data<float>();
            for (int64_t i = 0; i < n; ++i) p[i] = val;
        } else if (dtype() == DType::Int32) {
            int32_t* p = data<int32_t>();
            for (int64_t i = 0; i < n; ++i) p[i] = static_cast<int32_t>(val);
        } else {
            throw std::runtime_error("fill_: unsupported dtype " + dtype_name(dtype()));
        }
    }
    return *this;
}

Tensor& Tensor::zero_() {
    size_t bytes = static_cast<size_t>(numel()) * dtype_size(dtype());
    if (!bytes) return *this;
    if (!is_contiguous()) return fill_(0.f);
    if (is_cuda()) CUDA_CHECK(cudaMemset(data_ptr(), 0, bytes));
    else           std::memset(data_ptr(), 0, bytes);
    return *this;
}

Tensor& Tensor::copy_(const Tensor& src) {
    if (numel() != src.numel())
        throw std::runtime_error("copy_: element count mismatch (" +
                                 std::to_string(numel()) + " vs " + std::to_string(src.numel()) + ")");
    Tensor s = src.is_contiguous() ? src : detail::materialize(src);
    if (s.dtype() != dtype()) s = s.to(dtype());
    if (!is_contiguous())
        throw std::runtime_error("copy_: destination must be contiguous");
    detail::raw_copy(*this, s);
    return *this;
}

Tensor& Tensor::uniform_(float lo, float hi) {
    detail::check_cuda(*this, "uniform_");
    detail::check_float(*this, "uniform_");
    int64_t n = numel();
    if (!n) return *this;
    kernels::uniform_random_kernel<<<kernels::grid1d(n), kernels::kBlockSize>>>(
        data<float>(), n, lo, hi, detail::rng_seed());
    CUDA_CHECK_LAST();
    return *this;
}

Tensor& Tensor::normal_(float mean, float stddev) {
    detail::check_cuda(*this, "normal_");
    detail::check_float(*this, "normal_");
    int64_t n = numel();
    if (!n) return *this;
    kernels::normal_random_kernel<<<kernels::grid1d(n), kernels::kBlockSize>>>(
        data<float>(), n, mean, stddev, detail::rng_seed());
    CUDA_CHECK_LAST();
    return *this;
}

Tensor& Tensor::add_(const Tensor& other, float alpha) {
    detail::check_cuda(*this, "add_");
    detail::check_float(*this, "add_");
    if (other.numel() != numel())
        throw std::runtime_error("add_: shape mismatch " + shape_to_string(shape()) +
                                 " vs " + shape_to_string(other.shape()));
    Tensor o = other.is_contiguous() ? other : detail::materialize(other);
    int64_t n = numel();
    kernels::binary_kernel<kernels::AxpbyOp><<<kernels::grid1d(n), kernels::kBlockSize>>>(
        data<float>(), data<float>(), o.data<float>(), n, kernels::AxpbyOp{1.f, alpha});
    CUDA_CHECK_LAST();
    return *this;
}

Tensor& Tensor::mul_(float scalar) {
    detail::check_cuda(*this, "mul_");
    detail::check_float(*this, "mul_");
    int64_t n = numel();
    kernels::unary_kernel<kernels::MulScalarOp><<<kernels::grid1d(n), kernels::kBlockSize>>>(
        data<float>(), data<float>(), n, kernels::MulScalarOp{scalar});
    CUDA_CHECK_LAST();
    return *this;
}

// ===============================================================
// Host access
// ===============================================================
float Tensor::item() const {
    if (numel() != 1)
        throw std::runtime_error("item(): tensor has " + std::to_string(numel()) + " elements");
    Tensor c = is_contiguous() ? *this : detail::materialize(*this);
    if (c.dtype() == DType::Int32) {
        int32_t v = 0;
        if (c.is_cuda()) CUDA_CHECK(cudaMemcpy(&v, c.data_ptr(), sizeof(int32_t), cudaMemcpyDeviceToHost));
        else             v = *c.data<int32_t>();
        return static_cast<float>(v);
    }
    Tensor f = (c.dtype() == DType::Float32) ? c : c.to(DType::Float32);
    float v = 0.f;
    if (f.is_cuda()) CUDA_CHECK(cudaMemcpy(&v, f.data_ptr(), sizeof(float), cudaMemcpyDeviceToHost));
    else             v = *f.data<float>();
    return v;
}

std::vector<float> Tensor::to_vector() const {
    Tensor c = is_contiguous() ? *this : detail::materialize(*this);
    if (c.dtype() != DType::Float32) c = c.to(DType::Float32);
    std::vector<float> host(static_cast<size_t>(c.numel()));
    if (!host.empty()) {
        if (c.is_cuda())
            CUDA_CHECK(cudaMemcpy(host.data(), c.data_ptr(), host.size() * sizeof(float),
                                  cudaMemcpyDeviceToHost));
        else
            std::memcpy(host.data(), c.data_ptr(), host.size() * sizeof(float));
    }
    return host;
}

std::vector<int32_t> Tensor::to_int_vector() const {
    Tensor c = is_contiguous() ? *this : detail::materialize(*this);
    if (c.dtype() != DType::Int32) c = c.to(DType::Int32);
    std::vector<int32_t> host(static_cast<size_t>(c.numel()));
    if (!host.empty()) {
        if (c.is_cuda())
            CUDA_CHECK(cudaMemcpy(host.data(), c.data_ptr(), host.size() * sizeof(int32_t),
                                  cudaMemcpyDeviceToHost));
        else
            std::memcpy(host.data(), c.data_ptr(), host.size() * sizeof(int32_t));
    }
    return host;
}

// ===============================================================
// Formatting
// ===============================================================
namespace {
void format_recursive(std::ostringstream& oss, const std::vector<float>& data,
                      const Shape& shape, const Strides& strides, int dim,
                      int64_t offset, int max_entries) {
    if (dim == static_cast<int>(shape.size())) {
        oss << std::setprecision(4) << data[offset];
        return;
    }
    oss << "[";
    int64_t n = shape[dim];
    int64_t limit = std::min<int64_t>(n, max_entries);
    for (int64_t i = 0; i < limit; ++i) {
        if (i) oss << ", ";
        format_recursive(oss, data, shape, strides, dim + 1, offset + i * strides[dim], max_entries);
    }
    if (limit < n) oss << ", ...";
    oss << "]";
}
} // namespace

std::string Tensor::str(int max_entries) const {
    if (!defined()) return "Tensor(undefined)";
    std::ostringstream oss;
    oss << "Tensor(shape=" << shape_to_string(shape())
        << ", dtype=" << dtype_name(dtype())
        << ", device=" << device().str();
    if (requires_grad()) oss << ", requires_grad=True";
    if (impl_->grad_fn)  oss << ", grad_fn=" << impl_->grad_fn->name();
    oss << ")";

    if (numel() > 0 && numel() <= 4096 &&
        (dtype() == DType::Float32 || dtype() == DType::Int32)) {
        Tensor c = is_contiguous() ? *this : detail::materialize(*this);
        std::vector<float> host = c.to_vector();
        oss << "\n";
        format_recursive(oss, host, c.shape(), contiguous_strides(c.shape()), 0, 0, max_entries);
    }
    return oss.str();
}

void Tensor::print() const { std::cout << str() << std::endl; }

} // namespace novatorch
