#include "tensor.h"
#include "device.h"
#include "../cuda/memory_pool.h"
#include "../cuda/kernels/elementwise.cuh"
#include "../cuda/kernels/reduction.cuh"
#include "../cuda/kernels/matmul.cuh"
#include "../autograd/engine.h"
#include "../autograd/node.h"
#include <sstream>
#include <iostream>
#include <random>
#include <numeric>
#include <cstring>
#include <cassert>

namespace titancore {

// ---------------------------------------------------------------
// Storage
// ---------------------------------------------------------------
Storage::Storage(size_t bytes, Device dev, bool pinned)
    : nbytes(bytes), device(dev), is_pinned(pinned)
{
    if (bytes == 0) { data_ptr = nullptr; return; }
    if (dev.is_cuda()) {
        CUDA_CHECK(cudaSetDevice(dev.index));
        data_ptr = cuda::cuda_malloc(bytes, dev.index);
    } else {
        if (pinned) {
            CUDA_CHECK(cudaMallocHost(&data_ptr, bytes));
        } else {
            data_ptr = std::malloc(bytes);
        }
    }
}

Storage::~Storage() {
    if (!data_ptr) return;
    if (device.is_cuda()) {
        cuda::cuda_free(data_ptr, device.index);
    } else {
        if (is_pinned) cudaFreeHost(data_ptr);
        else std::free(data_ptr);
    }
}

// ---------------------------------------------------------------
// TensorImpl helpers
// ---------------------------------------------------------------
static Strides compute_contiguous_strides(const Shape& shape) {
    int ndim = static_cast<int>(shape.size());
    Strides s(ndim, 1);
    for (int i = ndim - 2; i >= 0; --i)
        s[i] = s[i+1] * shape[i+1];
    return s;
}

TensorImpl::TensorImpl(const Shape& shape, DType dtype, Device device)
    : shape_(shape), dtype_(dtype), device_(device)
{
    strides_ = compute_contiguous_strides(shape);
    size_t bytes = numel() * dtype_size(dtype);
    storage_ = std::make_shared<Storage>(bytes, device);
    storage_offset_ = 0;
}

TensorImpl::TensorImpl(const Shape& shape, const Strides& strides,
                        DType dtype, Device device,
                        std::shared_ptr<Storage> storage, size_t offset)
    : shape_(shape), strides_(strides), dtype_(dtype), device_(device),
      storage_(std::move(storage)), storage_offset_(offset) {}

int64_t TensorImpl::numel() const {
    if (shape_.empty()) return 1;
    int64_t n = 1;
    for (auto d : shape_) n *= d;
    return n;
}

int64_t TensorImpl::size(int dim) const {
    int d = (dim < 0) ? dim + static_cast<int>(shape_.size()) : dim;
    return shape_.at(d);
}

bool TensorImpl::is_contiguous() const {
    auto expected = compute_contiguous_strides(shape_);
    return strides_ == expected;
}

void* TensorImpl::data_ptr() const {
    char* base = static_cast<char*>(storage_->data_ptr);
    return base + storage_offset_ * dtype_size(dtype_);
}

// ---------------------------------------------------------------
// Tensor factory methods
// ---------------------------------------------------------------
Tensor Tensor::empty(const Shape& shape, DType dtype, Device device) {
    auto impl = std::make_shared<TensorImpl>(shape, dtype, device);
    return Tensor(impl);
}

Tensor Tensor::zeros(const Shape& shape, DType dtype, Device device) {
    auto t = empty(shape, dtype, device);
    if (device.is_cuda()) {
        CUDA_CHECK(cudaMemset(t.data_ptr(), 0, t.numel() * dtype_size(dtype)));
    } else {
        std::memset(t.data_ptr(), 0, t.numel() * dtype_size(dtype));
    }
    return t;
}

Tensor Tensor::ones(const Shape& shape, DType dtype, Device device) {
    auto t = zeros(shape, dtype, device);
    // Fill with 1.0 via kernel
    if (device.is_cuda() && dtype == DType::Float32) {
        int64_t n = t.numel();
        kernels::elementwise_scalar_kernel<float, kernels::FillOp>
            <<<kernels::grid1d(n), kernels::kBlockSize>>>(
            t.data<float>(), t.data<float>(), 1.f, n, kernels::FillOp{1.f});
    }
    return t;
}

Tensor Tensor::rand(const Shape& shape, DType dtype, Device device) {
    auto t = empty(shape, dtype, device);
    if (device.is_cuda() && dtype == DType::Float32) {
        int64_t n = t.numel();
        static std::random_device rd;
        static std::mt19937_64 gen(rd());
        unsigned long long seed = gen();
        kernels::uniform_random_kernel
            <<<kernels::grid1d(n), kernels::kBlockSize>>>(
            t.data<float>(), n, seed);
    }
    return t;
}

Tensor Tensor::randn(const Shape& shape, DType dtype, Device device) {
    auto t = empty(shape, dtype, device);
    if (device.is_cuda() && dtype == DType::Float32) {
        int64_t n = t.numel();
        static std::random_device rd;
        static std::mt19937_64 gen(rd());
        unsigned long long seed = gen();
        kernels::normal_random_kernel
            <<<kernels::grid1d(n), kernels::kBlockSize>>>(
            t.data<float>(), n, 0.f, 1.f, seed);
    }
    return t;
}

Tensor Tensor::from_data(const void* data, const Shape& shape, DType dtype,
                          Device src_device, Device dst_device) {
    auto t = empty(shape, dtype, dst_device);
    size_t bytes = t.numel() * dtype_size(dtype);
    if (dst_device.is_cuda()) {
        cudaMemcpyKind kind = src_device.is_cuda()
            ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
        CUDA_CHECK(cudaMemcpy(t.data_ptr(), data, bytes, kind));
    } else {
        std::memcpy(t.data_ptr(), data, bytes);
    }
    return t;
}

Tensor Tensor::arange(float start, float stop, float step, DType dtype, Device device) {
    int64_t n = static_cast<int64_t>(std::ceil((stop - start) / step));
    auto t = empty({n}, dtype, device);
    if (device.is_cuda() && dtype == DType::Float32) {
        // Fill on CPU then copy
        std::vector<float> host(n);
        for (int64_t i = 0; i < n; ++i) host[i] = start + i * step;
        CUDA_CHECK(cudaMemcpy(t.data_ptr(), host.data(), n * sizeof(float),
                              cudaMemcpyHostToDevice));
    }
    return t;
}

// ---------------------------------------------------------------
// Device/dtype transfer
// ---------------------------------------------------------------
Tensor Tensor::to(Device dev) const {
    if (device() == dev) return *this;
    auto dst = Tensor::empty(shape(), dtype(), dev);
    size_t bytes = numel() * dtype_size(dtype());
    cudaMemcpyKind kind;
    if (device().is_cpu() && dev.is_cuda())      kind = cudaMemcpyHostToDevice;
    else if (device().is_cuda() && dev.is_cpu()) kind = cudaMemcpyDeviceToHost;
    else                                          kind = cudaMemcpyDeviceToDevice;
    CUDA_CHECK(cudaMemcpy(dst.data_ptr(), data_ptr(), bytes, kind));
    return dst;
}

Tensor Tensor::to(DType dt) const {
    if (dtype() == dt) return *this;
    auto dst = Tensor::empty(shape(), dt, device());
    int64_t n = numel();
    if (device().is_cuda()) {
        if (dtype() == DType::Float32 && dt == DType::Float16) {
            kernels::cast_kernel<float, __half>
                <<<kernels::grid1d(n), kernels::kBlockSize>>>(
                dst.data<__half>(), data<float>(), n);
        } else if (dtype() == DType::Float16 && dt == DType::Float32) {
            kernels::cast_kernel<__half, float>
                <<<kernels::grid1d(n), kernels::kBlockSize>>>(
                dst.data<float>(), data<__half>(), n);
        }
        // More casts can be added similarly
    }
    return dst;
}

// ---------------------------------------------------------------
// View / reshape
// ---------------------------------------------------------------
Tensor Tensor::reshape(const Shape& new_shape) const {
    // Compute size and verify
    int64_t total = numel();
    int64_t inferred = 1;
    int infer_idx = -1;
    for (int i = 0; i < (int)new_shape.size(); ++i) {
        if (new_shape[i] == -1) { infer_idx = i; continue; }
        inferred *= new_shape[i];
    }
    Shape actual = new_shape;
    if (infer_idx >= 0) actual[infer_idx] = total / inferred;

    if (!is_contiguous()) return contiguous().reshape(actual);

    auto strides = compute_contiguous_strides(actual);
    auto new_impl = std::make_shared<TensorImpl>(
        actual, strides, dtype(), device(),
        impl_->storage(), impl_->storage_offset());
    new_impl->requires_grad  = impl_->requires_grad;
    new_impl->grad_fn        = impl_->grad_fn;
    return Tensor(new_impl);
}

Tensor Tensor::view(const Shape& shape) const { return reshape(shape); }

Tensor Tensor::contiguous() const {
    if (is_contiguous()) return *this;
    auto dst = Tensor::empty(shape(), dtype(), device());
    // Simple element-wise copy respecting strides would go here
    // For now, use cudaMemcpy for contiguous source
    CUDA_CHECK(cudaMemcpy(dst.data_ptr(), data_ptr(),
                          numel() * dtype_size(dtype()),
                          device().is_cuda() ? cudaMemcpyDeviceToDevice
                                             : cudaMemcpyHostToHost));
    return dst;
}

Tensor Tensor::transpose(int dim0, int dim1) const {
    int ndim = static_cast<int>(shape().size());
    if (dim0 < 0) dim0 += ndim;
    if (dim1 < 0) dim1 += ndim;
    Shape new_shape   = shape();
    Strides new_strides = strides();
    std::swap(new_shape[dim0],   new_shape[dim1]);
    std::swap(new_strides[dim0], new_strides[dim1]);
    auto new_impl = std::make_shared<TensorImpl>(
        new_shape, new_strides, dtype(), device(),
        impl_->storage(), impl_->storage_offset());
    return Tensor(new_impl);
}

Tensor Tensor::permute(const std::vector<int>& dims) const {
    Shape   new_shape(dims.size());
    Strides new_strides(dims.size());
    for (int i = 0; i < (int)dims.size(); ++i) {
        new_shape[i]   = shape()[dims[i]];
        new_strides[i] = strides()[dims[i]];
    }
    auto new_impl = std::make_shared<TensorImpl>(
        new_shape, new_strides, dtype(), device(),
        impl_->storage(), impl_->storage_offset());
    return Tensor(new_impl);
}

Tensor Tensor::unsqueeze(int dim) const {
    int ndim = static_cast<int>(shape().size());
    if (dim < 0) dim += ndim + 1;
    Shape   new_shape   = shape();
    Strides new_strides = strides();
    int64_t s = (dim < ndim) ? strides()[dim] * shape()[dim] : 1;
    new_shape.insert(new_shape.begin() + dim, 1);
    new_strides.insert(new_strides.begin() + dim, s);
    auto new_impl = std::make_shared<TensorImpl>(
        new_shape, new_strides, dtype(), device(),
        impl_->storage(), impl_->storage_offset());
    return Tensor(new_impl);
}

Tensor Tensor::squeeze(int dim) const {
    Shape   new_shape;
    Strides new_strides;
    for (int i = 0; i < ndim(); ++i) {
        if (dim >= 0 && i != dim) {
            new_shape.push_back(shape()[i]);
            new_strides.push_back(strides()[i]);
        } else if (dim < 0 && shape()[i] != 1) {
            new_shape.push_back(shape()[i]);
            new_strides.push_back(strides()[i]);
        }
    }
    if (new_shape.empty()) new_shape.push_back(1);
    auto new_impl = std::make_shared<TensorImpl>(
        new_shape, new_strides, dtype(), device(),
        impl_->storage(), impl_->storage_offset());
    return Tensor(new_impl);
}

Tensor Tensor::flatten(int start, int end) const {
    if (end < 0) end += static_cast<int>(ndim());
    Shape new_shape;
    int64_t flat = 1;
    for (int i = 0; i < ndim(); ++i) {
        if (i >= start && i <= end) flat *= shape()[i];
        else if (i == start)       new_shape.push_back(flat);
        else if (i < start || i > end) new_shape.push_back(shape()[i]);
    }
    new_shape.insert(new_shape.begin() + start, flat);
    // Remove duplicates from the logic above
    new_shape.clear();
    for (int i = 0; i < start; ++i) new_shape.push_back(shape()[i]);
    new_shape.push_back(flat);
    for (int i = end + 1; i < ndim(); ++i) new_shape.push_back(shape()[i]);
    return reshape(new_shape);
}

// ---------------------------------------------------------------
// In-place operations
// ---------------------------------------------------------------
Tensor& Tensor::fill_(float val) {
    if (device().is_cuda() && dtype() == DType::Float32) {
        int64_t n = numel();
        kernels::elementwise_scalar_kernel<float, kernels::FillOp>
            <<<kernels::grid1d(n), kernels::kBlockSize>>>(
            data<float>(), data<float>(), val, n, kernels::FillOp{val});
    }
    return *this;
}

Tensor& Tensor::zero_() { return fill_(0.f); }

Tensor& Tensor::copy_(const Tensor& src) {
    assert(numel() == src.numel());
    size_t bytes = numel() * dtype_size(dtype());
    cudaMemcpyKind kind = cudaMemcpyHostToHost;
    if (device().is_cuda() && src.device().is_cuda())    kind = cudaMemcpyDeviceToDevice;
    else if (device().is_cuda() && src.device().is_cpu()) kind = cudaMemcpyHostToDevice;
    else if (device().is_cpu() && src.device().is_cuda()) kind = cudaMemcpyDeviceToHost;
    CUDA_CHECK(cudaMemcpy(data_ptr(), src.data_ptr(), bytes, kind));
    return *this;
}

// ---------------------------------------------------------------
// Arithmetic operations (binary, via CUDA kernels)
// ---------------------------------------------------------------
#define IMPL_BINARY_OP(func_name, Op)                                       \
Tensor Tensor::func_name(const Tensor& o) const {                           \
    assert(numel() == o.numel() && "Shape mismatch in " #func_name);        \
    auto out = Tensor::empty(shape(), dtype(), device());                   \
    int64_t n = numel();                                                    \
    if (device().is_cuda() && dtype() == DType::Float32) {                 \
        kernels::elementwise_binary_kernel<float, kernels::Op>              \
            <<<kernels::grid1d(n), kernels::kBlockSize>>>(                  \
            out.data<float>(), data<float>(), o.data<float>(), n,           \
            kernels::Op{});                                                  \
    }                                                                        \
    return out;                                                              \
}

IMPL_BINARY_OP(mul, MulOp)
IMPL_BINARY_OP(div, DivOp)

Tensor Tensor::add(const Tensor& o, float alpha) const {
    auto out = Tensor::empty(shape(), dtype(), device());
    int64_t n = numel();
    if (device().is_cuda() && dtype() == DType::Float32) {
        kernels::axpby_kernel<float>
            <<<kernels::grid1d(n), kernels::kBlockSize>>>(
            out.data<float>(), data<float>(), o.data<float>(), 1.f, alpha, n);
    }
    return out;
}

Tensor Tensor::sub(const Tensor& o, float alpha) const {
    return add(o, -alpha);
}

Tensor Tensor::operator+(const Tensor& o) const { return add(o); }
Tensor Tensor::operator-(const Tensor& o) const { return sub(o); }
Tensor Tensor::operator*(const Tensor& o) const { return mul(o); }
Tensor Tensor::operator/(const Tensor& o) const { return div(o); }

Tensor Tensor::operator+(float s) const {
    auto sc = Tensor::empty({}, dtype(), device());
    if (device().is_cuda()) {
        CUDA_CHECK(cudaMemcpy(sc.data_ptr(), &s, sizeof(float), cudaMemcpyHostToDevice));
    }
    auto scalar_expanded = sc.expand(shape());
    return add(scalar_expanded);
}

Tensor Tensor::operator*(float s) const {
    auto out = Tensor::empty(shape(), dtype(), device());
    int64_t n = numel();
    if (device().is_cuda() && dtype() == DType::Float32) {
        kernels::elementwise_scalar_kernel<float, kernels::MulOp>
            <<<kernels::grid1d(n), kernels::kBlockSize>>>(
            out.data<float>(), data<float>(), s, n, kernels::MulOp{});
    }
    return out;
}

Tensor Tensor::operator-() const {
    auto out = Tensor::empty(shape(), dtype(), device());
    int64_t n = numel();
    if (device().is_cuda() && dtype() == DType::Float32) {
        kernels::elementwise_unary_kernel<float, kernels::NegOp>
            <<<kernels::grid1d(n), kernels::kBlockSize>>>(
            out.data<float>(), data<float>(), n, kernels::NegOp{});
    }
    return out;
}

Tensor& Tensor::operator+=(const Tensor& o) { *this = add(o); return *this; }
Tensor& Tensor::operator-=(const Tensor& o) { *this = sub(o); return *this; }
Tensor& Tensor::operator*=(const Tensor& o) { *this = mul(o); return *this; }
Tensor& Tensor::operator*=(float s)         { *this = (*this) * s; return *this; }

// ---------------------------------------------------------------
// Unary ops
// ---------------------------------------------------------------
#define IMPL_UNARY_OP(func_name, Op)                                        \
Tensor Tensor::func_name() const {                                          \
    auto out = Tensor::empty(shape(), dtype(), device());                   \
    int64_t n = numel();                                                    \
    if (device().is_cuda() && dtype() == DType::Float32) {                 \
        kernels::elementwise_unary_kernel<float, kernels::Op>               \
            <<<kernels::grid1d(n), kernels::kBlockSize>>>(                  \
            out.data<float>(), data<float>(), n, kernels::Op{});            \
    }                                                                        \
    return out;                                                              \
}

IMPL_UNARY_OP(sqrt, SqrtOp)
IMPL_UNARY_OP(exp,  ExpOp)
IMPL_UNARY_OP(log,  LogOp)
IMPL_UNARY_OP(abs,  AbsOp)
IMPL_UNARY_OP(neg,  NegOp)

Tensor Tensor::clamp(float lo, float hi) const {
    auto out = Tensor::empty(shape(), dtype(), device());
    int64_t n = numel();
    if (device().is_cuda() && dtype() == DType::Float32) {
        kernels::elementwise_unary_kernel<float, kernels::ClampOp>
            <<<kernels::grid1d(n), kernels::kBlockSize>>>(
            out.data<float>(), data<float>(), n, kernels::ClampOp{lo, hi});
    }
    return out;
}

Tensor Tensor::pow(float e) const {
    auto out = Tensor::empty(shape(), dtype(), device());
    int64_t n = numel();
    if (device().is_cuda() && dtype() == DType::Float32) {
        kernels::elementwise_unary_kernel<float, kernels::PowOp>
            <<<kernels::grid1d(n), kernels::kBlockSize>>>(
            out.data<float>(), data<float>(), n, kernels::PowOp{e});
    }
    return out;
}

// ---------------------------------------------------------------
// Matrix multiply
// ---------------------------------------------------------------
Tensor Tensor::matmul(const Tensor& o) const {
    assert(ndim() == 2 && o.ndim() == 2);
    int M = size(0), K = size(1), N = o.size(1);
    assert(K == o.size(0));
    auto out = Tensor::empty({M, N}, dtype(), device());
    if (device().is_cuda() && dtype() == DType::Float32) {
        kernels::launch_sgemm(
            out.data<float>(), data<float>(), o.data<float>(),
            M, N, K, 1.f, 0.f);
    }
    return out;
}

Tensor Tensor::bmm(const Tensor& o) const {
    assert(ndim() == 3 && o.ndim() == 3);
    int B = size(0), M = size(1), K = size(2), N = o.size(2);
    auto out = Tensor::empty({B, M, N}, dtype(), device());
    if (device().is_cuda() && dtype() == DType::Float32) {
        kernels::launch_batched_sgemm(
            out.data<float>(), data<float>(), o.data<float>(),
            B, M, N, K, 1.f, 0.f);
    }
    return out;
}

// ---------------------------------------------------------------
// Reductions
// ---------------------------------------------------------------
Tensor Tensor::sum(int dim, bool keepdim) const {
    if (dim == -1) {
        auto out = Tensor::zeros({1}, dtype(), device());
        int64_t n = numel();
        if (device().is_cuda() && dtype() == DType::Float32) {
            kernels::reduce_sum_kernel<float>
                <<<kernels::grid1d(n), kernels::kBlockSize>>>(
                out.data<float>(), data<float>(), n);
        }
        return keepdim ? out.reshape(Shape(ndim(), 1)) : out;
    }
    // Dim-wise reduction
    Shape out_shape = shape();
    out_shape[dim] = 1;
    auto out = Tensor::zeros(out_shape, dtype(), device());
    if (device().is_cuda() && dtype() == DType::Float32) {
        // Reshape to [M, N] where N = shape[dim]
        int M = 1, N = size(dim);
        for (int i = 0; i < ndim(); ++i) if (i != dim) M *= size(i);
        // Simplified: assumes dim is last
        kernels::row_reduce_sum_kernel<float>
            <<<M, kernels::kBlockSize>>>(
            out.data<float>(), data<float>(), M, N);
    }
    if (!keepdim) out = out.squeeze(dim);
    return out;
}

Tensor Tensor::mean(int dim, bool keepdim) const {
    auto s = sum(dim, keepdim);
    float n = (dim == -1) ? (float)numel() : (float)size(dim);
    return s * (1.f / n);
}

Tensor Tensor::max(int dim, bool keepdim) const {
    if (dim == -1) dim = static_cast<int>(ndim()) - 1;
    int M = 1, N = size(dim);
    for (int i = 0; i < ndim(); ++i) if (i != dim) M *= size(i);
    Shape out_shape = shape();
    out_shape[dim] = 1;
    auto out = Tensor::empty(out_shape, dtype(), device());
    if (device().is_cuda() && dtype() == DType::Float32) {
        kernels::row_reduce_max_kernel<float>
            <<<M, kernels::kBlockSize>>>(
            out.data<float>(), nullptr, data<float>(), M, N);
    }
    if (!keepdim) out = out.squeeze(dim);
    return out;
}

Tensor Tensor::argmax(int dim) const {
    if (dim < 0) dim += static_cast<int>(ndim());
    int M = 1, N = size(dim);
    for (int i = 0; i < ndim(); ++i) if (i != dim) M *= size(i);
    Shape out_shape = shape();
    out_shape[dim] = 1;
    auto out_idx = Tensor::empty(out_shape, DType::Int32, device());
    if (device().is_cuda() && dtype() == DType::Float32) {
        kernels::row_reduce_max_kernel<float>
            <<<M, kernels::kBlockSize>>>(
            nullptr, out_idx.data<int>(), data<float>(), M, N);
    }
    return out_idx.squeeze(dim);
}

// ---------------------------------------------------------------
// Clone
// ---------------------------------------------------------------
Tensor Tensor::clone() const {
    auto dst = Tensor::empty(shape(), dtype(), device());
    dst.copy_(*this);
    if (impl_->requires_grad) dst.set_requires_grad(true);
    return dst;
}

Tensor Tensor::detach() const {
    auto new_impl = std::make_shared<TensorImpl>(
        shape(), strides(), dtype(), device(),
        impl_->storage(), impl_->storage_offset());
    new_impl->requires_grad = false;
    new_impl->grad_fn       = nullptr;
    return Tensor(new_impl);
}

// ---------------------------------------------------------------
// Expand (broadcast without copy)
// ---------------------------------------------------------------
Tensor Tensor::expand(const Shape& new_shape) const {
    int ndim_new = static_cast<int>(new_shape.size());
    int ndim_src = static_cast<int>(ndim());
    Shape   es = new_shape;
    Strides new_strides(ndim_new, 0);

    for (int i = 0; i < ndim_new; ++i) {
        int j = ndim_src - ndim_new + i;
        if (j < 0) {
            new_strides[i] = 0;
        } else if (shape()[j] == 1) {
            new_strides[i] = 0;
        } else {
            assert(shape()[j] == es[i]);
            new_strides[i] = strides()[j];
        }
    }
    auto new_impl = std::make_shared<TensorImpl>(
        es, new_strides, dtype(), device(),
        impl_->storage(), impl_->storage_offset());
    return Tensor(new_impl);
}

// ---------------------------------------------------------------
// Cat / Stack
// ---------------------------------------------------------------
Tensor Tensor::cat(const std::vector<Tensor>& ts, int dim) {
    assert(!ts.empty());
    int64_t total = 0;
    for (auto& t : ts) total += t.size(dim);
    Shape out_shape = ts[0].shape();
    out_shape[dim] = total;
    auto out = Tensor::empty(out_shape, ts[0].dtype(), ts[0].device());

    int64_t offset = 0;
    for (auto& t : ts) {
        int64_t slice = t.size(dim);
        size_t bytes  = t.numel() * dtype_size(t.dtype());
        // Simplified: assumes contiguous and dim=0 or last dim
        CUDA_CHECK(cudaMemcpy(
            static_cast<char*>(out.data_ptr()) + offset * dtype_size(out.dtype()),
            t.data_ptr(), bytes, cudaMemcpyDeviceToDevice));
        offset += slice;
    }
    return out;
}

Tensor Tensor::stack(const std::vector<Tensor>& ts, int dim) {
    std::vector<Tensor> unsqueezed;
    unsqueezed.reserve(ts.size());
    for (auto& t : ts) unsqueezed.push_back(t.unsqueeze(dim));
    return cat(unsqueezed, dim);
}

// ---------------------------------------------------------------
// Debug print
// ---------------------------------------------------------------
std::string Tensor::str(int max_entries) const {
    std::ostringstream oss;
    oss << "Tensor(shape=[";
    for (int i = 0; i < ndim(); ++i) {
        if (i > 0) oss << ", ";
        oss << size(i);
    }
    oss << "], dtype=" << dtype_name(dtype())
        << ", device=" << device().str()
        << ", requires_grad=" << requires_grad() << ")\n";

    if (numel() <= max_entries && dtype() == DType::Float32 && device().is_cpu()) {
        const float* p = data<float>();
        oss << "[";
        for (int64_t i = 0; i < numel(); ++i) {
            if (i > 0) oss << ", ";
            oss << p[i];
        }
        oss << "]";
    }
    return oss.str();
}

void Tensor::print() const { std::cout << str() << "\n"; }

// ---------------------------------------------------------------
// Autograd methods
// ---------------------------------------------------------------
void Tensor::backward(const Tensor& grad) {
    autograd::Engine::instance().run_backward(*this, grad);
}

Tensor& Tensor::grad() const {
    if (!impl_->grad)
        throw std::runtime_error("Tensor has no gradient");
    return *impl_->grad;
}

Tensor Tensor::detach_() {
    impl_->requires_grad = false;
    impl_->grad_fn       = nullptr;
    return *this;
}

// ---------------------------------------------------------------
// Standalone function aliases
// ---------------------------------------------------------------
Tensor add(const Tensor& a, const Tensor& b)  { return a.add(b); }
Tensor sub(const Tensor& a, const Tensor& b)  { return a.sub(b); }
Tensor mul(const Tensor& a, const Tensor& b)  { return a.mul(b); }
Tensor div(const Tensor& a, const Tensor& b)  { return a.div(b); }
Tensor matmul(const Tensor& a, const Tensor& b){ return a.matmul(b); }
Tensor bmm(const Tensor& a, const Tensor& b)  { return a.bmm(b); }
Tensor pow(const Tensor& a, float e)           { return a.pow(e); }
Tensor sqrt(const Tensor& a)                   { return a.sqrt(); }
Tensor exp(const Tensor& a)                    { return a.exp(); }
Tensor log(const Tensor& a)                    { return a.log(); }
Tensor abs(const Tensor& a)                    { return a.abs(); }
Tensor neg(const Tensor& a)                    { return a.neg(); }
Tensor clamp(const Tensor& a, float lo, float hi){ return a.clamp(lo, hi); }
Tensor sum(const Tensor& a, int dim, bool k)   { return a.sum(dim, k); }
Tensor mean(const Tensor& a, int dim, bool k)  { return a.mean(dim, k); }
Tensor max(const Tensor& a, int dim, bool k)   { return a.max(dim, k); }
Tensor cat(const std::vector<Tensor>& ts, int dim)   { return Tensor::cat(ts, dim); }
Tensor stack(const std::vector<Tensor>& ts, int dim) { return Tensor::stack(ts, dim); }
Tensor transpose(const Tensor& a, int d0, int d1)    { return a.transpose(d0, d1); }
Tensor reshape(const Tensor& a, const Shape& shape)  { return a.reshape(shape); }

} // namespace titancore
