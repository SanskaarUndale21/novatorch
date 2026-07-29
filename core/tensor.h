#pragma once
#include <vector>
#include <memory>
#include <string>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <initializer_list>
#include <cuda_runtime.h>

#include "dtype.h"
#include "device.h"
#include "../cuda/memory_pool.h"

namespace novatorch {

class TensorImpl;
class Tensor;
namespace autograd {
class AutogradNode;
class AccumulateGrad;
}

using Shape   = std::vector<int64_t>;
using Strides = std::vector<int64_t>;
using GradFn  = std::shared_ptr<autograd::AutogradNode>;

// Maximum rank supported by the strided kernels
constexpr int kMaxDims = 8;

// Reference-counted raw storage
struct Storage {
    void*  data_ptr  = nullptr;
    size_t nbytes    = 0;
    Device device;
    bool   is_pinned = false;

    Storage() = default;
    Storage(size_t bytes, Device dev, bool pinned = false);
    ~Storage();

    Storage(const Storage&)            = delete;
    Storage& operator=(const Storage&) = delete;
};

// Core tensor implementation: shape/strides/storage + autograd metadata
class TensorImpl {
public:
    TensorImpl() = default;
    TensorImpl(const Shape& shape, DType dtype, Device device);
    TensorImpl(const Shape& shape, const Strides& strides, DType dtype, Device device,
               std::shared_ptr<Storage> storage, int64_t storage_offset = 0);

    int64_t numel() const;
    int64_t ndim()  const { return static_cast<int64_t>(shape_.size()); }
    const Shape&   shape()   const { return shape_; }
    const Strides& strides() const { return strides_; }
    int64_t size(int dim)    const;
    DType   dtype()  const { return dtype_; }
    Device  device() const { return device_; }
    bool    is_contiguous() const;

    void* data_ptr()       const;
    template<typename T> T* data()             { return static_cast<T*>(data_ptr()); }
    template<typename T> const T* data() const { return static_cast<const T*>(data_ptr()); }

    const std::shared_ptr<Storage>& storage() const { return storage_; }
    int64_t storage_offset()                  const { return storage_offset_; }

    // ---- autograd state ----
    bool                    requires_grad = false;
    std::shared_ptr<Tensor> grad;              // accumulated gradient (leaf tensors)
    GradFn                  grad_fn;           // node that produced this tensor
    int                     output_nr = 0;     // which output of grad_fn
    // Weak: the graph owns the accumulator, the tensor only caches it
    std::weak_ptr<autograd::AccumulateGrad> grad_accumulator;

    std::string name;

private:
    Shape    shape_;
    Strides  strides_;
    DType    dtype_ = DType::Float32;
    Device   device_;
    std::shared_ptr<Storage> storage_;
    int64_t  storage_offset_ = 0;
};

// High-level user-facing tensor handle
class Tensor {
public:
    Tensor() = default;
    explicit Tensor(std::shared_ptr<TensorImpl> impl) : impl_(std::move(impl)) {}

    // ---- factories ----
    static Tensor empty(const Shape& shape, DType dtype = DType::Float32,
                        Device device = Device::cuda());
    static Tensor zeros(const Shape& shape, DType dtype = DType::Float32,
                        Device device = Device::cuda());
    static Tensor ones(const Shape& shape, DType dtype = DType::Float32,
                       Device device = Device::cuda());
    static Tensor full(const Shape& shape, float value, DType dtype = DType::Float32,
                       Device device = Device::cuda());
    static Tensor rand(const Shape& shape, DType dtype = DType::Float32,
                       Device device = Device::cuda());
    static Tensor randn(const Shape& shape, DType dtype = DType::Float32,
                        Device device = Device::cuda());
    static Tensor randint(int64_t low, int64_t high, const Shape& shape,
                          DType dtype = DType::Int32, Device device = Device::cuda());
    static Tensor from_data(const void* data, const Shape& shape,
                            DType dtype = DType::Float32,
                            Device src_device = Device::cpu(),
                            Device dst_device = Device::cuda());
    static Tensor arange(float start, float stop, float step = 1.0f,
                         DType dtype = DType::Float32,
                         Device device = Device::cuda());
    static Tensor scalar(float value, Device device = Device::cuda());

    // Same shape/dtype/device as `other`
    static Tensor empty_like(const Tensor& other);
    static Tensor zeros_like(const Tensor& other);
    static Tensor ones_like(const Tensor& other);

    // ---- properties ----
    bool    defined()       const { return impl_ != nullptr; }
    int64_t numel()         const { return impl_->numel(); }
    int64_t ndim()          const { return impl_->ndim(); }
    const Shape&   shape()  const { return impl_->shape(); }
    const Strides& strides()const { return impl_->strides(); }
    int64_t size(int dim)   const { return impl_->size(dim); }
    DType   dtype()         const { return impl_->dtype(); }
    Device  device()        const { return impl_->device(); }
    bool    is_cuda()       const { return impl_->device().is_cuda(); }
    bool    is_contiguous() const { return impl_->is_contiguous(); }
    int64_t storage_offset()const { return impl_->storage_offset(); }

    void* data_ptr()        const { return impl_->data_ptr(); }
    template<typename T> T*       data()       { return impl_->data<T>(); }
    template<typename T> const T* data() const { return impl_->data<T>(); }

    TensorImpl*       impl()       { return impl_.get(); }
    const TensorImpl* impl() const { return impl_.get(); }
    const std::shared_ptr<TensorImpl>& impl_ptr() const { return impl_; }

    // ---- autograd ----
    bool    requires_grad()           const { return impl_->requires_grad; }
    Tensor& set_requires_grad(bool v);
    bool    has_grad()                const { return impl_ && impl_->grad != nullptr; }
    Tensor  grad()                    const;
    void    set_grad(const Tensor& g);
    void    clear_grad()                    { if (impl_) impl_->grad.reset(); }
    GradFn  grad_fn()                 const { return impl_->grad_fn; }
    bool    is_leaf()                 const { return !impl_->grad_fn; }

    void   backward(const Tensor& grad = Tensor(), bool retain_graph = false) const;
    Tensor detach()  const;
    Tensor& detach_();

    // ---- views / shape ----
    Tensor reshape(const Shape& shape) const;
    Tensor view(const Shape& shape)    const;
    Tensor squeeze(int dim = -1)       const;
    Tensor unsqueeze(int dim)          const;
    Tensor flatten(int start = 0, int end = -1) const;
    Tensor contiguous()                const;
    Tensor permute(const std::vector<int>& dims) const;
    Tensor transpose(int dim0, int dim1) const;
    Tensor t()                         const { return transpose(-2, -1); }
    Tensor expand(const Shape& shape)  const;
    Tensor broadcast_to(const Shape& shape) const { return expand(shape); }
    Tensor slice(int dim, int64_t start, int64_t end, int64_t step = 1) const;
    Tensor select(int dim, int64_t idx) const;
    Tensor narrow(int dim, int64_t start, int64_t length) const;
    Tensor index_select(int dim, const Tensor& index) const;

    // ---- device / dtype ----
    Tensor to(Device dev)  const;
    Tensor to(DType dt)    const;
    Tensor cpu()           const { return to(Device::cpu()); }
    Tensor cuda(int idx=0) const { return to(Device::cuda(idx)); }
    Tensor float32()  const { return to(DType::Float32); }
    Tensor float16()  const { return to(DType::Float16); }
    Tensor bfloat16() const { return to(DType::BFloat16); }
    Tensor int32()    const { return to(DType::Int32); }

    // ---- in-place (no autograd tracking; used for parameters/buffers) ----
    Tensor& fill_(float val);
    Tensor& zero_();
    Tensor& copy_(const Tensor& src);
    Tensor& uniform_(float lo = 0.f, float hi = 1.f);
    Tensor& normal_(float mean = 0.f, float std = 1.f);
    Tensor& add_(const Tensor& other, float alpha = 1.0f);
    Tensor& mul_(float scalar);

    // ---- differentiable math (defined in ops.cu) ----
    Tensor operator+(const Tensor& o) const;
    Tensor operator-(const Tensor& o) const;
    Tensor operator*(const Tensor& o) const;
    Tensor operator/(const Tensor& o) const;
    Tensor operator-()                const;
    Tensor operator+(float s)         const;
    Tensor operator-(float s)         const;
    Tensor operator*(float s)         const;
    Tensor operator/(float s)         const;
    Tensor& operator+=(const Tensor& o);
    Tensor& operator-=(const Tensor& o);
    Tensor& operator*=(const Tensor& o);
    Tensor& operator*=(float s);

    Tensor add(const Tensor& o, float alpha = 1.0f) const;
    Tensor sub(const Tensor& o, float alpha = 1.0f) const;
    Tensor mul(const Tensor& o) const;
    Tensor div(const Tensor& o) const;
    Tensor add_scalar(float s)  const;
    Tensor mul_scalar(float s)  const;
    Tensor rsub(float s)        const;   // s - self
    Tensor rdiv(float s)        const;   // s / self
    Tensor pow(float exp)       const;
    Tensor sqrt()               const;
    Tensor rsqrt()              const;
    Tensor exp()                const;
    Tensor log()                const;
    Tensor abs()                const;
    Tensor neg()                const;
    Tensor reciprocal()         const;
    Tensor clamp(float lo, float hi) const;
    Tensor sign()               const;
    Tensor maximum(const Tensor& o) const;
    Tensor minimum(const Tensor& o) const;

    // comparisons (non-differentiable, return Float32 0/1 masks)
    Tensor gt(float s) const;
    Tensor lt(float s) const;
    Tensor ge(float s) const;
    Tensor le(float s) const;
    Tensor eq(const Tensor& o) const;

    // ---- matrix ops ----
    Tensor matmul(const Tensor& o) const;
    Tensor mm(const Tensor& o)     const;
    Tensor bmm(const Tensor& o)    const;
    Tensor dot(const Tensor& o)    const;
    Tensor outer(const Tensor& o)  const;

    // ---- reductions ----
    Tensor sum(int dim = -1, bool keepdim = false)  const;
    Tensor mean(int dim = -1, bool keepdim = false) const;
    Tensor max(int dim = -1, bool keepdim = false)  const;
    Tensor min(int dim = -1, bool keepdim = false)  const;
    Tensor prod()                                   const;
    Tensor argmax(int dim = -1) const;
    Tensor argmin(int dim = -1) const;
    Tensor norm(float p = 2.0f, int dim = -1, bool keepdim = false) const;
    Tensor var(int dim = -1, bool keepdim = false, bool unbiased = true) const;
    Tensor std(int dim = -1, bool keepdim = false, bool unbiased = true) const;
    Tensor sum_all()  const { return sum(-1, false); }
    Tensor mean_all() const { return mean(-1, false); }

    // ---- joining ----
    static Tensor cat(const std::vector<Tensor>& tensors, int dim = 0);
    static Tensor stack(const std::vector<Tensor>& tensors, int dim = 0);

    Tensor clone() const;
    Tensor copy()  const { return clone(); }

    // ---- host access ----
    float   item() const;
    std::vector<float>   to_vector()     const;
    std::vector<int32_t> to_int_vector() const;

    std::string str(int max_entries = 16) const;
    void        print()                   const;

    std::string name() const { return impl_->name; }
    void        set_name(const std::string& n) { impl_->name = n; }

private:
    std::shared_ptr<TensorImpl> impl_;
};

inline Tensor operator+(float s, const Tensor& t) { return t.add_scalar(s); }
inline Tensor operator*(float s, const Tensor& t) { return t.mul_scalar(s); }
inline Tensor operator-(float s, const Tensor& t) { return t.rsub(s); }
inline Tensor operator/(float s, const Tensor& t) { return t.rdiv(s); }

// ---------------------------------------------------------------
// Shape helpers
// ---------------------------------------------------------------
int64_t numel_of(const Shape& shape);
Shape   broadcast_shapes(const Shape& a, const Shape& b);
Strides contiguous_strides(const Shape& shape);
std::string shape_to_string(const Shape& s);
int  normalize_dim(int dim, int64_t ndim);

// ---------------------------------------------------------------
// Free-function forms
// ---------------------------------------------------------------
Tensor add(const Tensor& a, const Tensor& b);
Tensor sub(const Tensor& a, const Tensor& b);
Tensor mul(const Tensor& a, const Tensor& b);
Tensor div(const Tensor& a, const Tensor& b);
Tensor matmul(const Tensor& a, const Tensor& b);
Tensor bmm(const Tensor& a, const Tensor& b);
Tensor pow(const Tensor& a, float exp);
Tensor sqrt(const Tensor& a);
Tensor exp(const Tensor& a);
Tensor log(const Tensor& a);
Tensor abs(const Tensor& a);
Tensor neg(const Tensor& a);
Tensor clamp(const Tensor& a, float lo, float hi);
Tensor sum(const Tensor& a, int dim = -1, bool keepdim = false);
Tensor mean(const Tensor& a, int dim = -1, bool keepdim = false);
Tensor max(const Tensor& a, int dim = -1, bool keepdim = false);
Tensor min(const Tensor& a, int dim = -1, bool keepdim = false);
Tensor cat(const std::vector<Tensor>& ts, int dim = 0);
Tensor stack(const std::vector<Tensor>& ts, int dim = 0);
Tensor transpose(const Tensor& a, int d0, int d1);
Tensor reshape(const Tensor& a, const Shape& shape);
Tensor where(const Tensor& cond, const Tensor& a, const Tensor& b);

} // namespace novatorch
