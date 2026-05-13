#pragma once
#include <vector>
#include <memory>
#include <string>
#include <functional>
#include <numeric>
#include <cassert>
#include <initializer_list>
#include <cuda_runtime.h>

#include "dtype.h"
#include "device.h"
#include "../cuda/memory_pool.h"

namespace novatorch {

class TensorImpl;
class Tensor;
namespace autograd { class AutogradNode; }

using Shape   = std::vector<int64_t>;
using Strides = std::vector<int64_t>;
using GradFn  = std::shared_ptr<autograd::AutogradNode>;

// Immutable reference-counted storage
struct Storage {
    void*  data_ptr  = nullptr;
    size_t nbytes    = 0;
    Device device;
    bool   is_pinned = false;

    Storage() = default;
    Storage(size_t bytes, Device dev, bool pinned = false);
    ~Storage();

    // No copy - always shared via shared_ptr
    Storage(const Storage&)            = delete;
    Storage& operator=(const Storage&) = delete;
};

// Core tensor implementation
class TensorImpl {
public:
    TensorImpl() = default;
    TensorImpl(const Shape& shape, DType dtype, Device device);
    TensorImpl(const Shape& shape, const Strides& strides, DType dtype, Device device,
               std::shared_ptr<Storage> storage, size_t storage_offset = 0);

    // Shape/stride helpers
    int64_t numel()    const;
    int64_t ndim()     const { return static_cast<int64_t>(shape_.size()); }
    const Shape&   shape()   const { return shape_; }
    const Strides& strides() const { return strides_; }
    int64_t size(int dim)    const;
    DType   dtype()  const { return dtype_; }
    Device  device() const { return device_; }
    bool    is_contiguous() const;

    void* data_ptr()       const;
    template<typename T> T* data()       { return static_cast<T*>(data_ptr()); }
    template<typename T> const T* data() const { return static_cast<const T*>(data_ptr()); }

    std::shared_ptr<Storage> storage() const { return storage_; }
    size_t storage_offset()            const { return storage_offset_; }

    // Autograd state
    bool       requires_grad = false;
    Tensor*    grad          = nullptr;  // accumulated gradient
    GradFn     grad_fn;                  // function that produced this tensor
    int        output_nr     = 0;        // which output of grad_fn

    std::string name;

private:
    Shape    shape_;
    Strides  strides_;
    DType    dtype_   = DType::Float32;
    Device   device_;
    std::shared_ptr<Storage> storage_;
    size_t   storage_offset_ = 0;
};

// High-level user-facing Tensor
class Tensor {
public:
    Tensor() = default;
    explicit Tensor(std::shared_ptr<TensorImpl> impl) : impl_(std::move(impl)) {}

    // Factory methods
    static Tensor empty(const Shape& shape, DType dtype = DType::Float32,
                        Device device = Device::cuda());
    static Tensor zeros(const Shape& shape, DType dtype = DType::Float32,
                        Device device = Device::cuda());
    static Tensor ones(const Shape& shape, DType dtype = DType::Float32,
                       Device device = Device::cuda());
    static Tensor rand(const Shape& shape, DType dtype = DType::Float32,
                       Device device = Device::cuda());
    static Tensor randn(const Shape& shape, DType dtype = DType::Float32,
                        Device device = Device::cuda());
    static Tensor from_data(const void* data, const Shape& shape,
                            DType dtype = DType::Float32,
                            Device src_device = Device::cpu(),
                            Device dst_device = Device::cuda());
    static Tensor arange(float start, float stop, float step = 1.0f,
                         DType dtype = DType::Float32,
                         Device device = Device::cuda());

    // Properties
    bool    defined()       const { return impl_ != nullptr; }
    int64_t numel()         const { return impl_->numel(); }
    int64_t ndim()          const { return impl_->ndim(); }
    Shape   shape()         const { return impl_->shape(); }
    Strides strides()       const { return impl_->strides(); }
    int64_t size(int dim)   const { return impl_->size(dim); }
    DType   dtype()         const { return impl_->dtype(); }
    Device  device()        const { return impl_->device(); }
    bool    is_cuda()       const { return impl_->device().is_cuda(); }
    bool    is_contiguous() const { return impl_->is_contiguous(); }

    void* data_ptr()        const { return impl_->data_ptr(); }
    template<typename T> T*       data()       { return impl_->data<T>(); }
    template<typename T> const T* data() const { return impl_->data<T>(); }

    TensorImpl*       impl()       { return impl_.get(); }
    const TensorImpl* impl() const { return impl_.get(); }
    std::shared_ptr<TensorImpl> impl_ptr() const { return impl_; }

    // Autograd
    bool    requires_grad()           const { return impl_->requires_grad; }
    Tensor& set_requires_grad(bool v)       { impl_->requires_grad = v; return *this; }
    bool    has_grad()                const { return impl_->grad != nullptr; }
    Tensor& grad()                    const;
    GradFn  grad_fn()                 const { return impl_->grad_fn; }
    bool    is_leaf()                 const { return !impl_->grad_fn; }

    void backward(const Tensor& grad = Tensor());
    Tensor detach() const;
    Tensor detach_() ;

    // View / reshape ops
    Tensor reshape(const Shape& shape) const;
    Tensor view(const Shape& shape)    const;
    Tensor squeeze(int dim = -1)       const;
    Tensor unsqueeze(int dim)          const;
    Tensor flatten(int start = 0, int end = -1) const;
    Tensor contiguous()                const;
    Tensor permute(const std::vector<int>& dims) const;
    Tensor transpose(int dim0, int dim1) const;
    Tensor expand(const Shape& shape)  const;
    Tensor slice(int dim, int64_t start, int64_t end, int64_t step = 1) const;
    Tensor select(int dim, int64_t idx) const;
    Tensor narrow(int dim, int64_t start, int64_t length) const;

    // Device transfer
    Tensor to(Device dev)  const;
    Tensor cpu()           const { return to(Device::cpu()); }
    Tensor cuda(int idx=0) const { return to(Device::cuda(idx)); }

    // Type casting
    Tensor to(DType dt)    const;
    Tensor float32()  const { return to(DType::Float32); }
    Tensor float16()  const { return to(DType::Float16); }
    Tensor bfloat16() const { return to(DType::BFloat16); }

    // In-place ops
    Tensor& fill_(float val);
    Tensor& zero_();
    Tensor& copy_(const Tensor& src);

    // Math ops (return new tensors)
    Tensor operator+(const Tensor& o) const;
    Tensor operator-(const Tensor& o) const;
    Tensor operator*(const Tensor& o) const;
    Tensor operator/(const Tensor& o) const;
    Tensor operator-()                const;
    Tensor operator+(float s)         const;
    Tensor operator*(float s)         const;
    Tensor& operator+=(const Tensor& o);
    Tensor& operator-=(const Tensor& o);
    Tensor& operator*=(const Tensor& o);
    Tensor& operator*=(float s);

    Tensor add(const Tensor& o, float alpha = 1.0f) const;
    Tensor sub(const Tensor& o, float alpha = 1.0f) const;
    Tensor mul(const Tensor& o) const;
    Tensor div(const Tensor& o) const;
    Tensor pow(float exp)       const;
    Tensor sqrt()               const;
    Tensor exp()                const;
    Tensor log()                const;
    Tensor abs()                const;
    Tensor neg()                const;
    Tensor clamp(float lo, float hi) const;
    Tensor sign()               const;

    // Matrix ops
    Tensor matmul(const Tensor& o)  const;
    Tensor mm(const Tensor& o)      const { return matmul(o); }
    Tensor bmm(const Tensor& o)     const;
    Tensor dot(const Tensor& o)     const;
    Tensor outer(const Tensor& o)   const;

    // Reductions
    Tensor sum(int dim = -1, bool keepdim = false) const;
    Tensor mean(int dim = -1, bool keepdim = false) const;
    Tensor max(int dim = -1, bool keepdim = false)  const;
    Tensor min(int dim = -1, bool keepdim = false)  const;
    Tensor argmax(int dim = -1)  const;
    Tensor argmin(int dim = -1)  const;
    Tensor norm(float p = 2.0f, int dim = -1, bool keepdim = false) const;
    Tensor var(int dim = -1, bool keepdim = false, bool unbiased = true) const;
    Tensor std(int dim = -1, bool keepdim = false, bool unbiased = true) const;

    // Concatenation / stacking
    static Tensor cat(const std::vector<Tensor>& tensors, int dim = 0);
    static Tensor stack(const std::vector<Tensor>& tensors, int dim = 0);

    // Clone / copy
    Tensor clone()  const;
    Tensor copy()   const { return clone(); }

    // Debug
    std::string str(int max_entries = 8) const;
    void        print()                  const;

    std::string name() const { return impl_->name; }
    void        set_name(const std::string& n) { impl_->name = n; }

private:
    std::shared_ptr<TensorImpl> impl_;
};

// Convenience operator overloads
inline Tensor operator+(float s, const Tensor& t) { return t + s; }
inline Tensor operator*(float s, const Tensor& t) { return t * s; }

// Standalone math functions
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

} // namespace novatorch
