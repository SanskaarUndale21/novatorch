#pragma once
#include <cstdint>
#include <string>
#include <stdexcept>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

namespace novatorch {

enum class DType : uint8_t {
    Float32 = 0,
    Float16 = 1,
    BFloat16 = 2,
    Int32   = 3,
    Int8    = 4,
    Bool    = 5,
};

template<DType> struct dtype_traits;

template<> struct dtype_traits<DType::Float32> {
    using type = float;
    static constexpr size_t size = 4;
    static constexpr const char* name = "float32";
};
template<> struct dtype_traits<DType::Float16> {
    using type = __half;
    static constexpr size_t size = 2;
    static constexpr const char* name = "float16";
};
template<> struct dtype_traits<DType::BFloat16> {
    using type = __nv_bfloat16;
    static constexpr size_t size = 2;
    static constexpr const char* name = "bfloat16";
};
template<> struct dtype_traits<DType::Int32> {
    using type = int32_t;
    static constexpr size_t size = 4;
    static constexpr const char* name = "int32";
};
template<> struct dtype_traits<DType::Int8> {
    using type = int8_t;
    static constexpr size_t size = 1;
    static constexpr const char* name = "int8";
};
template<> struct dtype_traits<DType::Bool> {
    using type = bool;
    static constexpr size_t size = 1;
    static constexpr const char* name = "bool";
};

inline size_t dtype_size(DType dt) {
    switch (dt) {
        case DType::Float32:  return 4;
        case DType::Float16:  return 2;
        case DType::BFloat16: return 2;
        case DType::Int32:    return 4;
        case DType::Int8:     return 1;
        case DType::Bool:     return 1;
        default: throw std::runtime_error("Unknown dtype");
    }
}

inline std::string dtype_name(DType dt) {
    switch (dt) {
        case DType::Float32:  return "float32";
        case DType::Float16:  return "float16";
        case DType::BFloat16: return "bfloat16";
        case DType::Int32:    return "int32";
        case DType::Int8:     return "int8";
        case DType::Bool:     return "bool";
        default: return "unknown";
    }
}

// Runtime dtype dispatch helper
template<typename Fn>
inline auto dispatch_dtype(DType dt, Fn&& fn) {
    switch (dt) {
        case DType::Float32:  return fn(dtype_traits<DType::Float32>{});
        case DType::Float16:  return fn(dtype_traits<DType::Float16>{});
        case DType::BFloat16: return fn(dtype_traits<DType::BFloat16>{});
        case DType::Int32:    return fn(dtype_traits<DType::Int32>{});
        case DType::Int8:     return fn(dtype_traits<DType::Int8>{});
        default: throw std::runtime_error("Unsupported dtype in dispatch");
    }
}

} // namespace novatorch
