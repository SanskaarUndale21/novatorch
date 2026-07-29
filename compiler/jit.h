#pragma once
/*
 * novatorch JIT CUDA Kernel Compiler
 * Uses NVRTC (NVIDIA Runtime Compilation) to JIT-compile
 * fused CUDA kernels from expression strings at runtime.
 *
 * Example:
 *   auto kernel = JITCompiler::compile("relu(add(x, b))");
 *   kernel.launch(out, x, b, n);
 */
#include <string>
#include <unordered_map>
#include <vector>
#include <memory>
#include <stdexcept>
#include <sstream>
#include <algorithm>
#include <cctype>
#include <nvrtc.h>
#include <cuda.h>
#include "../core/tensor.h"

#define NVRTC_CHECK(call)                                                          \
    do {                                                                            \
        nvrtcResult r = (call);                                                     \
        if (r != NVRTC_SUCCESS)                                                     \
            throw std::runtime_error(std::string("NVRTC error: ")                  \
                                     + nvrtcGetErrorString(r));                     \
    } while(0)

#define CU_CHECK(call)                                                             \
    do {                                                                            \
        CUresult r = (call);                                                        \
        if (r != CUDA_SUCCESS) {                                                    \
            const char* s; cuGetErrorString(r, &s);                                \
            throw std::runtime_error(std::string("CU error: ") + s);               \
        }                                                                           \
    } while(0)

namespace novatorch {
namespace jit {

// ---------------------------------------------------------------
// Abstract AST node for expression parsing
// ---------------------------------------------------------------
struct ASTNode {
    enum class Type { Var, Const, Unary, Binary };
    Type type;
    std::string op;
    std::string var_name;
    float const_val = 0.f;
    std::shared_ptr<ASTNode> left, right;

    static std::shared_ptr<ASTNode> make_var(const std::string& name) {
        auto n = std::make_shared<ASTNode>();
        n->type = Type::Var;
        n->var_name = name;
        return n;
    }
    static std::shared_ptr<ASTNode> make_const(float v) {
        auto n = std::make_shared<ASTNode>();
        n->type = Type::Const;
        n->const_val = v;
        return n;
    }
    static std::shared_ptr<ASTNode> make_unary(const std::string& op, std::shared_ptr<ASTNode> child) {
        auto n = std::make_shared<ASTNode>();
        n->type = Type::Unary;
        n->op   = op;
        n->left = child;
        return n;
    }
    static std::shared_ptr<ASTNode> make_binary(const std::string& op,
                                                  std::shared_ptr<ASTNode> l,
                                                  std::shared_ptr<ASTNode> r) {
        auto n = std::make_shared<ASTNode>();
        n->type  = Type::Binary;
        n->op    = op;
        n->left  = l;
        n->right = r;
        return n;
    }
};

// ---------------------------------------------------------------
// Simple expression parser
// Supports: add(a,b), sub(a,b), mul(a,b), div(a,b),
//           relu(a), gelu(a), sigmoid(a), tanh(a), exp(a), log(a),
//           sqrt(a), abs(a), neg(a)
// ---------------------------------------------------------------
class ExprParser {
public:
    explicit ExprParser(const std::string& expr) : src_(expr), pos_(0) {}

    std::shared_ptr<ASTNode> parse() {
        skip_ws();
        return parse_expr();
    }

    // Collect all variable names
    std::vector<std::string> get_vars(std::shared_ptr<ASTNode> node) {
        std::vector<std::string> vars;
        collect_vars(node, vars);
        // Remove duplicates preserving order
        std::vector<std::string> unique;
        for (auto& v : vars) {
            if (std::find(unique.begin(), unique.end(), v) == unique.end())
                unique.push_back(v);
        }
        return unique;
    }

private:
    std::string src_;
    size_t pos_;

    void skip_ws() {
        while (pos_ < src_.size() && std::isspace(src_[pos_])) ++pos_;
    }

    std::string read_ident() {
        skip_ws();
        std::string id;
        while (pos_ < src_.size() &&
               (std::isalnum(static_cast<unsigned char>(src_[pos_])) ||
                src_[pos_] == '_' || src_[pos_] == '.'))
            id += src_[pos_++];
        return id;
    }

    std::shared_ptr<ASTNode> parse_expr() {
        std::string id = read_ident();
        skip_ws();

        // Check if it's a function call: ident(...)
        if (pos_ < src_.size() && src_[pos_] == '(') {
            ++pos_;  // consume '('
            skip_ws();

            // Parse first argument
            auto arg1 = parse_expr();
            skip_ws();

            if (pos_ < src_.size() && src_[pos_] == ',') {
                ++pos_;  // consume ','
                skip_ws();
                auto arg2 = parse_expr();
                skip_ws();
                if (pos_ < src_.size() && src_[pos_] == ')') ++pos_;
                return ASTNode::make_binary(id, arg1, arg2);
            } else {
                if (pos_ < src_.size() && src_[pos_] == ')') ++pos_;
                return ASTNode::make_unary(id, arg1);
            }
        }

        // It's a variable or literal
        if (!id.empty()) {
            // Try to parse as number
            try {
                size_t idx;
                float v = std::stof(id, &idx);
                return ASTNode::make_const(v);
            } catch (...) {}
            return ASTNode::make_var(id);
        }

        throw std::runtime_error("Parse error at: " + src_.substr(pos_));
    }

    void collect_vars(std::shared_ptr<ASTNode> node, std::vector<std::string>& vars) {
        if (!node) return;
        if (node->type == ASTNode::Type::Var) vars.push_back(node->var_name);
        collect_vars(node->left, vars);
        collect_vars(node->right, vars);
    }
};

// ---------------------------------------------------------------
// Code generator: AST -> CUDA device code
// ---------------------------------------------------------------
class CodeGen {
public:
    std::string generate(std::shared_ptr<ASTNode> node) {
        std::ostringstream oss;
        emit(node, oss);
        return oss.str();
    }

private:
    void emit(std::shared_ptr<ASTNode> n, std::ostringstream& oss) {
        if (!n) return;
        switch (n->type) {
            case ASTNode::Type::Var:
                oss << n->var_name << "[idx]";
                break;
            case ASTNode::Type::Const:
                oss << n->const_val << "f";
                break;
            case ASTNode::Type::Unary:
                emit_unary(n, oss);
                break;
            case ASTNode::Type::Binary:
                emit_binary(n, oss);
                break;
        }
    }

    void emit_unary(std::shared_ptr<ASTNode> n, std::ostringstream& oss) {
        static const std::unordered_map<std::string, std::string> unary_map = {
            {"relu",    "fmaxf(0.f, {})"},
            {"exp",     "expf({})"},
            {"log",     "logf({})"},
            {"sqrt",    "sqrtf({})"},
            {"abs",     "fabsf({})"},
            {"neg",     "(-{})"},
            {"sigmoid", "(1.f/(1.f+expf(-{})))"},
            {"tanh",    "tanhf({})"},
            {"gelu",    "(0.5f*{}*(1.f+tanhf(0.7978845608f*({}+0.044715f*{}*{}*{}))))"},
            {"silu",    "({}/(1.f+expf(-{})))"},
        };
        auto it = unary_map.find(n->op);
        std::ostringstream arg;
        emit(n->left, arg);
        std::string a = arg.str();

        if (it != unary_map.end()) {
            std::string tmpl = it->second;
            // Replace {} with argument
            std::string result;
            size_t p = 0;
            while (p < tmpl.size()) {
                if (p + 1 < tmpl.size() && tmpl[p] == '{' && tmpl[p+1] == '}') {
                    result += a;
                    p += 2;
                } else {
                    result += tmpl[p++];
                }
            }
            oss << result;
        } else {
            // Unknown unary: just pass through
            oss << n->op << "(" << a << ")";
        }
    }

    void emit_binary(std::shared_ptr<ASTNode> n, std::ostringstream& oss) {
        std::ostringstream la, ra;
        emit(n->left,  la);
        emit(n->right, ra);
        std::string l = la.str(), r = ra.str();

        if      (n->op == "add") oss << "(" << l << " + " << r << ")";
        else if (n->op == "sub") oss << "(" << l << " - " << r << ")";
        else if (n->op == "mul") oss << "(" << l << " * " << r << ")";
        else if (n->op == "div") oss << "(" << l << " / " << r << ")";
        else if (n->op == "max") oss << "fmaxf(" << l << ", " << r << ")";
        else if (n->op == "min") oss << "fminf(" << l << ", " << r << ")";
        else oss << n->op << "(" << l << ", " << r << ")";
    }
};

// ---------------------------------------------------------------
// Compiled JIT kernel handle
// ---------------------------------------------------------------
class JITKernel {
public:
    JITKernel(CUfunction func, std::vector<std::string> arg_names)
        : func_(func), arg_names_(std::move(arg_names)) {}

    // Launch with pointer arguments + output tensor
    void launch(float* out, const std::vector<const float*>& args, int64_t n,
                cudaStream_t stream = 0) {
        std::vector<void*> ptrs;
        ptrs.push_back(&out);
        for (auto& a : args) {
            void* p = const_cast<void*>(static_cast<const void*>(&a));
            ptrs.push_back(p);
        }
        ptrs.push_back(const_cast<void*>(static_cast<const void*>(&n)));

        int block = 256;
        int grid  = (n + block - 1) / block;
        CU_CHECK(cuLaunchKernel(func_, grid, 1, 1, block, 1, 1, 0, stream,
                                 ptrs.data(), nullptr));
    }

    const std::vector<std::string>& arg_names() const { return arg_names_; }

private:
    CUfunction func_;
    std::vector<std::string> arg_names_;
};

// ---------------------------------------------------------------
// JIT compiler with caching
// ---------------------------------------------------------------
class JITCompiler {
public:
    static JITCompiler& instance() {
        static JITCompiler jit;
        return jit;
    }

    std::shared_ptr<JITKernel> compile(const std::string& expr) {
        auto it = cache_.find(expr);
        if (it != cache_.end()) return it->second;

        // Parse expression
        ExprParser parser(expr);
        auto ast  = parser.parse();
        auto vars = parser.get_vars(ast);

        CodeGen gen;
        std::string compute = gen.generate(ast);

        // Build CUDA kernel source
        auto kernel_name = make_kernel_name(expr);
        std::string src  = build_source(compute, vars, kernel_name);

        // Compile with NVRTC
        nvrtcProgram prog;
        NVRTC_CHECK(nvrtcCreateProgram(&prog, src.c_str(), (kernel_name + ".cu").c_str(),
                                        0, nullptr, nullptr));

        // Compile straight to SASS for this device (sm_XX rather than
        // compute_XX). Loading a cubin skips the driver's PTX JIT, which
        // otherwise rejects PTX emitted by a toolkit newer than the driver.
        std::string arch = "--gpu-architecture=sm_" + std::to_string(device_arch());
        const char* opts[] = {arch.c_str(), "-default-device", "--std=c++17"};
        nvrtcResult r = nvrtcCompileProgram(prog, 3, opts);
        if (r != NVRTC_SUCCESS) {
            size_t log_size;
            nvrtcGetProgramLogSize(prog, &log_size);
            std::string log(log_size, '\0');
            nvrtcGetProgramLog(prog, log.data());
            nvrtcDestroyProgram(&prog);
            throw std::runtime_error("NVRTC compile error:\n" + log + "\nSource:\n" + src);
        }

        // Prefer the cubin; fall back to PTX if this NVRTC cannot produce one
        std::string image;
        size_t cubin_size = 0;
        if (nvrtcGetCUBINSize(prog, &cubin_size) == NVRTC_SUCCESS && cubin_size > 0) {
            image.resize(cubin_size);
            NVRTC_CHECK(nvrtcGetCUBIN(prog, image.data()));
        } else {
            size_t ptx_size = 0;
            NVRTC_CHECK(nvrtcGetPTXSize(prog, &ptx_size));
            image.resize(ptx_size);
            NVRTC_CHECK(nvrtcGetPTX(prog, image.data()));
        }
        nvrtcDestroyProgram(&prog);

        // Load into the CUDA driver
        CUmodule mod;
        CU_CHECK(cuModuleLoadDataEx(&mod, image.data(), 0, nullptr, nullptr));

        CUfunction func;
        CU_CHECK(cuModuleGetFunction(&func, mod, kernel_name.c_str()));

        modules_.push_back(mod);  // keep alive
        auto kernel = std::make_shared<JITKernel>(func, vars);
        cache_[expr] = kernel;
        return kernel;
    }

    // Compile (or reuse) the kernel and run it over the given tensors.
    // All inputs must be float32, contiguous, on the same device and the same
    // shape. The result is a fresh tensor; JIT kernels are not differentiable.
    Tensor execute(const std::string& expr,
                   const std::unordered_map<std::string, Tensor>& inputs) {
        if (inputs.empty()) throw std::runtime_error("jit: no input tensors given");
        auto kernel = compile(expr);

        const Tensor& first = inputs.begin()->second;
        int64_t n = first.numel();
        for (const auto& [name, t] : inputs) {
            if (t.dtype() != DType::Float32)
                throw std::runtime_error("jit: '" + name + "' must be float32");
            if (!t.is_cuda())
                throw std::runtime_error("jit: '" + name + "' must live on the GPU");
            if (!t.is_contiguous())
                throw std::runtime_error("jit: '" + name + "' must be contiguous");
            if (t.numel() != n)
                throw std::runtime_error("jit: all inputs must have the same element count");
        }

        Tensor out = Tensor::empty(first.shape(), first.dtype(), first.device());
        std::vector<const float*> args;
        for (const auto& name : kernel->arg_names()) {
            auto it = inputs.find(name);
            if (it == inputs.end())
                throw std::runtime_error("jit: missing input tensor '" + name + "'");
            args.push_back(it->second.data<float>());
        }

        kernel->launch(out.data<float>(), args, n);
        CUDA_CHECK(cudaDeviceSynchronize());
        return out;
    }

    void clear_cache() {
        cache_.clear();
        for (CUmodule m : modules_) cuModuleUnload(m);
        modules_.clear();
    }

    size_t cache_size() const { return cache_.size(); }

private:
    JITCompiler() {
        cuInit(0);
        CUdevice dev; cuDeviceGet(&dev, 0);
        CUcontext ctx; cuDevicePrimaryCtxRetain(&ctx, dev);
        cuCtxSetCurrent(ctx);
    }

    static int device_arch() {
        int dev = 0, major = 8, minor = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        return major * 10 + minor;
    }

    static std::string make_kernel_name(const std::string& expr) {
        std::string name = "novatorch_jit_";
        for (char c : expr)
            name += std::isalnum(static_cast<unsigned char>(c)) ? c : '_';
        return name;
    }

    std::string build_source(const std::string& compute,
                               const std::vector<std::string>& vars,
                               const std::string& kernel_name) {
        // NVRTC has no standard headers: the math intrinsics are built in.
        std::ostringstream src;
        src << "extern \"C\" __global__ void " << kernel_name << "(\n";
        src << "    float* out";
        for (auto& v : vars) src << ", const float* " << v;
        src << ", long long n)\n{\n";
        src << "    long long idx = blockIdx.x * blockDim.x + threadIdx.x;\n";
        src << "    if (idx >= n) return;\n";
        src << "    out[idx] = " << compute << ";\n";
        src << "}\n";
        return src.str();
    }

    std::unordered_map<std::string, std::shared_ptr<JITKernel>> cache_;
    std::vector<CUmodule> modules_;
};

// Convenience function
inline Tensor jit_execute(const std::string& expr,
                           const std::unordered_map<std::string, Tensor>& inputs) {
    return JITCompiler::instance().execute(expr, inputs);
}

} // namespace jit
} // namespace novatorch
