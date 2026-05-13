#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/functional.h>
#include <pybind11/numpy.h>

#include "../core/tensor.h"
#include "../core/device.h"
#include "../core/dtype.h"
#include "../nn/module.h"
#include "../nn/layers/linear.h"
#include "../nn/layers/conv.h"
#include "../nn/layers/normalization.h"
#include "../nn/layers/embedding.h"
#include "../nn/activations/activations.h"
#include "../nn/loss/loss.h"
#include "../nn/optimizers/optimizer.h"
#include "../transformer/attention.h"
#include "../transformer/gpt.h"
#include "../profiler/profiler.h"
#include "../compiler/jit.h"
#include "../cuda/memory_pool.h"

namespace py = pybind11;
using namespace pybind11::literals;
using namespace novatorch;

// ---------------------------------------------------------------
// Numpy <-> Tensor conversion helpers
// ---------------------------------------------------------------
Tensor numpy_to_tensor(py::array_t<float, py::array::c_style | py::array::forcecast> arr,
                        bool cuda_device = true) {
    py::buffer_info buf = arr.request();
    Shape shape(buf.shape.begin(), buf.shape.end());
    Device dst = cuda_device ? Device::cuda() : Device::cpu();
    return Tensor::from_data(buf.ptr, shape, DType::Float32, Device::cpu(), dst);
}

py::array_t<float> tensor_to_numpy(const Tensor& t) {
    auto cpu = t.cpu();
    Shape shape = cpu.shape();
    std::vector<Py_ssize_t> pshape(shape.begin(), shape.end());
    std::vector<Py_ssize_t> strides;
    Py_ssize_t stride = sizeof(float);
    for (int i = pshape.size() - 1; i >= 0; --i) {
        strides.insert(strides.begin(), stride);
        stride *= pshape[i];
    }
    // Copy data to avoid dangling reference
    std::vector<float> data(cpu.numel());
    cudaMemcpy(data.data(), cpu.data_ptr(), cpu.numel() * sizeof(float),
               cudaMemcpyHostToHost);
    return py::array_t<float>(pshape, strides, data.data());
}

// ---------------------------------------------------------------
// PYBIND11 MODULE
// ---------------------------------------------------------------
PYBIND11_MODULE(_novatorch_C, m) {
    m.doc() = "novatorch CUDA Deep Learning Framework";

    // -----------------------------------------------
    // DType enum
    // -----------------------------------------------
    py::enum_<DType>(m, "DType")
        .value("float32",  DType::Float32)
        .value("float16",  DType::Float16)
        .value("bfloat16", DType::BFloat16)
        .value("int32",    DType::Int32)
        .value("int8",     DType::Int8)
        .value("bool_",    DType::Bool);

    // -----------------------------------------------
    // Device
    // -----------------------------------------------
    py::class_<Device>(m, "Device")
        .def(py::init<>())
        .def_static("cpu",  []() { return Device::cpu(); })
        .def_static("cuda", [](int idx) { return Device::cuda(idx); }, py::arg("idx") = 0)
        .def("is_cuda", &Device::is_cuda)
        .def("is_cpu",  &Device::is_cpu)
        .def("__repr__", &Device::str);

    // -----------------------------------------------
    // Tensor
    // -----------------------------------------------
    py::class_<Tensor>(m, "Tensor")
        // Factory
        .def_static("empty",  &Tensor::empty,
            py::arg("shape"), py::arg("dtype") = DType::Float32,
            py::arg("device") = Device::cuda())
        .def_static("zeros",  &Tensor::zeros,
            py::arg("shape"), py::arg("dtype") = DType::Float32,
            py::arg("device") = Device::cuda())
        .def_static("ones",   &Tensor::ones,
            py::arg("shape"), py::arg("dtype") = DType::Float32,
            py::arg("device") = Device::cuda())
        .def_static("rand",   &Tensor::rand,
            py::arg("shape"), py::arg("dtype") = DType::Float32,
            py::arg("device") = Device::cuda())
        .def_static("randn",  &Tensor::randn,
            py::arg("shape"), py::arg("dtype") = DType::Float32,
            py::arg("device") = Device::cuda())
        .def_static("arange", &Tensor::arange,
            py::arg("start"), py::arg("stop"), py::arg("step") = 1.f,
            py::arg("dtype") = DType::Float32,
            py::arg("device") = Device::cuda())
        .def_static("from_numpy", [](py::array_t<float> arr, bool cuda) {
            return numpy_to_tensor(arr, cuda);
        }, py::arg("array"), py::arg("cuda") = true)

        // Properties
        .def_property_readonly("shape",   &Tensor::shape)
        .def_property_readonly("dtype",   &Tensor::dtype)
        .def_property_readonly("device",  &Tensor::device)
        .def_property_readonly("ndim",    &Tensor::ndim)
        .def_property_readonly("numel",   &Tensor::numel)
        .def("size",         &Tensor::size)
        .def("is_cuda",      &Tensor::is_cuda)
        .def("is_contiguous",&Tensor::is_contiguous)
        .def("defined",      &Tensor::defined)

        // Autograd
        .def_property("requires_grad",
            &Tensor::requires_grad,
            [](Tensor& t, bool v) { t.set_requires_grad(v); })
        .def("detach",       &Tensor::detach)
        .def("backward",     [](Tensor& t) { t.backward(); })
        .def("grad",         [](const Tensor& t) -> py::object {
            if (!t.has_grad()) return py::none();
            return py::cast(*t.impl()->grad);
        })
        .def("zero_grad",    [](Tensor& t) {
            if (t.has_grad()) t.impl()->grad->zero_();
        })

        // Math ops
        .def("__add__",  [](const Tensor& a, const Tensor& b) { return a + b; })
        .def("__radd__", [](const Tensor& a, float b) { return a + b; })
        .def("__add__",  [](const Tensor& a, float b) { return a + b; })
        .def("__sub__",  [](const Tensor& a, const Tensor& b) { return a - b; })
        .def("__mul__",  [](const Tensor& a, const Tensor& b) { return a * b; })
        .def("__mul__",  [](const Tensor& a, float b) { return a * b; })
        .def("__rmul__", [](const Tensor& a, float b) { return a * b; })
        .def("__truediv__", [](const Tensor& a, const Tensor& b) { return a / b; })
        .def("__neg__",  [](const Tensor& a) { return -a; })
        .def("__iadd__", [](Tensor& a, const Tensor& b) { a += b; return a; })
        .def("__isub__", [](Tensor& a, const Tensor& b) { a -= b; return a; })
        .def("__imul__", [](Tensor& a, float s) { a *= s; return a; })

        .def("add",      [](const Tensor& a, const Tensor& b, float alpha) { return a.add(b, alpha); },
             py::arg("other"), py::arg("alpha") = 1.f)
        .def("sub",      &Tensor::sub, py::arg("other"), py::arg("alpha") = 1.f)
        .def("mul",      [](const Tensor& a, const Tensor& b) { return a.mul(b); })
        .def("div",      [](const Tensor& a, const Tensor& b) { return a.div(b); })
        .def("matmul",   &Tensor::matmul)
        .def("mm",       &Tensor::mm)
        .def("bmm",      &Tensor::bmm)
        .def("pow",      &Tensor::pow)
        .def("sqrt",     &Tensor::sqrt)
        .def("exp",      &Tensor::exp)
        .def("log",      &Tensor::log)
        .def("abs",      &Tensor::abs)
        .def("neg",      &Tensor::neg)
        .def("clamp",    &Tensor::clamp)
        .def("__matmul__", &Tensor::matmul)

        // Reductions
        .def("sum",     &Tensor::sum,  py::arg("dim") = -1, py::arg("keepdim") = false)
        .def("mean",    &Tensor::mean, py::arg("dim") = -1, py::arg("keepdim") = false)
        .def("max",     &Tensor::max,  py::arg("dim") = -1, py::arg("keepdim") = false)
        .def("argmax",  &Tensor::argmax, py::arg("dim") = -1)

        // View/reshape
        .def("reshape",    &Tensor::reshape)
        .def("view",       &Tensor::view)
        .def("squeeze",    &Tensor::squeeze, py::arg("dim") = -1)
        .def("unsqueeze",  &Tensor::unsqueeze)
        .def("flatten",    &Tensor::flatten, py::arg("start") = 0, py::arg("end") = -1)
        .def("transpose",  &Tensor::transpose)
        .def("permute",    &Tensor::permute)
        .def("contiguous", &Tensor::contiguous)
        .def("expand",     &Tensor::expand)
        .def("clone",      &Tensor::clone)

        // Device/dtype
        .def("to",    [](const Tensor& t, Device dev) { return t.to(dev); })
        .def("to",    [](const Tensor& t, DType dt)   { return t.to(dt); })
        .def("cuda",  [](const Tensor& t, int idx)    { return t.cuda(idx); }, py::arg("idx") = 0)
        .def("cpu",   [](const Tensor& t)              { return t.cpu(); })
        .def("float", [](const Tensor& t)              { return t.float32(); })
        .def("half",  [](const Tensor& t)              { return t.float16(); })

        // In-place
        .def("fill_",  &Tensor::fill_)
        .def("zero_",  &Tensor::zero_)
        .def("copy_",  &Tensor::copy_)

        // Static
        .def_static("cat",   &Tensor::cat,   py::arg("tensors"), py::arg("dim") = 0)
        .def_static("stack", &Tensor::stack, py::arg("tensors"), py::arg("dim") = 0)

        // Conversion
        .def("numpy",    tensor_to_numpy)
        .def("item",     [](const Tensor& t) {
            auto cpu = t.cpu();
            return static_cast<double>(*cpu.data<float>());
        })

        // Debug
        .def("__repr__", &Tensor::str)
        .def("print",    &Tensor::print)
        .def("__len__",  [](const Tensor& t) { return t.size(0); })
        .def_property("name", &Tensor::name, &Tensor::set_name);

    // -----------------------------------------------
    // Functional operations
    // -----------------------------------------------
    auto func = m.def_submodule("functional");
    func.def("relu",         &nn::functional::relu);
    func.def("sigmoid",      &nn::functional::sigmoid);
    func.def("tanh",         &nn::functional::tanh);
    func.def("gelu",         &nn::functional::gelu);
    func.def("silu",         &nn::functional::silu);
    func.def("leaky_relu",   &nn::functional::leaky_relu, py::arg("x"), py::arg("neg_slope") = 0.01f);
    func.def("softmax",      &nn::functional::softmax,    py::arg("x"), py::arg("dim") = -1);
    func.def("log_softmax",  &nn::functional::log_softmax,py::arg("x"), py::arg("dim") = -1);
    func.def("dropout",      &nn::functional::dropout,
             py::arg("x"), py::arg("p") = 0.5f, py::arg("training") = true);

    // -----------------------------------------------
    // nn.Module base
    // -----------------------------------------------
    py::class_<nn::Module, std::shared_ptr<nn::Module>>(m, "Module")
        .def("forward",        [](nn::Module& m, const Tensor& x) { return m.forward(x); })
        .def("__call__",       [](nn::Module& m, const Tensor& x) { return m.forward(x); })
        .def("parameters",     [](nn::Module& m) {
            auto params = m.parameters();
            std::vector<Tensor> result;
            for (auto& p : params) result.push_back(p.get());
            return result;
        })
        .def("zero_grad",      &nn::Module::zero_grad)
        .def("train",          &nn::Module::train, py::arg("mode") = true)
        .def("eval",           &nn::Module::eval)
        .def("to",             [](nn::Module& m, Device dev) { m.to(dev); })
        .def("cuda",           [](nn::Module& m, int idx) { m.cuda(idx); }, py::arg("idx") = 0)
        .def("cpu",            [](nn::Module& m) { m.cpu(); })
        .def("num_parameters", &nn::Module::num_parameters)
        .def("__repr__",       &nn::Module::name);

    // -----------------------------------------------
    // nn.Linear
    // -----------------------------------------------
    py::class_<nn::Linear, nn::Module, std::shared_ptr<nn::Linear>>(m, "Linear")
        .def(py::init<int, int, bool>(),
             py::arg("in_features"), py::arg("out_features"), py::arg("bias") = true)
        .def("forward", [](nn::Linear& l, const Tensor& x) { return l.forward(x); })
        .def("__call__",[](nn::Linear& l, const Tensor& x) { return l.forward(x); })
        .def_property_readonly("weight", &nn::Linear::weight)
        .def_property_readonly("in_features",  &nn::Linear::in_features)
        .def_property_readonly("out_features", &nn::Linear::out_features);

    // -----------------------------------------------
    // nn.Conv2d
    // -----------------------------------------------
    py::class_<nn::Conv2d, nn::Module, std::shared_ptr<nn::Conv2d>>(m, "Conv2d")
        .def(py::init<int, int, int, int, int, int, int, bool>(),
             py::arg("in_channels"), py::arg("out_channels"), py::arg("kernel_size"),
             py::arg("stride") = 1, py::arg("padding") = 0, py::arg("dilation") = 1,
             py::arg("groups") = 1, py::arg("bias") = true)
        .def("forward", [](nn::Conv2d& c, const Tensor& x) { return c.forward(x); })
        .def("__call__",[](nn::Conv2d& c, const Tensor& x) { return c.forward(x); });

    // -----------------------------------------------
    // Normalization
    // -----------------------------------------------
    py::class_<nn::LayerNorm, nn::Module, std::shared_ptr<nn::LayerNorm>>(m, "LayerNorm")
        .def(py::init<Shape, float, bool>(),
             py::arg("normalized_shape"), py::arg("eps") = 1e-5f,
             py::arg("elementwise_affine") = true)
        .def("forward", [](nn::LayerNorm& l, const Tensor& x) { return l.forward(x); })
        .def("__call__",[](nn::LayerNorm& l, const Tensor& x) { return l.forward(x); });

    py::class_<nn::BatchNorm2d, nn::Module, std::shared_ptr<nn::BatchNorm2d>>(m, "BatchNorm2d")
        .def(py::init<int, float, float, bool, bool>(),
             py::arg("num_features"), py::arg("eps") = 1e-5f,
             py::arg("momentum") = 0.1f, py::arg("affine") = true,
             py::arg("track_running_stats") = true)
        .def("forward", [](nn::BatchNorm2d& b, const Tensor& x) { return b.forward(x); })
        .def("__call__",[](nn::BatchNorm2d& b, const Tensor& x) { return b.forward(x); });

    py::class_<nn::RMSNorm, nn::Module, std::shared_ptr<nn::RMSNorm>>(m, "RMSNorm")
        .def(py::init<int, float>(), py::arg("dim"), py::arg("eps") = 1e-6f)
        .def("forward", [](nn::RMSNorm& n, const Tensor& x) { return n.forward(x); })
        .def("__call__",[](nn::RMSNorm& n, const Tensor& x) { return n.forward(x); });

    // -----------------------------------------------
    // Activations (module form)
    // -----------------------------------------------
    py::class_<nn::ReLU, nn::Module, std::shared_ptr<nn::ReLU>>(m, "ReLU")
        .def(py::init<bool>(), py::arg("inplace") = false)
        .def("forward", [](nn::ReLU& r, const Tensor& x) { return r.forward(x); })
        .def("__call__",[](nn::ReLU& r, const Tensor& x) { return r.forward(x); });

    py::class_<nn::GELU, nn::Module, std::shared_ptr<nn::GELU>>(m, "GELU")
        .def(py::init<>())
        .def("forward", [](nn::GELU& g, const Tensor& x) { return g.forward(x); })
        .def("__call__",[](nn::GELU& g, const Tensor& x) { return g.forward(x); });

    py::class_<nn::SiLU, nn::Module, std::shared_ptr<nn::SiLU>>(m, "SiLU")
        .def(py::init<>())
        .def("forward", [](nn::SiLU& s, const Tensor& x) { return s.forward(x); })
        .def("__call__",[](nn::SiLU& s, const Tensor& x) { return s.forward(x); });

    py::class_<nn::Sigmoid, nn::Module, std::shared_ptr<nn::Sigmoid>>(m, "Sigmoid")
        .def(py::init<>())
        .def("forward", [](nn::Sigmoid& s, const Tensor& x) { return s.forward(x); })
        .def("__call__",[](nn::Sigmoid& s, const Tensor& x) { return s.forward(x); });

    py::class_<nn::Tanh, nn::Module, std::shared_ptr<nn::Tanh>>(m, "Tanh")
        .def(py::init<>())
        .def("forward", [](nn::Tanh& t, const Tensor& x) { return t.forward(x); })
        .def("__call__",[](nn::Tanh& t, const Tensor& x) { return t.forward(x); });

    py::class_<nn::LeakyReLU, nn::Module, std::shared_ptr<nn::LeakyReLU>>(m, "LeakyReLU")
        .def(py::init<float>(), py::arg("negative_slope") = 0.01f)
        .def("forward", [](nn::LeakyReLU& l, const Tensor& x) { return l.forward(x); })
        .def("__call__",[](nn::LeakyReLU& l, const Tensor& x) { return l.forward(x); });

    py::class_<nn::Softmax, nn::Module, std::shared_ptr<nn::Softmax>>(m, "Softmax")
        .def(py::init<int>(), py::arg("dim") = -1)
        .def("forward", [](nn::Softmax& s, const Tensor& x) { return s.forward(x); })
        .def("__call__",[](nn::Softmax& s, const Tensor& x) { return s.forward(x); });

    py::class_<nn::LogSoftmax, nn::Module, std::shared_ptr<nn::LogSoftmax>>(m, "LogSoftmax")
        .def(py::init<int>(), py::arg("dim") = -1)
        .def("forward", [](nn::LogSoftmax& l, const Tensor& x) { return l.forward(x); })
        .def("__call__",[](nn::LogSoftmax& l, const Tensor& x) { return l.forward(x); });

    py::class_<nn::Dropout, nn::Module, std::shared_ptr<nn::Dropout>>(m, "Dropout")
        .def(py::init<float>(), py::arg("p") = 0.5f)
        .def("forward", [](nn::Dropout& d, const Tensor& x) { return d.forward(x); })
        .def("__call__",[](nn::Dropout& d, const Tensor& x) { return d.forward(x); });

    py::class_<nn::Flatten, nn::Module, std::shared_ptr<nn::Flatten>>(m, "Flatten")
        .def(py::init<int, int>(), py::arg("start_dim") = 1, py::arg("end_dim") = -1)
        .def("forward", [](nn::Flatten& f, const Tensor& x) { return f.forward(x); })
        .def("__call__",[](nn::Flatten& f, const Tensor& x) { return f.forward(x); });

    // -----------------------------------------------
    // Pooling
    // -----------------------------------------------
    py::class_<nn::MaxPool2d, nn::Module, std::shared_ptr<nn::MaxPool2d>>(m, "MaxPool2d")
        .def(py::init<int, int, int>(),
             py::arg("kernel_size"), py::arg("stride") = -1, py::arg("padding") = 0)
        .def("forward", [](nn::MaxPool2d& p, const Tensor& x) { return p.forward(x); })
        .def("__call__",[](nn::MaxPool2d& p, const Tensor& x) { return p.forward(x); });

    py::class_<nn::AvgPool2d, nn::Module, std::shared_ptr<nn::AvgPool2d>>(m, "AvgPool2d")
        .def(py::init<int, int, int>(),
             py::arg("kernel_size"), py::arg("stride") = -1, py::arg("padding") = 0)
        .def("forward", [](nn::AvgPool2d& p, const Tensor& x) { return p.forward(x); })
        .def("__call__",[](nn::AvgPool2d& p, const Tensor& x) { return p.forward(x); });

    // -----------------------------------------------
    // Sequential
    // -----------------------------------------------
    py::class_<nn::Sequential, nn::Module, std::shared_ptr<nn::Sequential>>(m, "Sequential")
        .def(py::init<>())
        .def("add",     [](nn::Sequential& s, std::shared_ptr<nn::Module> m) { s.add(m); return &s; })
        .def("forward", [](nn::Sequential& s, const Tensor& x) { return s.forward(x); })
        .def("__call__",[](nn::Sequential& s, const Tensor& x) { return s.forward(x); })
        .def("__len__", &nn::Sequential::size);

    // -----------------------------------------------
    // Embedding
    // -----------------------------------------------
    py::class_<nn::Embedding, nn::Module, std::shared_ptr<nn::Embedding>>(m, "Embedding")
        .def(py::init<int, int, int, float>(),
             py::arg("num_embeddings"), py::arg("embedding_dim"),
             py::arg("padding_idx") = -1, py::arg("max_norm") = 0.f)
        .def("forward", [](nn::Embedding& e, const Tensor& x) { return e.forward(x); })
        .def("__call__",[](nn::Embedding& e, const Tensor& x) { return e.forward(x); })
        .def_property_readonly("weight", &nn::Embedding::weight);

    // -----------------------------------------------
    // Loss functions
    // -----------------------------------------------
    py::class_<nn::MSELoss, nn::Module, std::shared_ptr<nn::MSELoss>>(m, "MSELoss")
        .def(py::init<>())
        .def("forward",    [](nn::MSELoss& l, const Tensor& p, const Tensor& t) { return l.forward(p,t); })
        .def("__call__",   [](nn::MSELoss& l, const Tensor& p, const Tensor& t) { return l.forward(p,t); });

    py::class_<nn::CrossEntropyLoss, nn::Module, std::shared_ptr<nn::CrossEntropyLoss>>(m, "CrossEntropyLoss")
        .def(py::init<float>(), py::arg("label_smoothing") = 0.f)
        .def("forward",    [](nn::CrossEntropyLoss& l, const Tensor& p, const Tensor& t) { return l.forward(p,t); })
        .def("__call__",   [](nn::CrossEntropyLoss& l, const Tensor& p, const Tensor& t) { return l.forward(p,t); });

    py::class_<nn::BCEWithLogitsLoss, nn::Module, std::shared_ptr<nn::BCEWithLogitsLoss>>(m, "BCEWithLogitsLoss")
        .def(py::init<>())
        .def("forward",    [](nn::BCEWithLogitsLoss& l, const Tensor& p, const Tensor& t) { return l.forward(p,t); })
        .def("__call__",   [](nn::BCEWithLogitsLoss& l, const Tensor& p, const Tensor& t) { return l.forward(p,t); });

    // -----------------------------------------------
    // Optimizers
    // -----------------------------------------------
    auto collect_params = [](nn::Module& mod) {
        auto params = mod.parameters();
        std::vector<std::reference_wrapper<Tensor>> result;
        for (auto& p : params) result.push_back(p);
        return result;
    };

    py::class_<nn::optim::Optimizer>(m, "Optimizer")
        .def("step",        &nn::optim::Optimizer::step)
        .def("zero_grad",   &nn::optim::Optimizer::zero_grad)
        .def("get_lr",      &nn::optim::Optimizer::get_lr)
        .def("set_lr",      &nn::optim::Optimizer::set_lr);

    py::class_<nn::optim::SGD, nn::optim::Optimizer>(m, "SGD")
        .def(py::init([collect_params](nn::Module& mod, float lr, float momentum,
                                        float weight_decay, bool nesterov) {
            return std::make_unique<nn::optim::SGD>(
                collect_params(mod), lr, momentum, weight_decay, nesterov);
        }), py::arg("params"), py::arg("lr"), py::arg("momentum") = 0.f,
            py::arg("weight_decay") = 0.f, py::arg("nesterov") = false);

    py::class_<nn::optim::Adam, nn::optim::Optimizer>(m, "Adam")
        .def(py::init([collect_params](nn::Module& mod, float lr, float beta1,
                                        float beta2, float eps, float wd) {
            return std::make_unique<nn::optim::Adam>(
                collect_params(mod), lr, beta1, beta2, eps, wd);
        }), py::arg("params"), py::arg("lr") = 1e-3f, py::arg("beta1") = 0.9f,
            py::arg("beta2") = 0.999f, py::arg("eps") = 1e-8f,
            py::arg("weight_decay") = 0.f);

    py::class_<nn::optim::AdamW, nn::optim::Optimizer>(m, "AdamW")
        .def(py::init([collect_params](nn::Module& mod, float lr, float beta1,
                                        float beta2, float eps, float wd) {
            return std::make_unique<nn::optim::AdamW>(
                collect_params(mod), lr, beta1, beta2, eps, wd);
        }), py::arg("params"), py::arg("lr") = 1e-3f, py::arg("beta1") = 0.9f,
            py::arg("beta2") = 0.999f, py::arg("eps") = 1e-8f,
            py::arg("weight_decay") = 0.01f);

    // -----------------------------------------------
    // Transformers
    // -----------------------------------------------
    py::class_<transformer::MultiHeadAttention, nn::Module,
               std::shared_ptr<transformer::MultiHeadAttention>>(m, "MultiHeadAttention")
        .def(py::init<int, int, float, bool, bool>(),
             py::arg("embed_dim"), py::arg("num_heads"), py::arg("dropout") = 0.f,
             py::arg("bias") = true, py::arg("use_flash") = true)
        .def("forward", [](transformer::MultiHeadAttention& a, const Tensor& x, bool causal) {
            return a.forward(x, causal);
        }, py::arg("x"), py::arg("causal") = false)
        .def("__call__",[](transformer::MultiHeadAttention& a, const Tensor& x) {
            return a.forward(x);
        });

    py::class_<transformer::TransformerEncoderLayer, nn::Module,
               std::shared_ptr<transformer::TransformerEncoderLayer>>(m, "TransformerEncoderLayer")
        .def(py::init<int, int, int, float, bool>(),
             py::arg("d_model"), py::arg("nhead"), py::arg("d_ff") = 2048,
             py::arg("dropout") = 0.1f, py::arg("use_flash") = true)
        .def("forward",  [](transformer::TransformerEncoderLayer& l, const Tensor& x) { return l.forward(x); })
        .def("__call__", [](transformer::TransformerEncoderLayer& l, const Tensor& x) { return l.forward(x); });

    // GPT Config
    py::class_<transformer::GPTConfig>(m, "GPTConfig")
        .def(py::init<>())
        .def_readwrite("vocab_size",     &transformer::GPTConfig::vocab_size)
        .def_readwrite("max_seq_len",    &transformer::GPTConfig::max_seq_len)
        .def_readwrite("d_model",        &transformer::GPTConfig::d_model)
        .def_readwrite("num_heads",      &transformer::GPTConfig::num_heads)
        .def_readwrite("num_layers",     &transformer::GPTConfig::num_layers)
        .def_readwrite("d_ff",           &transformer::GPTConfig::d_ff)
        .def_readwrite("dropout",        &transformer::GPTConfig::dropout)
        .def_readwrite("use_flash_attn", &transformer::GPTConfig::use_flash_attn);

    py::class_<transformer::GPT, nn::Module, std::shared_ptr<transformer::GPT>>(m, "GPT")
        .def(py::init<transformer::GPTConfig>())
        .def("forward",       [](transformer::GPT& g, const Tensor& x) { return g.forward(x); })
        .def("__call__",      [](transformer::GPT& g, const Tensor& x) { return g.forward(x); })
        .def("compute_loss",  &transformer::GPT::compute_loss)
        .def("num_params",    &transformer::GPT::num_params)
        .def_property_readonly("config", &transformer::GPT::config);

    // -----------------------------------------------
    // Profiler
    // -----------------------------------------------
    py::class_<profiler::Profiler>(m, "Profiler")
        .def_static("instance", &profiler::Profiler::instance, py::return_value_policy::reference)
        .def("enable",          &profiler::Profiler::enable)
        .def("disable",         &profiler::Profiler::disable)
        .def("reset",           &profiler::Profiler::reset)
        .def("print_report",    &profiler::Profiler::print_report)
        .def("to_json",         &profiler::Profiler::to_json)
        .def("record_step",     &profiler::Profiler::record_step,
             py::arg("loss"), py::arg("lr"), py::arg("throughput") = 0.f)
        .def("step_records", [](profiler::Profiler& p) {
            const auto& recs = p.step_records();
            py::list out;
            for (const auto& r : recs) {
                out.append(py::dict(
                    "loss"_a       = r.loss,
                    "lr"_a         = r.lr,
                    "throughput"_a = r.throughput,
                    "timestamp"_a  = r.timestamp
                ));
            }
            return out;
        })
        .def("sample_gpu",      &profiler::Profiler::sample_gpu, py::arg("device_id") = 0);

    // -----------------------------------------------
    // JIT compiler
    // -----------------------------------------------
    py::class_<jit::JITCompiler>(m, "JITCompiler")
        .def_static("instance", &jit::JITCompiler::instance, py::return_value_policy::reference)
        .def("execute", [](jit::JITCompiler& c, const std::string& expr,
                            py::dict inputs) {
            std::unordered_map<std::string, Tensor> inp;
            for (auto& [k, v] : inputs)
                inp[py::cast<std::string>(k)] = py::cast<Tensor>(v);
            return c.execute(expr, inp);
        });

    // -----------------------------------------------
    // Device management
    // -----------------------------------------------
    m.def("set_device",    &novatorch::set_device);
    m.def("current_device",&novatorch::current_device);
    m.def("synchronize",   []() { cudaDeviceSynchronize(); });
    m.def("empty_cache",   [](int dev) { novatorch::cuda::empty_cache(dev); }, py::arg("device") = 0);

    m.def("num_gpus", []() {
        int n; cudaGetDeviceCount(&n); return n;
    });

    m.def("cuda_memory_stats", [](int dev) {
        auto& alloc = novatorch::cuda::CachingAllocator::instance(dev);
        auto s = alloc.stats();
        return py::dict(
            "current_bytes"_a  = s.current_bytes,
            "peak_bytes"_a     = s.peak_bytes,
            "total_reserved"_a = s.total_reserved,
            "num_alloc"_a      = s.num_alloc
        );
    }, py::arg("device") = 0);

    // -----------------------------------------------
    // Version info
    // -----------------------------------------------
    m.attr("__version__")       = "0.1.0";
    m.attr("__cuda_version__")  = std::to_string(CUDART_VERSION);
}
