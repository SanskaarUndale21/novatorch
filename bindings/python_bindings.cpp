// pybind11 bindings for the novatorch C++/CUDA core.
// Built as CUDA (see CMakeLists) so it can launch kernels directly.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/functional.h>
#include <pybind11/numpy.h>

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "../core/tensor.h"
#include "../core/ops.h"
#include "../core/internal.h"
#include "../core/device.h"
#include "../core/dtype.h"
#include "../autograd/node.h"
#include "../autograd/engine.h"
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
// numpy <-> Tensor
// ---------------------------------------------------------------
static Tensor numpy_to_tensor(const py::array& arr, bool cuda_device, DType dtype) {
    Device dst = cuda_device ? Device::cuda() : Device::cpu();
    if (dtype == DType::Int32) {
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> a(arr);
        py::buffer_info buf = a.request();
        Shape shape(buf.shape.begin(), buf.shape.end());
        if (shape.empty()) shape.push_back(1);
        return Tensor::from_data(buf.ptr, shape, DType::Int32, Device::cpu(), dst);
    }
    py::array_t<float, py::array::c_style | py::array::forcecast> a(arr);
    py::buffer_info buf = a.request();
    Shape shape(buf.shape.begin(), buf.shape.end());
    if (shape.empty()) shape.push_back(1);
    return Tensor::from_data(buf.ptr, shape, DType::Float32, Device::cpu(), dst);
}

static py::array tensor_to_numpy(const Tensor& t) {
    std::vector<py::ssize_t> shape(t.shape().begin(), t.shape().end());
    if (t.dtype() == DType::Int32) {
        std::vector<int32_t> host = t.to_int_vector();
        py::array_t<int32_t> out(shape);
        std::memcpy(out.mutable_data(), host.data(), host.size() * sizeof(int32_t));
        return std::move(out);
    }
    std::vector<float> host = t.to_vector();
    py::array_t<float> out(shape);
    std::memcpy(out.mutable_data(), host.data(), host.size() * sizeof(float));
    return std::move(out);
}

// Optional tensor argument: accepts a Tensor or None
static Tensor opt_tensor(const py::object& obj) {
    if (obj.is_none()) return Tensor();
    return obj.cast<Tensor>();
}

// Collect parameters from either a Module or a list of Tensors
static std::vector<Tensor> as_param_list(const py::object& obj) {
    std::vector<Tensor> params;
    if (py::isinstance<nn::Module>(obj)) {
        auto& mod = obj.cast<nn::Module&>();
        for (auto& ref : mod.parameters()) params.push_back(ref.get());
        return params;
    }
    for (auto item : obj) params.push_back(item.cast<Tensor>());
    return params;
}

PYBIND11_MODULE(_novatorch_C, m) {
    m.doc() = "novatorch: a CUDA deep learning framework";

    // -----------------------------------------------------------
    // DType / Device
    // -----------------------------------------------------------
    py::enum_<DType>(m, "DType")
        .value("float32",  DType::Float32)
        .value("float16",  DType::Float16)
        .value("bfloat16", DType::BFloat16)
        .value("int32",    DType::Int32)
        .value("int8",     DType::Int8)
        .value("bool_",    DType::Bool);

    py::class_<Device>(m, "Device")
        .def(py::init<>())
        .def_static("cpu",  []() { return Device::cpu(); })
        .def_static("cuda", [](int idx) { return Device::cuda(idx); }, py::arg("idx") = 0)
        .def("is_cuda", &Device::is_cuda)
        .def("is_cpu",  &Device::is_cpu)
        .def_readonly("index", &Device::index)
        .def("__eq__", [](const Device& a, const Device& b) { return a == b; })
        .def("__repr__", &Device::str);

    // -----------------------------------------------------------
    // Tensor
    // -----------------------------------------------------------
    py::class_<Tensor>(m, "Tensor")
        .def(py::init<>())
        .def_static("empty",  &Tensor::empty,
            py::arg("shape"), py::arg("dtype") = DType::Float32, py::arg("device") = Device::cuda())
        .def_static("zeros",  &Tensor::zeros,
            py::arg("shape"), py::arg("dtype") = DType::Float32, py::arg("device") = Device::cuda())
        .def_static("ones",   &Tensor::ones,
            py::arg("shape"), py::arg("dtype") = DType::Float32, py::arg("device") = Device::cuda())
        .def_static("full",   &Tensor::full,
            py::arg("shape"), py::arg("value"), py::arg("dtype") = DType::Float32,
            py::arg("device") = Device::cuda())
        .def_static("rand",   &Tensor::rand,
            py::arg("shape"), py::arg("dtype") = DType::Float32, py::arg("device") = Device::cuda())
        .def_static("randn",  &Tensor::randn,
            py::arg("shape"), py::arg("dtype") = DType::Float32, py::arg("device") = Device::cuda())
        .def_static("randint", &Tensor::randint,
            py::arg("low"), py::arg("high"), py::arg("shape"),
            py::arg("dtype") = DType::Int32, py::arg("device") = Device::cuda())
        .def_static("arange", &Tensor::arange,
            py::arg("start"), py::arg("stop"), py::arg("step") = 1.f,
            py::arg("dtype") = DType::Float32, py::arg("device") = Device::cuda())
        .def_static("from_numpy", [](const py::array& a, bool cuda, DType dt) {
            return numpy_to_tensor(a, cuda, dt);
        }, py::arg("array"), py::arg("cuda") = true, py::arg("dtype") = DType::Float32)

        .def_property_readonly("shape",  [](const Tensor& t) { return t.shape(); })
        .def_property_readonly("strides",[](const Tensor& t) { return t.strides(); })
        .def_property_readonly("dtype",  &Tensor::dtype)
        .def_property_readonly("device", &Tensor::device)
        .def_property_readonly("ndim",   &Tensor::ndim)
        .def_property_readonly("numel",  &Tensor::numel)
        .def("size",          &Tensor::size)
        .def("is_cuda",       &Tensor::is_cuda)
        .def("is_contiguous", &Tensor::is_contiguous)
        .def("defined",       &Tensor::defined)

        // autograd
        .def_property("requires_grad", &Tensor::requires_grad,
                      [](Tensor& t, bool v) { t.set_requires_grad(v); })
        .def_property_readonly("is_leaf", &Tensor::is_leaf)
        .def_property_readonly("grad_fn", [](const Tensor& t) -> py::object {
            if (!t.grad_fn()) return py::none();
            return py::str(t.grad_fn()->name());
        })
        .def("detach", &Tensor::detach)
        .def("backward", [](const Tensor& t, py::object grad, bool retain_graph) {
            Tensor g;
            if (!grad.is_none()) g = grad.cast<Tensor>();
            t.backward(g, retain_graph);
        }, py::arg("grad") = py::none(), py::arg("retain_graph") = false)
        .def_property("grad",
            [](const Tensor& t) -> py::object {
                if (!t.has_grad()) return py::none();
                return py::cast(t.grad());
            },
            [](Tensor& t, py::object g) {
                if (g.is_none()) t.clear_grad();
                else             t.set_grad(g.cast<Tensor>());
            })
        .def("zero_grad", [](Tensor& t) { if (t.has_grad()) t.grad().zero_(); })

        // arithmetic
        .def("__add__",  [](const Tensor& a, const Tensor& b) { return a.add(b); })
        .def("__add__",  [](const Tensor& a, float b) { return a.add_scalar(b); })
        .def("__radd__", [](const Tensor& a, float b) { return a.add_scalar(b); })
        .def("__sub__",  [](const Tensor& a, const Tensor& b) { return a.sub(b); })
        .def("__sub__",  [](const Tensor& a, float b) { return a.add_scalar(-b); })
        .def("__rsub__", [](const Tensor& a, float b) { return a.rsub(b); })
        .def("__mul__",  [](const Tensor& a, const Tensor& b) { return a.mul(b); })
        .def("__mul__",  [](const Tensor& a, float b) { return a.mul_scalar(b); })
        .def("__rmul__", [](const Tensor& a, float b) { return a.mul_scalar(b); })
        .def("__truediv__",  [](const Tensor& a, const Tensor& b) { return a.div(b); })
        .def("__truediv__",  [](const Tensor& a, float b) { return a.mul_scalar(1.f / b); })
        .def("__rtruediv__", [](const Tensor& a, float b) { return a.rdiv(b); })
        .def("__neg__",      [](const Tensor& a) { return a.neg(); })
        .def("__matmul__",   [](const Tensor& a, const Tensor& b) { return a.matmul(b); })
        .def("__pow__",      [](const Tensor& a, float e) { return a.pow(e); })

        .def("add", [](const Tensor& a, const Tensor& b, float alpha) { return a.add(b, alpha); },
             py::arg("other"), py::arg("alpha") = 1.f)
        .def("sub", [](const Tensor& a, const Tensor& b, float alpha) { return a.sub(b, alpha); },
             py::arg("other"), py::arg("alpha") = 1.f)
        .def("mul",     [](const Tensor& a, const Tensor& b) { return a.mul(b); })
        .def("div",     [](const Tensor& a, const Tensor& b) { return a.div(b); })
        .def("maximum", &Tensor::maximum)
        .def("minimum", &Tensor::minimum)
        .def("matmul",  &Tensor::matmul)
        .def("mm",      &Tensor::mm)
        .def("bmm",     &Tensor::bmm)
        .def("dot",     &Tensor::dot)
        .def("outer",   &Tensor::outer)
        .def("pow",     &Tensor::pow)
        .def("sqrt",    &Tensor::sqrt)
        .def("rsqrt",   &Tensor::rsqrt)
        .def("exp",     &Tensor::exp)
        .def("log",     &Tensor::log)
        .def("abs",     &Tensor::abs)
        .def("neg",     &Tensor::neg)
        .def("sign",    &Tensor::sign)
        .def("reciprocal", &Tensor::reciprocal)
        .def("clamp",   &Tensor::clamp, py::arg("lo"), py::arg("hi"))

        // reductions
        .def("sum",    &Tensor::sum,    py::arg("dim") = -1, py::arg("keepdim") = false)
        .def("mean",   &Tensor::mean,   py::arg("dim") = -1, py::arg("keepdim") = false)
        .def("max",    &Tensor::max,    py::arg("dim") = -1, py::arg("keepdim") = false)
        .def("min",    &Tensor::min,    py::arg("dim") = -1, py::arg("keepdim") = false)
        .def("argmax", &Tensor::argmax, py::arg("dim") = -1)
        .def("argmin", &Tensor::argmin, py::arg("dim") = -1)
        .def("var",    &Tensor::var, py::arg("dim") = -1, py::arg("keepdim") = false,
                                     py::arg("unbiased") = true)
        .def("std",    &Tensor::std, py::arg("dim") = -1, py::arg("keepdim") = false,
                                     py::arg("unbiased") = true)
        .def("norm",   &Tensor::norm, py::arg("p") = 2.f, py::arg("dim") = -1,
                                      py::arg("keepdim") = false)

        // shape
        .def("reshape",    &Tensor::reshape)
        .def("view",       &Tensor::view)
        .def("squeeze",    &Tensor::squeeze, py::arg("dim") = -1)
        .def("unsqueeze",  &Tensor::unsqueeze)
        .def("flatten",    &Tensor::flatten, py::arg("start") = 0, py::arg("end") = -1)
        .def("transpose",  &Tensor::transpose)
        .def("t",          &Tensor::t)
        .def("permute",    &Tensor::permute)
        .def("contiguous", &Tensor::contiguous)
        .def("expand",     &Tensor::expand)
        .def("slice",      &Tensor::slice, py::arg("dim"), py::arg("start"),
                                           py::arg("end"), py::arg("step") = 1)
        .def("narrow",     &Tensor::narrow)
        .def("select",     &Tensor::select)
        .def("index_select", &Tensor::index_select)
        .def("clone",      &Tensor::clone)

        // device / dtype
        .def("to",    [](const Tensor& t, Device dev) { return t.to(dev); })
        .def("to",    [](const Tensor& t, DType dt)   { return t.to(dt); })
        .def("cuda",  [](const Tensor& t, int idx)    { return t.cuda(idx); }, py::arg("idx") = 0)
        .def("cpu",   &Tensor::cpu)
        .def("float", &Tensor::float32)
        .def("half",  &Tensor::float16)
        .def("int",   &Tensor::int32)

        // in-place
        .def("fill_",   &Tensor::fill_)
        .def("zero_",   &Tensor::zero_)
        .def("copy_",   &Tensor::copy_)
        .def("normal_", &Tensor::normal_, py::arg("mean") = 0.f, py::arg("std") = 1.f)
        .def("uniform_",&Tensor::uniform_, py::arg("lo") = 0.f, py::arg("hi") = 1.f)
        .def("add_",    &Tensor::add_, py::arg("other"), py::arg("alpha") = 1.f)
        .def("mul_",    &Tensor::mul_)

        .def_static("cat",   &Tensor::cat,   py::arg("tensors"), py::arg("dim") = 0)
        .def_static("stack", &Tensor::stack, py::arg("tensors"), py::arg("dim") = 0)

        .def("numpy", &tensor_to_numpy)
        .def("item",  &Tensor::item)
        .def("tolist",&Tensor::to_vector)

        .def("__repr__", [](const Tensor& t) { return t.str(); })
        .def("__len__",  [](const Tensor& t) { return t.size(0); })
        .def_property("name", &Tensor::name, &Tensor::set_name);

    // -----------------------------------------------------------
    // Autograd helpers
    // -----------------------------------------------------------
    m.def("is_grad_enabled", []() { return autograd::GradMode::is_enabled(); });
    m.def("set_grad_enabled", [](bool v) { autograd::GradMode::set_enabled(v); });
    m.def("grad", [](const Tensor& out, const std::vector<Tensor>& inputs,
                     py::object grad_out, bool retain_graph) {
        Tensor g;
        if (!grad_out.is_none()) g = grad_out.cast<Tensor>();
        return autograd::Engine::instance().grad(out, inputs, g, retain_graph);
    }, py::arg("output"), py::arg("inputs"), py::arg("grad_output") = py::none(),
       py::arg("retain_graph") = false);

    // -----------------------------------------------------------
    // Functional ops
    // -----------------------------------------------------------
    auto func = m.def_submodule("functional", "Differentiable functional ops");
    func.def("relu",       &ops::relu);
    func.def("sigmoid",    &ops::sigmoid);
    func.def("tanh",       &ops::tanh);
    func.def("gelu",       &ops::gelu);
    func.def("silu",       &ops::silu);
    func.def("elu",        &ops::elu, py::arg("x"), py::arg("alpha") = 1.f);
    func.def("leaky_relu", &ops::leaky_relu, py::arg("x"), py::arg("negative_slope") = 0.01f);
    func.def("softmax",     &ops::softmax,     py::arg("x"), py::arg("dim") = -1);
    func.def("log_softmax", &ops::log_softmax, py::arg("x"), py::arg("dim") = -1);
    func.def("dropout",     &ops::dropout, py::arg("x"), py::arg("p") = 0.5f,
                                           py::arg("training") = true);
    func.def("linear", [](const Tensor& x, const Tensor& w, const py::object& b) {
        return ops::linear(x, w, opt_tensor(b));
    }, py::arg("x"), py::arg("weight"), py::arg("bias") = py::none());
    func.def("conv2d", [](const Tensor& x, const Tensor& w, const py::object& b,
                          int stride, int padding, int dilation, int groups) {
        return ops::conv2d(x, w, opt_tensor(b), stride, padding, dilation, groups);
    }, py::arg("x"), py::arg("weight"), py::arg("bias") = py::none(),
       py::arg("stride") = 1, py::arg("padding") = 0,
       py::arg("dilation") = 1, py::arg("groups") = 1);
    func.def("max_pool2d", &ops::max_pool2d, py::arg("x"), py::arg("kernel_size"),
                                             py::arg("stride") = -1, py::arg("padding") = 0);
    func.def("avg_pool2d", &ops::avg_pool2d, py::arg("x"), py::arg("kernel_size"),
                                             py::arg("stride") = -1, py::arg("padding") = 0);
    func.def("embedding", &ops::embedding, py::arg("weight"), py::arg("indices"),
                                           py::arg("padding_idx") = -1);
    func.def("layer_norm", [](const Tensor& x, const Shape& shape, const py::object& w,
                              const py::object& b, float eps) {
        return ops::layer_norm(x, shape, opt_tensor(w), opt_tensor(b), eps);
    }, py::arg("x"), py::arg("normalized_shape"), py::arg("weight") = py::none(),
       py::arg("bias") = py::none(), py::arg("eps") = 1e-5f);
    func.def("rms_norm", [](const Tensor& x, const py::object& w, float eps) {
        return ops::rms_norm(x, opt_tensor(w), eps);
    }, py::arg("x"), py::arg("weight") = py::none(), py::arg("eps") = 1e-6f);
    func.def("mse_loss", &ops::mse_loss, py::arg("pred"), py::arg("target"),
                                         py::arg("reduction") = "mean");
    func.def("l1_loss", &ops::l1_loss, py::arg("pred"), py::arg("target"),
                                       py::arg("reduction") = "mean");
    func.def("nll_loss", &ops::nll_loss, py::arg("log_probs"), py::arg("targets"),
                                         py::arg("ignore_index") = -100,
                                         py::arg("reduction") = "mean");
    func.def("cross_entropy", &ops::cross_entropy, py::arg("logits"), py::arg("targets"),
                                                   py::arg("ignore_index") = -100,
                                                   py::arg("label_smoothing") = 0.f,
                                                   py::arg("reduction") = "mean");
    func.def("binary_cross_entropy_with_logits", &ops::binary_cross_entropy_with_logits,
             py::arg("logits"), py::arg("targets"), py::arg("reduction") = "mean");
    func.def("scaled_dot_product_attention", &ops::scaled_dot_product_attention,
             py::arg("q"), py::arg("k"), py::arg("v"), py::arg("causal") = false,
             py::arg("dropout_p") = 0.f, py::arg("training") = false);
    func.def("flash_attention", &ops::flash_attention,
             py::arg("q"), py::arg("k"), py::arg("v"), py::arg("causal") = false);
    func.def("one_hot",  &ops::one_hot);
    func.def("accuracy", &ops::accuracy);
    func.def("clip_grad_norm", &ops::clip_grad_norm);

    // -----------------------------------------------------------
    // Modules
    // -----------------------------------------------------------
    py::class_<nn::Module, std::shared_ptr<nn::Module>>(m, "Module")
        .def("forward",  [](nn::Module& mod, const Tensor& x) { return mod.forward(x); })
        .def("__call__", [](nn::Module& mod, const Tensor& x) { return mod.forward(x); })
        .def("parameters", [](nn::Module& mod) {
            std::vector<Tensor> out;
            for (auto& p : mod.parameters()) out.push_back(p.get());
            return out;
        })
        .def("named_parameters", [](nn::Module& mod) {
            std::vector<std::pair<std::string, Tensor>> out;
            for (auto& [k, p] : mod.named_parameters()) out.emplace_back(k, p.get());
            return out;
        })
        .def("state_dict", [](const nn::Module& mod) {
            py::dict out;
            for (auto& [k, v] : mod.state_dict()) out[py::str(k)] = py::cast(v);
            return out;
        })
        .def("load_state_dict", [](nn::Module& mod, const py::dict& sd, bool strict) {
            std::map<std::string, Tensor> cpp;
            for (auto item : sd)
                cpp[item.first.cast<std::string>()] = item.second.cast<Tensor>();
            mod.load_state_dict(cpp, "", strict);
        }, py::arg("state_dict"), py::arg("strict") = true)
        .def("zero_grad", &nn::Module::zero_grad, py::arg("set_to_none") = true)
        .def("train", &nn::Module::train, py::arg("mode") = true)
        .def("eval",  &nn::Module::eval)
        .def("to",    [](nn::Module& mod, Device dev) { mod.to(dev); })
        .def("cuda",  [](nn::Module& mod, int idx) { mod.cuda(idx); }, py::arg("idx") = 0)
        .def("cpu",   [](nn::Module& mod) { mod.cpu(); })
        .def_property_readonly("training", &nn::Module::is_training)
        .def("num_parameters", &nn::Module::num_parameters)
        .def("__repr__", &nn::Module::name);

    py::class_<nn::Sequential, nn::Module, std::shared_ptr<nn::Sequential>>(m, "Sequential")
        .def(py::init<>())
        .def(py::init([](py::args mods) {
            auto seq = std::make_shared<nn::Sequential>();
            for (auto mod : mods) seq->add(mod.cast<std::shared_ptr<nn::Module>>());
            return seq;
        }))
        .def("add", [](nn::Sequential& s, std::shared_ptr<nn::Module> mod) -> nn::Sequential& {
            return s.add(std::move(mod));
        }, py::return_value_policy::reference_internal)
        .def("__len__",     &nn::Sequential::size)
        .def("__getitem__", [](nn::Sequential& s, int i) { return s.at(i); });

    py::class_<nn::Linear, nn::Module, std::shared_ptr<nn::Linear>>(m, "Linear")
        .def(py::init<int, int, bool>(),
             py::arg("in_features"), py::arg("out_features"), py::arg("bias") = true)
        .def_property_readonly("weight", [](nn::Linear& l) { return l.weight(); })
        .def_property_readonly("bias",   [](nn::Linear& l) -> py::object {
            if (!l.has_bias()) return py::none();
            return py::cast(l.bias());
        })
        .def_property_readonly("in_features",  &nn::Linear::in_features)
        .def_property_readonly("out_features", &nn::Linear::out_features);

    py::class_<nn::Flatten, nn::Module, std::shared_ptr<nn::Flatten>>(m, "Flatten")
        .def(py::init<int, int>(), py::arg("start_dim") = 1, py::arg("end_dim") = -1);

    py::class_<nn::Conv2d, nn::Module, std::shared_ptr<nn::Conv2d>>(m, "Conv2d")
        .def(py::init<int, int, int, int, int, int, int, bool>(),
             py::arg("in_channels"), py::arg("out_channels"), py::arg("kernel_size"),
             py::arg("stride") = 1, py::arg("padding") = 0, py::arg("dilation") = 1,
             py::arg("groups") = 1, py::arg("bias") = true)
        .def_property_readonly("weight", [](nn::Conv2d& c) { return c.weight(); });

    py::class_<nn::MaxPool2d, nn::Module, std::shared_ptr<nn::MaxPool2d>>(m, "MaxPool2d")
        .def(py::init<int, int, int>(),
             py::arg("kernel_size"), py::arg("stride") = -1, py::arg("padding") = 0);
    py::class_<nn::AvgPool2d, nn::Module, std::shared_ptr<nn::AvgPool2d>>(m, "AvgPool2d")
        .def(py::init<int, int, int>(),
             py::arg("kernel_size"), py::arg("stride") = -1, py::arg("padding") = 0);
    py::class_<nn::AdaptiveAvgPool2d, nn::Module, std::shared_ptr<nn::AdaptiveAvgPool2d>>(
        m, "AdaptiveAvgPool2d")
        .def(py::init<int>(), py::arg("output_size") = 1);

    py::class_<nn::LayerNorm, nn::Module, std::shared_ptr<nn::LayerNorm>>(m, "LayerNorm")
        .def(py::init<Shape, float, bool>(),
             py::arg("normalized_shape"), py::arg("eps") = 1e-5f,
             py::arg("elementwise_affine") = true)
        .def(py::init<int, float, bool>(),
             py::arg("dim"), py::arg("eps") = 1e-5f, py::arg("elementwise_affine") = true);

    py::class_<nn::BatchNorm2d, nn::Module, std::shared_ptr<nn::BatchNorm2d>>(m, "BatchNorm2d")
        .def(py::init<int, float, float, bool, bool>(),
             py::arg("num_features"), py::arg("eps") = 1e-5f, py::arg("momentum") = 0.1f,
             py::arg("affine") = true, py::arg("track_running_stats") = true);

    py::class_<nn::RMSNorm, nn::Module, std::shared_ptr<nn::RMSNorm>>(m, "RMSNorm")
        .def(py::init<int, float>(), py::arg("dim"), py::arg("eps") = 1e-6f);

    py::class_<nn::Embedding, nn::Module, std::shared_ptr<nn::Embedding>>(m, "Embedding")
        .def(py::init<int, int, int, float>(),
             py::arg("num_embeddings"), py::arg("embedding_dim"),
             py::arg("padding_idx") = -1, py::arg("max_norm") = 0.f)
        .def_property_readonly("weight", [](nn::Embedding& e) { return e.weight(); });

    py::class_<nn::ReLU, nn::Module, std::shared_ptr<nn::ReLU>>(m, "ReLU")
        .def(py::init<bool>(), py::arg("inplace") = false);
    py::class_<nn::GELU, nn::Module, std::shared_ptr<nn::GELU>>(m, "GELU").def(py::init<>());
    py::class_<nn::SiLU, nn::Module, std::shared_ptr<nn::SiLU>>(m, "SiLU").def(py::init<>());
    py::class_<nn::Sigmoid, nn::Module, std::shared_ptr<nn::Sigmoid>>(m, "Sigmoid").def(py::init<>());
    py::class_<nn::Tanh, nn::Module, std::shared_ptr<nn::Tanh>>(m, "Tanh").def(py::init<>());
    py::class_<nn::ELU, nn::Module, std::shared_ptr<nn::ELU>>(m, "ELU")
        .def(py::init<float>(), py::arg("alpha") = 1.f);
    py::class_<nn::LeakyReLU, nn::Module, std::shared_ptr<nn::LeakyReLU>>(m, "LeakyReLU")
        .def(py::init<float>(), py::arg("negative_slope") = 0.01f);
    py::class_<nn::Softmax, nn::Module, std::shared_ptr<nn::Softmax>>(m, "Softmax")
        .def(py::init<int>(), py::arg("dim") = -1);
    py::class_<nn::LogSoftmax, nn::Module, std::shared_ptr<nn::LogSoftmax>>(m, "LogSoftmax")
        .def(py::init<int>(), py::arg("dim") = -1);
    py::class_<nn::Dropout, nn::Module, std::shared_ptr<nn::Dropout>>(m, "Dropout")
        .def(py::init<float>(), py::arg("p") = 0.5f);

    // -----------------------------------------------------------
    // Losses (two-argument forward)
    // -----------------------------------------------------------
#define BIND_LOSS(CLASS, NAME, ...)                                                     \
    py::class_<nn::CLASS, nn::Module, std::shared_ptr<nn::CLASS>>(m, NAME)              \
        .def(py::init<__VA_ARGS__>())                                                   \
        .def("forward",  [](nn::CLASS& l, const Tensor& a, const Tensor& b) {           \
            return l.forward(a, b); })                                                  \
        .def("__call__", [](nn::CLASS& l, const Tensor& a, const Tensor& b) {           \
            return l.forward(a, b); })

    BIND_LOSS(MSELoss, "MSELoss", const std::string&).def(py::init([]() {
        return std::make_shared<nn::MSELoss>("mean"); }));
    BIND_LOSS(L1Loss, "L1Loss", const std::string&).def(py::init([]() {
        return std::make_shared<nn::L1Loss>("mean"); }));
    BIND_LOSS(BCEWithLogitsLoss, "BCEWithLogitsLoss", const std::string&)
        .def(py::init([]() { return std::make_shared<nn::BCEWithLogitsLoss>("mean"); }));
#undef BIND_LOSS

    py::class_<nn::CrossEntropyLoss, nn::Module, std::shared_ptr<nn::CrossEntropyLoss>>(
        m, "CrossEntropyLoss")
        .def(py::init<float, int, const std::string&>(),
             py::arg("label_smoothing") = 0.f, py::arg("ignore_index") = -100,
             py::arg("reduction") = "mean")
        .def("forward",  [](nn::CrossEntropyLoss& l, const Tensor& a, const Tensor& b) {
            return l.forward(a, b); })
        .def("__call__", [](nn::CrossEntropyLoss& l, const Tensor& a, const Tensor& b) {
            return l.forward(a, b); });

    py::class_<nn::NLLLoss, nn::Module, std::shared_ptr<nn::NLLLoss>>(m, "NLLLoss")
        .def(py::init<int, const std::string&>(),
             py::arg("ignore_index") = -100, py::arg("reduction") = "mean")
        .def("forward",  [](nn::NLLLoss& l, const Tensor& a, const Tensor& b) {
            return l.forward(a, b); })
        .def("__call__", [](nn::NLLLoss& l, const Tensor& a, const Tensor& b) {
            return l.forward(a, b); });

    // -----------------------------------------------------------
    // Optimizers. `params` accepts a Module or a list of tensors.
    // -----------------------------------------------------------
    py::class_<nn::optim::Optimizer, std::shared_ptr<nn::optim::Optimizer>>(m, "Optimizer")
        .def("step",      &nn::optim::Optimizer::step)
        .def("zero_grad", &nn::optim::Optimizer::zero_grad, py::arg("set_to_none") = true)
        .def("clip_grad_norm", &nn::optim::Optimizer::clip_grad_norm)
        .def_property("lr", &nn::optim::Optimizer::get_lr, &nn::optim::Optimizer::set_lr)
        .def("get_lr",    &nn::optim::Optimizer::get_lr)
        .def("set_lr",    &nn::optim::Optimizer::set_lr)
        .def("num_steps", &nn::optim::Optimizer::num_steps)
        .def("__repr__",  &nn::optim::Optimizer::name);

    py::class_<nn::optim::SGD, nn::optim::Optimizer, std::shared_ptr<nn::optim::SGD>>(m, "SGD")
        .def(py::init([](py::object params, float lr, float momentum, float weight_decay,
                         bool nesterov, float dampening) {
            return std::make_shared<nn::optim::SGD>(as_param_list(params), lr, momentum,
                                                    weight_decay, nesterov, dampening);
        }), py::arg("params"), py::arg("lr"), py::arg("momentum") = 0.f,
            py::arg("weight_decay") = 0.f, py::arg("nesterov") = false,
            py::arg("dampening") = 0.f);

    py::class_<nn::optim::Adam, nn::optim::Optimizer, std::shared_ptr<nn::optim::Adam>>(m, "Adam")
        .def(py::init([](py::object params, float lr, float b1, float b2, float eps,
                         float wd, bool amsgrad) {
            return std::make_shared<nn::optim::Adam>(as_param_list(params), lr, b1, b2,
                                                     eps, wd, amsgrad, false);
        }), py::arg("params"), py::arg("lr") = 1e-3f, py::arg("beta1") = 0.9f,
            py::arg("beta2") = 0.999f, py::arg("eps") = 1e-8f,
            py::arg("weight_decay") = 0.f, py::arg("amsgrad") = false);

    py::class_<nn::optim::AdamW, nn::optim::Adam, std::shared_ptr<nn::optim::AdamW>>(m, "AdamW")
        .def(py::init([](py::object params, float lr, float b1, float b2, float eps,
                         float wd, bool amsgrad) {
            return std::make_shared<nn::optim::AdamW>(as_param_list(params), lr, b1, b2,
                                                      eps, wd, amsgrad);
        }), py::arg("params"), py::arg("lr") = 1e-3f, py::arg("beta1") = 0.9f,
            py::arg("beta2") = 0.999f, py::arg("eps") = 1e-8f,
            py::arg("weight_decay") = 0.01f, py::arg("amsgrad") = false);

    py::class_<nn::optim::RMSprop, nn::optim::Optimizer, std::shared_ptr<nn::optim::RMSprop>>(
        m, "RMSprop")
        .def(py::init([](py::object params, float lr, float alpha, float eps, float wd) {
            return std::make_shared<nn::optim::RMSprop>(as_param_list(params), lr, alpha, eps, wd);
        }), py::arg("params"), py::arg("lr") = 1e-2f, py::arg("alpha") = 0.99f,
            py::arg("eps") = 1e-8f, py::arg("weight_decay") = 0.f);

    // -----------------------------------------------------------
    // Transformer
    // -----------------------------------------------------------
    py::class_<transformer::MultiHeadAttention, nn::Module,
               std::shared_ptr<transformer::MultiHeadAttention>>(m, "MultiHeadAttention")
        .def(py::init<int, int, float, bool, bool>(),
             py::arg("embed_dim"), py::arg("num_heads"), py::arg("dropout") = 0.f,
             py::arg("bias") = true, py::arg("use_flash") = true)
        .def("forward", [](transformer::MultiHeadAttention& a, const Tensor& x, bool causal) {
            return a.forward(x, causal);
        }, py::arg("x"), py::arg("causal") = false)
        .def("__call__", [](transformer::MultiHeadAttention& a, const Tensor& x, bool causal) {
            return a.forward(x, causal);
        }, py::arg("x"), py::arg("causal") = false);

    py::class_<transformer::FeedForward, nn::Module,
               std::shared_ptr<transformer::FeedForward>>(m, "FeedForward")
        .def(py::init<int, int, float>(),
             py::arg("d_model"), py::arg("d_ff"), py::arg("dropout") = 0.1f);

    py::class_<transformer::TransformerBlock, nn::Module,
               std::shared_ptr<transformer::TransformerBlock>>(m, "TransformerBlock")
        .def(py::init<int, int, int, float, bool, bool>(),
             py::arg("d_model"), py::arg("nhead"), py::arg("d_ff") = 0,
             py::arg("dropout") = 0.1f, py::arg("causal") = true, py::arg("use_flash") = true);

    py::class_<transformer::TransformerEncoderLayer, nn::Module,
               std::shared_ptr<transformer::TransformerEncoderLayer>>(m, "TransformerEncoderLayer")
        .def(py::init<int, int, int, float, bool>(),
             py::arg("d_model"), py::arg("nhead"), py::arg("d_ff") = 2048,
             py::arg("dropout") = 0.1f, py::arg("use_flash") = true);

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
        .def("compute_loss", &transformer::GPT::compute_loss)
        .def("generate",     &transformer::GPT::generate,
             py::arg("tokens"), py::arg("max_new_tokens"),
             py::arg("temperature") = 1.f, py::arg("top_k") = 0)
        .def("num_params",   &transformer::GPT::num_params)
        .def_property_readonly("config", &transformer::GPT::config);

    // -----------------------------------------------------------
    // Profiler
    // -----------------------------------------------------------
    py::class_<profiler::Profiler>(m, "Profiler")
        .def_static("instance", &profiler::Profiler::instance, py::return_value_policy::reference)
        .def("enable",       &profiler::Profiler::enable)
        .def("disable",      &profiler::Profiler::disable)
        .def("reset",        &profiler::Profiler::reset)
        .def("print_report", &profiler::Profiler::print_report)
        .def("to_json",      &profiler::Profiler::to_json)
        .def("record_step",  &profiler::Profiler::record_step,
             py::arg("loss"), py::arg("lr"), py::arg("throughput") = 0.f)
        .def("step_records", [](profiler::Profiler& p) {
            py::list out;
            for (const auto& r : p.step_records())
                out.append(py::dict("loss"_a = r.loss, "lr"_a = r.lr,
                                    "throughput"_a = r.throughput, "timestamp"_a = r.timestamp));
            return out;
        })
        .def("sample_gpu", [](profiler::Profiler& p, int device_id) {
            auto g = p.sample_gpu(device_id);
            return py::dict("device_id"_a = g.device_id, "used_vram"_a = g.used_vram,
                            "total_vram"_a = g.total_vram, "utilization_pct"_a = g.utilization_pct,
                            "temperature_c"_a = g.temperature_c, "power_w"_a = g.power_w,
                            "timestamp"_a = g.timestamp);
        }, py::arg("device_id") = 0)
        .def("kernel_records", [](profiler::Profiler& p) {
            py::list out;
            for (const auto& [k, r] : p.records())
                out.append(py::dict("name"_a = r.name, "count"_a = r.count,
                                    "total_ms"_a = r.total_ms, "avg_ms"_a = r.avg_ms()));
            return out;
        });

    // -----------------------------------------------------------
    // JIT
    // -----------------------------------------------------------
    py::class_<jit::JITCompiler>(m, "JITCompiler")
        .def_static("instance", &jit::JITCompiler::instance, py::return_value_policy::reference)
        .def("execute", [](jit::JITCompiler& c, const std::string& expr, const py::dict& inputs) {
            std::unordered_map<std::string, Tensor> cpp;
            for (auto item : inputs)
                cpp[item.first.cast<std::string>()] = item.second.cast<Tensor>();
            return c.execute(expr, cpp);
        }, py::arg("expr"), py::arg("inputs"))
        .def("clear_cache", &jit::JITCompiler::clear_cache);

    // -----------------------------------------------------------
    // Device / memory management
    // -----------------------------------------------------------
    m.def("set_device",     &novatorch::set_device);
    m.def("current_device", &novatorch::current_device);
    m.def("synchronize",    []() { CUDA_CHECK(cudaDeviceSynchronize()); });
    m.def("empty_cache",    [](int dev) { novatorch::cuda::empty_cache(dev); }, py::arg("device") = 0);
    m.def("manual_seed",    [](unsigned long long seed) { novatorch::detail::manual_seed(seed); });
    m.def("num_gpus", []() { int n = 0; cudaGetDeviceCount(&n); return n; });

    m.def("device_properties", [](int idx) {
        auto p = DeviceManager::instance().props(idx);
        return py::dict("name"_a = p.name, "total_memory"_a = p.total_memory,
                        "sm_count"_a = p.sm_count, "compute_capability"_a =
                            std::to_string(p.compute_major) + "." + std::to_string(p.compute_minor),
                        "tensor_cores"_a = p.tensor_cores,
                        "shared_mem_per_block"_a = p.shared_mem_per_block);
    }, py::arg("device") = 0);

    m.def("cuda_memory_stats", [](int dev) {
        auto s = novatorch::cuda::CachingAllocator::instance(dev).stats();
        return py::dict("current_bytes"_a = s.current_bytes, "peak_bytes"_a = s.peak_bytes,
                        "total_reserved"_a = s.total_reserved, "num_alloc"_a = s.num_alloc);
    }, py::arg("device") = 0);

    m.attr("__version__")      = "1.0.0";
    m.attr("__cuda_version__") = std::to_string(CUDART_VERSION);
}
