"""
novatorch - Production-grade CUDA Deep Learning Framework

Usage:
    import novatorch as tc

    x = tc.Tensor.randn([32, 784])
    model = tc.Linear(784, 10)
    y = model(x)
    loss = tc.CrossEntropyLoss()(y, targets)
    loss.backward()
    optimizer.step()
"""

import os
import sys

# Add CUDA DLL directories so Windows can find nvrtc64 etc.
if sys.platform == "win32":
    _cuda_candidates = [
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\bin\x64",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\bin",
        r"C:\Windows\System32",
    ]
    for _d in _cuda_candidates:
        if os.path.isdir(_d):
            try:
                os.add_dll_directory(_d)
            except Exception:
                pass

# Try to import the compiled C extension
_C_AVAILABLE = False
try:
    from . import _novatorch_C as _C
    _C_AVAILABLE = True
except ImportError as e:
    import warnings
    warnings.warn(
        f"novatorch C extension not found: {e}\n"
        "Build the extension first:\n"
        "  pip install -e .          (or)\n"
        "  python setup.py build_ext --inplace\n"
        "  cmake -B build && cmake --build build --config Release",
        RuntimeWarning, stacklevel=2
    )

if _C_AVAILABLE:
    def _safe_import(name):
        return getattr(_C, name, None)

    Tensor     = _safe_import("Tensor")
    DType      = _safe_import("DType")
    Device     = _safe_import("Device")
    functional = _safe_import("functional")
    Module     = _safe_import("Module")
    Sequential = _safe_import("Sequential")
    Linear     = _safe_import("Linear")
    Conv2d     = _safe_import("Conv2d")
    LayerNorm  = _safe_import("LayerNorm")
    BatchNorm2d = _safe_import("BatchNorm2d")
    RMSNorm    = _safe_import("RMSNorm")
    Embedding  = _safe_import("Embedding")
    ReLU       = _safe_import("ReLU")
    GELU       = _safe_import("GELU")
    SiLU       = _safe_import("SiLU")
    Sigmoid    = _safe_import("Sigmoid")
    Tanh       = _safe_import("Tanh")
    LeakyReLU  = _safe_import("LeakyReLU")
    Softmax    = _safe_import("Softmax")
    LogSoftmax = _safe_import("LogSoftmax")
    Dropout    = _safe_import("Dropout")
    Flatten    = _safe_import("Flatten")
    MaxPool2d  = _safe_import("MaxPool2d")
    AvgPool2d  = _safe_import("AvgPool2d")
    MSELoss    = _safe_import("MSELoss")
    CrossEntropyLoss = _safe_import("CrossEntropyLoss")
    BCEWithLogitsLoss = _safe_import("BCEWithLogitsLoss")
    Optimizer  = _safe_import("Optimizer")
    SGD        = _safe_import("SGD")
    Adam       = _safe_import("Adam")
    AdamW      = _safe_import("AdamW")
    MultiHeadAttention     = _safe_import("MultiHeadAttention")
    TransformerEncoderLayer = _safe_import("TransformerEncoderLayer")
    GPTConfig  = _safe_import("GPTConfig")
    GPT        = _safe_import("GPT")
    set_device     = _safe_import("set_device")
    current_device = _safe_import("current_device")
    synchronize    = _safe_import("synchronize")
    empty_cache    = _safe_import("empty_cache")
    num_gpus       = _safe_import("num_gpus")
    cuda_memory_stats = _safe_import("cuda_memory_stats")
    Profiler   = _safe_import("Profiler")
    JITCompiler = _safe_import("JITCompiler")
    __version__ = _safe_import("__version__") or "0.1.0"
    __cuda_version__ = _safe_import("__cuda_version__") or "unknown"

# Python-level submodules (always importable)
from . import nn
from . import optim
from . import data

# Python-level profiler and jit submodules
from . import profiler as profiler_module
from . import jit


def cuda_available() -> bool:
    """Check if CUDA is available."""
    if not _C_AVAILABLE:
        return False
    try:
        return num_gpus() > 0
    except Exception:
        return False


def device(device_str: str):
    """Parse device string like 'cuda', 'cuda:0', 'cpu' into Device object."""
    if not _C_AVAILABLE:
        raise RuntimeError("C extension not built")
    if device_str == "cpu":
        return Device.cpu()
    elif device_str.startswith("cuda"):
        idx = 0
        if ":" in device_str:
            idx = int(device_str.split(":")[1])
        return Device.cuda(idx)
    raise ValueError(f"Unknown device: {device_str}")


def manual_seed(seed: int):
    """Set random seed for reproducibility."""
    import random, numpy as np
    random.seed(seed)
    np.random.seed(seed)
    # CUDA seed would be set through curand in kernels


__all__ = [
    "Tensor", "DType", "Device",
    "functional",
    "Module", "Sequential",
    "Linear", "Conv2d",
    "LayerNorm", "BatchNorm2d", "RMSNorm",
    "Embedding",
    "ReLU", "GELU", "SiLU", "Sigmoid", "Tanh", "LeakyReLU",
    "Softmax", "LogSoftmax", "Dropout", "Flatten",
    "MaxPool2d", "AvgPool2d",
    "MSELoss", "CrossEntropyLoss", "BCEWithLogitsLoss",
    "Optimizer", "SGD", "Adam", "AdamW",
    "MultiHeadAttention", "TransformerEncoderLayer", "GPTConfig", "GPT",
    "nn", "optim", "data", "jit", "profiler_module",
    "set_device", "current_device", "synchronize", "empty_cache",
    "num_gpus", "cuda_memory_stats", "cuda_available",
    "device", "manual_seed",
    "Profiler", "JITCompiler",
    "__version__",
]
