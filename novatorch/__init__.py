"""
novatorch - a CUDA deep learning framework with autograd, written from scratch.

    import novatorch as nt

    model = nt.nn.Sequential(nt.Linear(784, 128), nt.ReLU(), nt.Linear(128, 10))
    opt   = nt.Adam(model.parameters(), lr=1e-3)
    loss  = nt.CrossEntropyLoss()

    logits = model(x)
    l = loss(logits, y)
    opt.zero_grad()
    l.backward()
    opt.step()
"""

import os
import sys
import glob as _glob

__version__ = "1.0.0"

# ---------------------------------------------------------------------------
# Windows needs the CUDA runtime DLLs on the search path before the extension
# is imported (nvrtc, cudart, curand, ...).
# ---------------------------------------------------------------------------
if sys.platform == "win32":
    _cuda_root = os.environ.get("CUDA_PATH", "")
    _candidates = []
    if _cuda_root:
        _candidates += [os.path.join(_cuda_root, "bin"), os.path.join(_cuda_root, "bin", "x64")]
    _candidates += sorted(
        _glob.glob(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v*\bin"), reverse=True)
    _candidates.append(r"C:\Windows\System32")
    for _d in _candidates:
        if os.path.isdir(_d):
            try:
                os.add_dll_directory(_d)
            except (OSError, AttributeError):
                pass

try:
    from . import _novatorch_C as _C
    _C_AVAILABLE = True
except ImportError as _err:  # pragma: no cover - only hit on a broken build
    _C_AVAILABLE = False
    _IMPORT_ERROR = _err

    class _MissingExtension:
        def __init__(self, name):
            self._name = name

        def __call__(self, *args, **kwargs):
            raise RuntimeError(
                f"novatorch C extension is not built, so '{self._name}' is unavailable.\n"
                f"Original import error: {_IMPORT_ERROR}\n"
                "Build it with:  pip install -e .    (or)   cmake --build build --config Release"
            )

        def __getattr__(self, item):
            return _MissingExtension(f"{self._name}.{item}")

    _C = _MissingExtension("novatorch")


# ---------------------------------------------------------------------------
# Core types
# ---------------------------------------------------------------------------
Tensor = _C.Tensor
DType  = _C.DType
Device = _C.Device

float32 = DType.float32 if _C_AVAILABLE else None
float16 = DType.float16 if _C_AVAILABLE else None
int32   = DType.int32 if _C_AVAILABLE else None

functional = _C.functional

# Layers, losses and optimizers are re-exported at the top level for
# convenience (nt.Linear) and also grouped in nt.nn / nt.optim.
Module        = _C.Module
Sequential    = _C.Sequential
Linear        = _C.Linear
Flatten       = _C.Flatten
Conv2d        = _C.Conv2d
MaxPool2d     = _C.MaxPool2d
AvgPool2d     = _C.AvgPool2d
AdaptiveAvgPool2d = _C.AdaptiveAvgPool2d
LayerNorm     = _C.LayerNorm
BatchNorm2d   = _C.BatchNorm2d
RMSNorm       = _C.RMSNorm
Embedding     = _C.Embedding
ReLU          = _C.ReLU
GELU          = _C.GELU
SiLU          = _C.SiLU
ELU           = _C.ELU
Sigmoid       = _C.Sigmoid
Tanh          = _C.Tanh
LeakyReLU     = _C.LeakyReLU
Softmax       = _C.Softmax
LogSoftmax    = _C.LogSoftmax
Dropout       = _C.Dropout

MSELoss           = _C.MSELoss
L1Loss            = _C.L1Loss
CrossEntropyLoss  = _C.CrossEntropyLoss
NLLLoss           = _C.NLLLoss
BCEWithLogitsLoss = _C.BCEWithLogitsLoss

Optimizer = _C.Optimizer
SGD       = _C.SGD
Adam      = _C.Adam
AdamW     = _C.AdamW
RMSprop   = _C.RMSprop

MultiHeadAttention      = _C.MultiHeadAttention
FeedForward             = _C.FeedForward
TransformerBlock        = _C.TransformerBlock
TransformerEncoderLayer = _C.TransformerEncoderLayer
GPTConfig               = _C.GPTConfig
GPT                     = _C.GPT

Profiler    = _C.Profiler
JITCompiler = _C.JITCompiler

set_device        = _C.set_device
current_device    = _C.current_device
synchronize       = _C.synchronize
empty_cache       = _C.empty_cache
num_gpus          = _C.num_gpus
device_properties = _C.device_properties
cuda_memory_stats = _C.cuda_memory_stats

__cuda_version__ = getattr(_C, "__cuda_version__", "unknown")


# ---------------------------------------------------------------------------
# Tensor construction helpers (thin wrappers with a torch-like signature)
# ---------------------------------------------------------------------------
def tensor(data, dtype=None, device=None, requires_grad=False):
    """Create a tensor from a numpy array, list or scalar."""
    import numpy as np
    arr = np.asarray(data)
    if dtype is None:
        dtype = int32 if arr.dtype.kind in "iu" else float32
    cuda = True if device is None else device.is_cuda()
    t = Tensor.from_numpy(arr, cuda, dtype)
    if requires_grad:
        t.requires_grad = True
    return t


def from_numpy(array, device=None, dtype=None):
    return tensor(array, dtype=dtype, device=device)


def zeros(*shape, dtype=None, device=None):
    return Tensor.zeros(_shape(shape), dtype or float32, device or Device.cuda())


def ones(*shape, dtype=None, device=None):
    return Tensor.ones(_shape(shape), dtype or float32, device or Device.cuda())


def randn(*shape, dtype=None, device=None):
    return Tensor.randn(_shape(shape), dtype or float32, device or Device.cuda())


def rand(*shape, dtype=None, device=None):
    return Tensor.rand(_shape(shape), dtype or float32, device or Device.cuda())


def arange(start, stop=None, step=1.0, dtype=None, device=None):
    if stop is None:
        start, stop = 0.0, start
    return Tensor.arange(float(start), float(stop), float(step),
                         dtype or float32, device or Device.cuda())


def randint(low, high, shape, device=None):
    return Tensor.randint(low, high, _shape((shape,)), int32, device or Device.cuda())


def _shape(args):
    if len(args) == 1 and isinstance(args[0], (list, tuple)):
        return list(args[0])
    return list(args)


def device(spec):
    """Parse 'cpu', 'cuda' or 'cuda:N' into a Device."""
    if isinstance(spec, Device):
        return spec
    if spec == "cpu":
        return Device.cpu()
    if spec.startswith("cuda"):
        idx = int(spec.split(":")[1]) if ":" in spec else 0
        return Device.cuda(idx)
    raise ValueError(f"unknown device string: {spec!r}")


def cuda_available() -> bool:
    if not _C_AVAILABLE:
        return False
    try:
        return num_gpus() > 0
    except Exception:
        return False


def manual_seed(seed: int):
    """Seed the GPU RNG (and python/numpy for data shuffling)."""
    import random
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed % (2 ** 32))
    except ImportError:
        pass
    if _C_AVAILABLE:
        _C.manual_seed(int(seed))


class no_grad:
    """Context manager (and decorator) that disables graph construction."""

    def __enter__(self):
        self._prev = _C.is_grad_enabled()
        _C.set_grad_enabled(False)
        return self

    def __exit__(self, *exc):
        _C.set_grad_enabled(self._prev)
        return False

    def __call__(self, fn):
        import functools

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            with no_grad():
                return fn(*args, **kwargs)
        return wrapper


class enable_grad:
    def __enter__(self):
        self._prev = _C.is_grad_enabled()
        _C.set_grad_enabled(True)
        return self

    def __exit__(self, *exc):
        _C.set_grad_enabled(self._prev)
        return False


def is_grad_enabled() -> bool:
    return _C.is_grad_enabled()


def grad(output, inputs, grad_output=None, retain_graph=False):
    """Gradients of `output` w.r.t. `inputs` without touching .grad fields."""
    if isinstance(inputs, Tensor):
        return _C.grad(output, [inputs], grad_output, retain_graph)[0]
    return _C.grad(output, list(inputs), grad_output, retain_graph)


# Functional shortcuts at the top level
relu         = functional.relu
gelu         = functional.gelu
silu         = functional.silu
sigmoid      = functional.sigmoid
tanh         = functional.tanh
softmax      = functional.softmax
log_softmax  = functional.log_softmax
cross_entropy = functional.cross_entropy
mse_loss     = functional.mse_loss
one_hot      = functional.one_hot
accuracy     = functional.accuracy
clip_grad_norm = functional.clip_grad_norm


def cat(tensors, dim=0):
    return Tensor.cat(list(tensors), dim)


def stack(tensors, dim=0):
    return Tensor.stack(list(tensors), dim)


# ---------------------------------------------------------------------------
# Sub-packages
# ---------------------------------------------------------------------------
from . import nn          # noqa: E402
from . import optim       # noqa: E402
from . import data        # noqa: E402
from . import jit         # noqa: E402
from . import profiler    # noqa: E402
from .serialization import save, load, save_checkpoint, load_checkpoint  # noqa: E402

__all__ = [
    "Tensor", "DType", "Device", "float32", "float16", "int32",
    "functional", "nn", "optim", "data", "jit", "profiler",
    "Module", "Sequential", "Linear", "Flatten", "Conv2d", "MaxPool2d", "AvgPool2d",
    "AdaptiveAvgPool2d", "LayerNorm", "BatchNorm2d", "RMSNorm", "Embedding",
    "ReLU", "GELU", "SiLU", "ELU", "Sigmoid", "Tanh", "LeakyReLU",
    "Softmax", "LogSoftmax", "Dropout",
    "MSELoss", "L1Loss", "CrossEntropyLoss", "NLLLoss", "BCEWithLogitsLoss",
    "Optimizer", "SGD", "Adam", "AdamW", "RMSprop",
    "MultiHeadAttention", "FeedForward", "TransformerBlock",
    "TransformerEncoderLayer", "GPTConfig", "GPT",
    "Profiler", "JITCompiler",
    "tensor", "from_numpy", "zeros", "ones", "randn", "rand", "arange", "randint",
    "cat", "stack", "device", "cuda_available", "manual_seed",
    "no_grad", "enable_grad", "is_grad_enabled", "grad",
    "set_device", "current_device", "synchronize", "empty_cache", "num_gpus",
    "device_properties", "cuda_memory_stats",
    "relu", "gelu", "silu", "sigmoid", "tanh", "softmax", "log_softmax",
    "cross_entropy", "mse_loss", "one_hot", "accuracy", "clip_grad_norm",
    "save", "load", "save_checkpoint", "load_checkpoint",
    "__version__", "__cuda_version__",
]
