"""titancore.nn - Neural network module API"""

try:
    from .._titancore_C import (
        Module, Sequential,
        Linear,
        Conv2d,
        LayerNorm, BatchNorm2d, RMSNorm,
        Embedding,
        ReLU, GELU, SiLU, Sigmoid, Tanh, LeakyReLU,
        Dropout, Flatten,
        MaxPool2d, AvgPool2d,
        MSELoss, CrossEntropyLoss, BCEWithLogitsLoss,
        functional,
    )
except ImportError:
    pass

# Pure-Python nn modules (work without C extension)
from .modules import (
    ResidualBlock,
    ConvBnRelu,
    MLPBlock,
)
