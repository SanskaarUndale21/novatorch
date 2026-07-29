"""novatorch.nn - layers, containers and the Python Module base class.

The layers themselves live in C++ (see nn/ in the repository root); this package
re-exports them and adds a Python `Module` base so user models can be written as
ordinary Python classes:

    class Net(nt.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nt.Linear(784, 128)
            self.fc2 = nt.Linear(128, 10)

        def forward(self, x):
            return self.fc2(nt.relu(self.fc1(x)))
"""

from .._novatorch_C import (          # noqa: F401
    Module as CModule,
    Sequential,
    Linear, Flatten,
    Conv2d, MaxPool2d, AvgPool2d, AdaptiveAvgPool2d,
    LayerNorm, BatchNorm2d, RMSNorm,
    Embedding,
    ReLU, GELU, SiLU, ELU, Sigmoid, Tanh, LeakyReLU,
    Softmax, LogSoftmax, Dropout,
    MSELoss, L1Loss, CrossEntropyLoss, NLLLoss, BCEWithLogitsLoss,
    MultiHeadAttention, FeedForward, TransformerBlock, TransformerEncoderLayer,
    GPT, GPTConfig,
    functional,
)

from .module import Module, ModuleList  # noqa: F401,E402
from .modules import ResidualBlock, ConvBnRelu, MLPBlock  # noqa: F401,E402

__all__ = [
    "Module", "CModule", "ModuleList", "Sequential",
    "Linear", "Flatten", "Conv2d", "MaxPool2d", "AvgPool2d", "AdaptiveAvgPool2d",
    "LayerNorm", "BatchNorm2d", "RMSNorm", "Embedding",
    "ReLU", "GELU", "SiLU", "ELU", "Sigmoid", "Tanh", "LeakyReLU",
    "Softmax", "LogSoftmax", "Dropout",
    "MSELoss", "L1Loss", "CrossEntropyLoss", "NLLLoss", "BCEWithLogitsLoss",
    "MultiHeadAttention", "FeedForward", "TransformerBlock", "TransformerEncoderLayer",
    "GPT", "GPTConfig",
    "ResidualBlock", "ConvBnRelu", "MLPBlock",
    "functional",
]
