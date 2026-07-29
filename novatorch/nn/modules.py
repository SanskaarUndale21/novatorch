"""Composite blocks built from the C++ layers."""
from .._novatorch_C import (
    Conv2d, BatchNorm2d, Linear, Dropout, functional as F,
)
from .module import Module


class ConvBnRelu(Module):
    """Conv2d -> BatchNorm2d -> ReLU"""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__()
        self.conv = Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        self.bn = BatchNorm2d(out_channels)

    def forward(self, x):
        return F.relu(self.bn(self.conv(x)))


class ResidualBlock(Module):
    """Two 3x3 convolutions with a skip connection (ResNet basic block)."""

    def __init__(self, channels, kernel_size=3):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = Conv2d(channels, channels, kernel_size, 1, pad, bias=False)
        self.bn1 = BatchNorm2d(channels)
        self.conv2 = Conv2d(channels, channels, kernel_size, 1, pad, bias=False)
        self.bn2 = BatchNorm2d(channels)

    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return F.relu(h + x)


class MLPBlock(Module):
    """Linear -> GELU -> Dropout -> Linear"""

    def __init__(self, d_in, d_hidden, d_out, dropout=0.1):
        super().__init__()
        self.fc1 = Linear(d_in, d_hidden)
        self.fc2 = Linear(d_hidden, d_out)
        self.dropout = dropout

    def forward(self, x):
        h = F.gelu(self.fc1(x))
        h = F.dropout(h, self.dropout, self.training)
        return self.fc2(h)
