"""
Higher-level Python nn modules built on top of the C extension.
These are pure-Python wrappers that compose C primitives.
"""
try:
    import titancore._titancore_C as _C
    _HAS_C = True
except ImportError:
    _HAS_C = False


class ResidualBlock:
    """Simple residual block: out = F(x) + x"""
    def __init__(self, channels, kernel_size=3):
        if not _HAS_C:
            raise RuntimeError("C extension required")
        self.conv1 = _C.Conv2d(channels, channels, kernel_size, padding=kernel_size//2)
        self.conv2 = _C.Conv2d(channels, channels, kernel_size, padding=kernel_size//2)
        self.bn1   = _C.BatchNorm2d(channels)
        self.bn2   = _C.BatchNorm2d(channels)
        self.relu  = _C.ReLU()

    def __call__(self, x):
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + residual)

    def parameters(self):
        p = []
        for m in [self.conv1, self.conv2, self.bn1, self.bn2]:
            p.extend(m.parameters())
        return p

    def train(self, mode=True):
        for m in [self.conv1, self.conv2, self.bn1, self.bn2]:
            m.train(mode)

    def eval(self):
        self.train(False)


class ConvBnRelu:
    """Fused Conv -> BatchNorm -> ReLU block"""
    def __init__(self, in_ch, out_ch, kernel_size, stride=1, padding=0):
        if not _HAS_C:
            raise RuntimeError("C extension required")
        self.conv = _C.Conv2d(in_ch, out_ch, kernel_size, stride, padding, bias=False)
        self.bn   = _C.BatchNorm2d(out_ch)
        self.relu = _C.ReLU()

    def __call__(self, x):
        return self.relu(self.bn(self.conv(x)))

    def parameters(self):
        return self.conv.parameters() + self.bn.parameters()

    def train(self, mode=True):
        self.conv.train(mode)
        self.bn.train(mode)

    def eval(self):
        self.train(False)


class MLPBlock:
    """Multi-layer perceptron block: Linear -> GELU -> Dropout -> Linear"""
    def __init__(self, d_in, d_hidden, d_out, dropout=0.1):
        if not _HAS_C:
            raise RuntimeError("C extension required")
        self.fc1  = _C.Linear(d_in, d_hidden)
        self.fc2  = _C.Linear(d_hidden, d_out)
        self.act  = _C.GELU()
        self.drop = _C.Dropout(dropout)

    def __call__(self, x):
        return self.fc2(self.drop(self.act(self.fc1(x))))

    def parameters(self):
        return self.fc1.parameters() + self.fc2.parameters()
