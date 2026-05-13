"""novatorch.optim - Optimizer and scheduler API"""

try:
    from .._novatorch_C import Optimizer, SGD, Adam, AdamW
except ImportError:
    pass

from .schedulers import (
    LRScheduler,
    StepLR,
    CosineAnnealingLR,
    LinearWarmupCosineDecay,
    OneCycleLR,
)
