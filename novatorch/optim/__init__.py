"""novatorch.optim - optimizers (C++) and learning-rate schedulers (Python)."""

from .._novatorch_C import Optimizer, SGD, Adam, AdamW, RMSprop  # noqa: F401

from .schedulers import (  # noqa: F401
    LRScheduler,
    StepLR,
    MultiStepLR,
    ExponentialLR,
    CosineAnnealingLR,
    LinearWarmupCosineDecay,
    OneCycleLR,
    ReduceLROnPlateau,
)

__all__ = [
    "Optimizer", "SGD", "Adam", "AdamW", "RMSprop",
    "LRScheduler", "StepLR", "MultiStepLR", "ExponentialLR", "CosineAnnealingLR",
    "LinearWarmupCosineDecay", "OneCycleLR", "ReduceLROnPlateau",
]
