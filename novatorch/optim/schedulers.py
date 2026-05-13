"""Python-level LR schedulers."""
import math


class LRScheduler:
    def __init__(self, optimizer):
        self.optimizer  = optimizer
        self.last_epoch = -1
        self.base_lr    = optimizer.get_lr()

    def step(self):
        self.last_epoch += 1
        lr = self.get_lr()
        self.optimizer.set_lr(lr)
        return lr

    def get_lr(self):
        return self.base_lr

    def get_last_lr(self):
        return self.optimizer.get_lr()


class StepLR(LRScheduler):
    def __init__(self, optimizer, step_size, gamma=0.1):
        super().__init__(optimizer)
        self.step_size = step_size
        self.gamma     = gamma

    def get_lr(self):
        if (self.last_epoch + 1) % self.step_size == 0:
            return self.optimizer.get_lr() * self.gamma
        return self.optimizer.get_lr()


class CosineAnnealingLR(LRScheduler):
    def __init__(self, optimizer, T_max, eta_min=0.0):
        super().__init__(optimizer)
        self.T_max   = T_max
        self.eta_min = eta_min

    def get_lr(self):
        t = self.last_epoch
        return self.eta_min + (self.base_lr - self.eta_min) * 0.5 \
               * (1 + math.cos(math.pi * t / self.T_max))


class LinearWarmupCosineDecay(LRScheduler):
    def __init__(self, optimizer, warmup_steps, total_steps, min_lr=0.0):
        super().__init__(optimizer)
        self.warmup = warmup_steps
        self.total  = total_steps
        self.min_lr = min_lr

    def get_lr(self):
        t = self.last_epoch
        if t < self.warmup:
            return self.base_lr * (t + 1) / max(self.warmup, 1)
        progress = (t - self.warmup) / max(self.total - self.warmup, 1)
        return self.min_lr + (self.base_lr - self.min_lr) * 0.5 \
               * (1 + math.cos(math.pi * progress))


class OneCycleLR(LRScheduler):
    """1cycle policy: linear warmup + cosine decay."""
    def __init__(self, optimizer, max_lr, total_steps, pct_start=0.3):
        super().__init__(optimizer)
        self.max_lr       = max_lr
        self.total_steps  = total_steps
        self.warmup_steps = int(pct_start * total_steps)

    def get_lr(self):
        t = self.last_epoch
        if t < self.warmup_steps:
            # Linear warmup
            return self.base_lr + (self.max_lr - self.base_lr) * t / self.warmup_steps
        # Cosine decay
        t2 = t - self.warmup_steps
        T2 = self.total_steps - self.warmup_steps
        return self.base_lr + (self.max_lr - self.base_lr) * 0.5 \
               * (1 + math.cos(math.pi * t2 / T2))
