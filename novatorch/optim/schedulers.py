"""Learning-rate schedulers.

Every scheduler computes the learning rate from `base_lr` and the step counter,
so calling step() twice never compounds the decay. Call step() once per
optimizer step (or once per epoch, matching how you set the schedule up).
"""
import math


class LRScheduler:
    def __init__(self, optimizer):
        self.optimizer = optimizer
        self.base_lr = optimizer.get_lr()
        self.last_epoch = 0
        optimizer.set_lr(self.get_lr())

    def get_lr(self):
        return self.base_lr

    def step(self):
        self.last_epoch += 1
        lr = self.get_lr()
        self.optimizer.set_lr(lr)
        return lr

    def get_last_lr(self):
        return self.optimizer.get_lr()

    def state_dict(self):
        return {"base_lr": self.base_lr, "last_epoch": self.last_epoch}

    def load_state_dict(self, state):
        self.base_lr = state["base_lr"]
        self.last_epoch = state["last_epoch"]
        self.optimizer.set_lr(self.get_lr())


class StepLR(LRScheduler):
    """Multiply the learning rate by gamma every step_size epochs."""

    def __init__(self, optimizer, step_size, gamma=0.1):
        self.step_size = step_size
        self.gamma = gamma
        super().__init__(optimizer)

    def get_lr(self):
        return self.base_lr * (self.gamma ** (self.last_epoch // self.step_size))


class MultiStepLR(LRScheduler):
    """Decay by gamma once the epoch count reaches each milestone."""

    def __init__(self, optimizer, milestones, gamma=0.1):
        self.milestones = sorted(milestones)
        self.gamma = gamma
        super().__init__(optimizer)

    def get_lr(self):
        power = sum(1 for m in self.milestones if self.last_epoch >= m)
        return self.base_lr * (self.gamma ** power)


class ExponentialLR(LRScheduler):
    def __init__(self, optimizer, gamma=0.95):
        self.gamma = gamma
        super().__init__(optimizer)

    def get_lr(self):
        return self.base_lr * (self.gamma ** self.last_epoch)


class CosineAnnealingLR(LRScheduler):
    def __init__(self, optimizer, T_max, eta_min=0.0):
        self.T_max = max(int(T_max), 1)
        self.eta_min = eta_min
        super().__init__(optimizer)

    def get_lr(self):
        t = min(self.last_epoch, self.T_max)
        return self.eta_min + (self.base_lr - self.eta_min) * 0.5 * (
            1 + math.cos(math.pi * t / self.T_max))


class LinearWarmupCosineDecay(LRScheduler):
    """Linear warmup for `warmup_steps`, then cosine decay to `min_lr`."""

    def __init__(self, optimizer, warmup_steps, total_steps, min_lr=0.0):
        self.warmup = max(int(warmup_steps), 0)
        self.total = max(int(total_steps), 1)
        self.min_lr = min_lr
        super().__init__(optimizer)

    def get_lr(self):
        t = self.last_epoch
        if t < self.warmup:
            return self.base_lr * (t + 1) / max(self.warmup, 1)
        progress = (t - self.warmup) / max(self.total - self.warmup, 1)
        progress = min(progress, 1.0)
        return self.min_lr + (self.base_lr - self.min_lr) * 0.5 * (
            1 + math.cos(math.pi * progress))


class OneCycleLR(LRScheduler):
    """1cycle policy: linear warmup from max_lr/div to max_lr, then cosine decay."""

    def __init__(self, optimizer, max_lr, total_steps, pct_start=0.3, div_factor=25.0,
                 final_div_factor=1e4):
        self.max_lr = max_lr
        self.total_steps = max(int(total_steps), 1)
        self.warmup_steps = max(int(pct_start * total_steps), 1)
        self.initial_lr = max_lr / div_factor
        self.final_lr = max_lr / final_div_factor
        super().__init__(optimizer)

    def get_lr(self):
        t = self.last_epoch
        if t < self.warmup_steps:
            frac = t / self.warmup_steps
            return self.initial_lr + (self.max_lr - self.initial_lr) * frac
        frac = (t - self.warmup_steps) / max(self.total_steps - self.warmup_steps, 1)
        frac = min(frac, 1.0)
        return self.final_lr + (self.max_lr - self.final_lr) * 0.5 * (
            1 + math.cos(math.pi * frac))


class ReduceLROnPlateau:
    """Drop the learning rate when a monitored metric stops improving."""

    def __init__(self, optimizer, factor=0.1, patience=10, min_lr=0.0, mode="min"):
        self.optimizer = optimizer
        self.factor = factor
        self.patience = patience
        self.min_lr = min_lr
        self.mode = mode
        self.best = None
        self.num_bad_epochs = 0

    def step(self, metric):
        improved = (self.best is None or
                    (metric < self.best if self.mode == "min" else metric > self.best))
        if improved:
            self.best = metric
            self.num_bad_epochs = 0
        else:
            self.num_bad_epochs += 1
            if self.num_bad_epochs > self.patience:
                new_lr = max(self.optimizer.get_lr() * self.factor, self.min_lr)
                self.optimizer.set_lr(new_lr)
                self.num_bad_epochs = 0
        return self.optimizer.get_lr()

    def get_last_lr(self):
        return self.optimizer.get_lr()
