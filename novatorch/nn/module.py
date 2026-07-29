"""Python-side Module base class.

Subclasses assign layers (C++ modules, other Python modules, or raw Tensors that
require gradients) as attributes; this class discovers them automatically and
provides the usual parameters()/train()/state_dict() plumbing.
"""
from .._novatorch_C import Module as _CModule, Tensor as _Tensor


class Module:
    def __init__(self):
        object.__setattr__(self, "_children", {})
        object.__setattr__(self, "_parameters", {})
        object.__setattr__(self, "_training", True)

    # -- attribute tracking -------------------------------------------------
    def __setattr__(self, key, value):
        if isinstance(value, (Module, _CModule)):
            self.__dict__.setdefault("_children", {})[key] = value
        elif isinstance(value, _Tensor) and value.requires_grad:
            self.__dict__.setdefault("_parameters", {})[key] = value
        object.__setattr__(self, key, value)

    # -- forward ------------------------------------------------------------
    def forward(self, *args, **kwargs):
        raise NotImplementedError(f"{type(self).__name__}.forward is not implemented")

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    # -- traversal ----------------------------------------------------------
    def children(self):
        return list(self._children.values())

    def named_children(self):
        return list(self._children.items())

    def parameters(self):
        out = list(self._parameters.values())
        for child in self._children.values():
            out.extend(child.parameters())
        return out

    def named_parameters(self, prefix=""):
        out = [(prefix + k, v) for k, v in self._parameters.items()]
        for name, child in self._children.items():
            sub_prefix = f"{prefix}{name}."
            if isinstance(child, Module):
                out.extend(child.named_parameters(sub_prefix))
            else:
                out.extend((sub_prefix + k, v) for k, v in child.named_parameters())
        return out

    def num_parameters(self):
        return sum(p.numel for p in self.parameters())

    # -- state --------------------------------------------------------------
    def state_dict(self):
        state = {name: value for name, value in self._parameters.items()}
        for name, child in self._children.items():
            for key, value in child.state_dict().items():
                state[f"{name}.{key}"] = value
        return state

    def load_state_dict(self, state, strict=True):
        for name, param in self._parameters.items():
            if name in state:
                param.copy_(state[name])
            elif strict:
                raise KeyError(f"missing key in state dict: {name}")
        for name, child in self._children.items():
            prefix = name + "."
            sub = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
            child.load_state_dict(sub, strict)
        return self

    # -- training mode ------------------------------------------------------
    def train(self, mode=True):
        object.__setattr__(self, "_training", mode)
        for child in self._children.values():
            child.train(mode)
        return self

    def eval(self):
        return self.train(False)

    @property
    def training(self):
        return self._training

    def zero_grad(self, set_to_none=True):
        for param in self._parameters.values():
            param.grad = None if set_to_none else param.grad
        for child in self._children.values():
            child.zero_grad(set_to_none)

    def to(self, device):
        for child in self._children.values():
            child.to(device)
        return self

    def cuda(self, index=0):
        for child in self._children.values():
            child.cuda(index)
        return self

    def cpu(self):
        for child in self._children.values():
            child.cpu()
        return self

    def __repr__(self):
        lines = [f"{type(self).__name__}("]
        for name, child in self._children.items():
            lines.append(f"  ({name}): {child!r}")
        lines.append(")")
        return "\n".join(lines)


class ModuleList(Module):
    """An indexable list of sub-modules."""

    def __init__(self, modules=()):
        super().__init__()
        self._items = []
        for module in modules:
            self.append(module)

    def append(self, module):
        key = str(len(self._items))
        self._items.append(module)
        self._children[key] = module
        return self

    def __getitem__(self, index):
        return self._items[index]

    def __len__(self):
        return len(self._items)

    def __iter__(self):
        return iter(self._items)
