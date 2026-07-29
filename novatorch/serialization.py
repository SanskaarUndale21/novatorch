"""Saving and loading model weights.

State dicts are stored as compressed .npz files, so they can be inspected with
plain numpy and moved between machines without novatorch installed.
"""
import numpy as np

from . import _novatorch_C as _C


def _to_numpy_dict(state):
    out = {}
    for key, value in state.items():
        out[key] = value.numpy() if isinstance(value, _C.Tensor) else np.asarray(value)
    return out


def save(model_or_state, path):
    """Save a module's parameters (or a plain state dict) to `path`."""
    state = model_or_state.state_dict() if hasattr(model_or_state, "state_dict") \
        else model_or_state
    np.savez_compressed(path, **_to_numpy_dict(state))
    return path


def load(model, path, strict=True, device=None):
    """Load parameters from `path` into `model` (in place)."""
    with np.load(path) as archive:
        state = {}
        for key in archive.files:
            arr = archive[key]
            dtype = _C.DType.int32 if arr.dtype.kind in "iu" else _C.DType.float32
            cuda = True if device is None else device.is_cuda()
            state[key] = _C.Tensor.from_numpy(arr, cuda, dtype)
    model.load_state_dict(state, strict)
    return model


def save_checkpoint(path, model, optimizer=None, epoch=0, extra=None):
    """Save weights plus training metadata (epoch, learning rate, ...)."""
    payload = _to_numpy_dict(model.state_dict())
    payload["__epoch__"] = np.array([epoch], dtype=np.int64)
    if optimizer is not None:
        payload["__lr__"] = np.array([optimizer.get_lr()], dtype=np.float32)
        payload["__steps__"] = np.array([optimizer.num_steps()], dtype=np.int64)
    if extra:
        for key, value in extra.items():
            payload["__extra_" + key] = np.asarray(value)
    np.savez_compressed(path, **payload)
    return path


def load_checkpoint(path, model, optimizer=None, strict=True):
    """Restore a checkpoint written by save_checkpoint. Returns the metadata."""
    meta = {"epoch": 0, "extra": {}}
    with np.load(path) as archive:
        state = {}
        for key in archive.files:
            arr = archive[key]
            if key == "__epoch__":
                meta["epoch"] = int(arr[0])
            elif key == "__lr__":
                meta["lr"] = float(arr[0])
            elif key == "__steps__":
                meta["steps"] = int(arr[0])
            elif key.startswith("__extra_"):
                meta["extra"][key[len("__extra_"):]] = arr
            else:
                dtype = _C.DType.int32 if arr.dtype.kind in "iu" else _C.DType.float32
                state[key] = _C.Tensor.from_numpy(arr, True, dtype)
    model.load_state_dict(state, strict)
    if optimizer is not None and "lr" in meta:
        optimizer.set_lr(meta["lr"])
    return meta
