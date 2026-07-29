"""
DataLoader with async prefetching, shuffling, and GPU pin-memory.
"""
import numpy as np
import threading
import queue
from typing import Iterator, Optional, List, Tuple, Union

try:
    import novatorch._novatorch_C as _C
    _HAS_CUDA = True
except ImportError:
    _HAS_CUDA = False


class Dataset:
    """Base dataset class."""
    def __len__(self) -> int:
        raise NotImplementedError

    def __getitem__(self, idx: int):
        raise NotImplementedError


class TensorDataset(Dataset):
    """Dataset wrapping numpy arrays or Tensors."""
    def __init__(self, *arrays):
        assert len(arrays) > 0
        n = len(arrays[0]) if hasattr(arrays[0], '__len__') else arrays[0].shape[0]
        self.arrays = arrays
        self._len   = n

    def __len__(self):
        return self._len

    def __getitem__(self, idx):
        return tuple(a[idx] for a in self.arrays)


class DataLoader:
    """
    Efficient DataLoader with:
    - Shuffle each epoch
    - Async CPU -> GPU transfer
    - Prefetch queue (double-buffering)
    """
    def __init__(
        self,
        dataset:    Dataset,
        batch_size: int  = 32,
        shuffle:    bool = True,
        drop_last:  bool = False,
        num_prefetch: int = 2,
        device_str: str  = "cuda",
    ):
        self.dataset      = dataset
        self.batch_size   = batch_size
        self.shuffle      = shuffle
        self.drop_last    = drop_last
        self.num_prefetch = num_prefetch
        self.device_str   = device_str
        self._n           = len(dataset)

    def __len__(self) -> int:
        n = self._n // self.batch_size
        if not self.drop_last and self._n % self.batch_size != 0:
            n += 1
        return n

    def __iter__(self) -> Iterator:
        indices = np.arange(self._n)
        if self.shuffle:
            np.random.shuffle(indices)

        if self.drop_last:
            indices = indices[:len(indices) - len(indices) % self.batch_size]

        # Split into batches
        batches = [
            indices[i:i + self.batch_size]
            for i in range(0, len(indices), self.batch_size)
        ]

        if self.num_prefetch <= 1:
            # Simple sequential iterator
            for batch_idx in batches:
                yield self._load_batch(batch_idx)
        else:
            # Prefetch with background thread
            yield from self._prefetch_iter(batches)

    def _load_batch(self, batch_idx: np.ndarray):
        items = [self.dataset[i] for i in batch_idx]
        if isinstance(items[0], tuple):
            # Multiple arrays (e.g. (data, label))
            arrays = tuple(
                np.stack([item[k] for item in items])
                for k in range(len(items[0]))
            )
            if _HAS_CUDA and self.device_str.startswith("cuda"):
                return tuple(self._to_cuda(a) for a in arrays)
            return arrays
        else:
            arr = np.stack(items)
            if _HAS_CUDA and self.device_str.startswith("cuda"):
                return self._to_cuda(arr)
            return arr

    def _to_cuda(self, arr: np.ndarray):
        """Upload a numpy batch to the GPU, keeping integer labels as int32."""
        if not _HAS_CUDA:
            return arr
        if arr.dtype.kind in "iub":
            arr = np.ascontiguousarray(arr, dtype=np.int32)
            return _C.Tensor.from_numpy(arr, True, _C.DType.int32)
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        return _C.Tensor.from_numpy(arr, True, _C.DType.float32)

    def _prefetch_iter(self, batches):
        q = queue.Queue(maxsize=self.num_prefetch)
        sentinel = object()

        def producer():
            for b in batches:
                q.put(self._load_batch(b))
            q.put(sentinel)

        t = threading.Thread(target=producer, daemon=True)
        t.start()

        while True:
            item = q.get()
            if item is sentinel:
                break
            yield item

        t.join()
