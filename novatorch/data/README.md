# novatorch/data/

Datasets and the batching pipeline. Batches arrive as GPU tensors, ready to feed
straight into a model.

## Files

### `dataloader.py`
- **`Dataset`** - the interface: `__len__` and `__getitem__(idx)`. A sample is
  either an array or a tuple of arrays (typically `(input, label)`).
- **`TensorDataset(*arrays)`** - wraps numpy arrays that share a first
  dimension.
- **`DataLoader(dataset, batch_size=32, shuffle=True, drop_last=False,
  num_prefetch=2, device_str="cuda")`**
  - shuffles indices each epoch,
  - stacks the samples of a batch with numpy,
  - uploads to the GPU, keeping integer arrays as **int32** (class labels) and
    everything else as float32,
  - with `num_prefetch > 1`, builds the next batches on a background thread so
    the host-side stacking overlaps with GPU compute,
  - `len(loader)` is the number of batches.

### `datasets.py`
- **`MNISTDataset(root, train, download, normalize)`** - 28x28 grayscale digits
  returned as `[1, 28, 28]` float32 scaled to `[0, 1]` with int32 labels.
  Downloads from the S3/GCS mirrors (yann.lecun.com no longer serves the files)
  and falls back to the next mirror on failure.
- **`CIFAR10Dataset(root, train, download, normalize)`** - `[3, 32, 32]` images
  normalized to `[-1, 1]`, int32 labels, plus the `CLASSES` name list.
- **`RandomDataset(num_samples, input_shape, num_classes, seed)`** - synthetic
  data for benchmarks and smoke tests, no download needed.

## Usage

```python
from novatorch.data import DataLoader, MNISTDataset

train = MNISTDataset("./data/mnist", train=True)
loader = DataLoader(train, batch_size=128, shuffle=True)

for images, labels in loader:      # images: [128, 1, 28, 28], labels: [128] int32
    loss = loss_fn(model(images), labels)
```

## Writing your own dataset

```python
class MyDataset(nt.data.Dataset):
    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        x, y = self.items[idx]
        return x.astype(np.float32), np.int32(y)   # int32 labels for cross entropy
```

## Notes

- Labels must be integers for `CrossEntropyLoss`; returning floats is the most
  common mistake and produces a dtype error from the loss.
- Shuffling uses `numpy.random`, so `nt.manual_seed()` makes an epoch
  reproducible.
- Downloaded data lands in `./data/` by default, which is git-ignored.
