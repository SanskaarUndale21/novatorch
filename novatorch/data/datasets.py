"""
Built-in datasets: MNIST, CIFAR-10, random synthetic data.
"""
import os
import gzip
import struct
import urllib.request
import numpy as np
from .dataloader import Dataset


class MNISTDataset(Dataset):
    """
    MNIST handwritten digits.
    Auto-downloads if not present.
    """
    # yann.lecun.com no longer serves these files; try the known mirrors in order
    MIRRORS = [
        "https://ossci-datasets.s3.amazonaws.com/mnist/",
        "https://storage.googleapis.com/cvdf-datasets/mnist/",
    ]
    FILES = {
        "train_images": "train-images-idx3-ubyte.gz",
        "train_labels": "train-labels-idx1-ubyte.gz",
        "test_images":  "t10k-images-idx3-ubyte.gz",
        "test_labels":  "t10k-labels-idx1-ubyte.gz",
    }

    def __init__(self, root: str = "./data/mnist", train: bool = True,
                 download: bool = True, normalize: bool = True):
        self.root      = root
        self.train     = train
        self.normalize = normalize

        os.makedirs(root, exist_ok=True)
        if download:
            self._download()

        prefix = "train" if train else "test"
        self.images = self._load_images(os.path.join(root, f"{prefix}_images"))
        self.labels = self._load_labels(os.path.join(root, f"{prefix}_labels"))

        if normalize:
            self.images = self.images.astype(np.float32) / 255.0

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = self.images[idx].reshape(1, 28, 28).astype(np.float32)   # [C, H, W]
        lbl = np.int32(self.labels[idx])
        return img, lbl

    def _download(self):
        prefix = "train" if self.train else "test"
        for key in [f"{prefix}_images", f"{prefix}_labels"]:
            path = os.path.join(self.root, key)
            if os.path.exists(path):
                continue
            gz_path = path + ".gz"
            last_error = None
            for mirror in self.MIRRORS:
                url = mirror + self.FILES[key]
                try:
                    print(f"Downloading {url} ...")
                    urllib.request.urlretrieve(url, gz_path)
                    last_error = None
                    break
                except Exception as err:       # try the next mirror
                    last_error = err
            if last_error is not None:
                raise RuntimeError(
                    f"could not download MNIST file '{self.FILES[key]}': {last_error}")
            with gzip.open(gz_path, "rb") as f_in, open(path, "wb") as f_out:
                f_out.write(f_in.read())
            os.remove(gz_path)

    def _load_images(self, path):
        with open(path, "rb") as f:
            magic, n, h, w = struct.unpack(">IIII", f.read(16))
            return np.frombuffer(f.read(), dtype=np.uint8).reshape(n, h * w)

    def _load_labels(self, path):
        with open(path, "rb") as f:
            magic, n = struct.unpack(">II", f.read(8))
            return np.frombuffer(f.read(), dtype=np.uint8)


class CIFAR10Dataset(Dataset):
    """
    CIFAR-10 image classification dataset.
    Auto-downloads if not present.
    """
    URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
    CLASSES = ["airplane","automobile","bird","cat","deer",
               "dog","frog","horse","ship","truck"]

    def __init__(self, root: str = "./data/cifar10", train: bool = True,
                 download: bool = True, normalize: bool = True):
        self.root      = root
        self.train     = train
        self.normalize = normalize

        os.makedirs(root, exist_ok=True)
        if download:
            self._download()

        self.images, self.labels = self._load()

        if normalize:
            # Normalize to [-1, 1]
            self.images = self.images.astype(np.float32) / 127.5 - 1.0

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = self.images[idx].reshape(3, 32, 32).astype(np.float32)
        lbl = np.int32(self.labels[idx])
        return img, lbl

    def _download(self):
        tar_path = os.path.join(self.root, "cifar10.tar.gz")
        if not os.path.exists(tar_path):
            print(f"Downloading CIFAR-10...")
            urllib.request.urlretrieve(self.URL, tar_path)
        extract_dir = os.path.join(self.root, "cifar-10-batches-py")
        if not os.path.exists(extract_dir):
            import tarfile
            with tarfile.open(tar_path, "r:gz") as f:
                f.extractall(self.root)

    def _load(self):
        import pickle
        data_dir = os.path.join(self.root, "cifar-10-batches-py")
        images, labels = [], []

        if self.train:
            files = [f"data_batch_{i}" for i in range(1, 6)]
        else:
            files = ["test_batch"]

        for fname in files:
            path = os.path.join(data_dir, fname)
            if not os.path.exists(path):
                raise FileNotFoundError(f"CIFAR-10 file not found: {path}. Run with download=True.")
            with open(path, "rb") as f:
                d = pickle.load(f, encoding="bytes")
            images.append(d[b"data"])
            labels.extend(d[b"labels"])

        images = np.concatenate(images, axis=0).astype(np.uint8)
        labels = np.array(labels, dtype=np.int32)
        return images, labels


class RandomDataset(Dataset):
    """Synthetic random dataset for benchmarking."""
    def __init__(self, num_samples=1000, input_shape=(3, 32, 32), num_classes=10,
                 seed=42):
        rng = np.random.RandomState(seed)
        self.data   = rng.randn(num_samples, *input_shape).astype(np.float32)
        self.labels = rng.randint(0, num_classes, num_samples).astype(np.int32)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]
