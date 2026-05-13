"""
Train a CNN on MNIST using TitanCore.

Usage:
    python examples/mnist_cnn.py

Expected: ~99% accuracy in 5 epochs on CUDA.
"""
import sys
sys.path.insert(0, ".")

import time
import numpy as np

import titancore as tc
from titancore.data import DataLoader, MNISTDataset

# -----------------------------------------------------------------------
# Model definition
# -----------------------------------------------------------------------
class CNN(tc.Module):
    def __init__(self):
        super().__init__()
        self.conv1  = self.register_module("conv1",  __import__('titancore._titancore_C', fromlist=['Conv2d']).Conv2d(1, 32, 3, padding=1))
        self.conv2  = self.register_module("conv2",  __import__('titancore._titancore_C', fromlist=['Conv2d']).Conv2d(32, 64, 3, padding=1))
        self.pool   = tc.MaxPool2d(2)
        self.fc1    = tc.Linear(64 * 14 * 14, 128)
        self.fc2    = tc.Linear(128, 10)
        self.relu   = tc.ReLU()
        self.drop   = tc.Dropout(0.5)

    def forward(self, x):
        x = self.relu(self.conv1(x))      # [B, 32, 28, 28]
        x = self.pool(self.relu(self.conv2(x)))  # [B, 64, 14, 14]
        x = x.flatten(1)                  # [B, 64*14*14]
        x = self.relu(self.fc1(x))
        x = self.drop(x)
        x = self.fc2(x)
        return x


def train():
    print("=" * 60)
    print("TitanCore MNIST CNN Training")
    print("=" * 60)

    # Check CUDA
    if not tc.cuda_available():
        print("Warning: CUDA not available, using CPU fallback")
        device_str = "cpu"
    else:
        device_str = "cuda"
        print(f"GPU: Available ({tc.num_gpus()} device(s))")

    # Hyperparameters
    batch_size   = 64
    lr           = 1e-3
    num_epochs   = 5
    log_interval = 100

    # Dataset
    print("\nLoading MNIST dataset...")
    try:
        train_ds = MNISTDataset(root="./data/mnist", train=True,  download=True)
        test_ds  = MNISTDataset(root="./data/mnist", train=False, download=True)
    except Exception as e:
        print(f"MNIST download failed: {e}")
        print("Using random synthetic data instead")
        from titancore.data import RandomDataset
        train_ds = RandomDataset(5000, (1, 28, 28), 10)
        test_ds  = RandomDataset(1000, (1, 28, 28), 10)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                               device_str=device_str)
    test_loader  = DataLoader(test_ds,  batch_size=256, shuffle=False,
                               device_str=device_str)

    print(f"Train: {len(train_ds)} samples | Test: {len(test_ds)} samples")

    # Model + optimizer + loss
    model     = CNN()
    if device_str == "cuda":
        model.cuda()
    optimizer = tc.Adam(model, lr=lr)
    criterion = tc.CrossEntropyLoss()

    # Enable profiler
    tc.Profiler.instance().enable()

    print(f"\nModel parameters: {model.num_parameters():,}")
    print(f"Batch size: {batch_size} | LR: {lr} | Epochs: {num_epochs}")
    print()

    for epoch in range(num_epochs):
        model.train()
        total_loss    = 0.0
        correct       = 0
        total         = 0
        epoch_start   = time.time()

        for batch_idx, (data, target) in enumerate(train_loader):
            optimizer.zero_grad()

            # Forward
            output = model(data)

            # Loss
            loss = criterion(output, target)

            # Backward
            loss.backward()

            # Gradient clipping
            params = model.parameters()
            tc.functional.relu  # touch functional to avoid import issue

            # Update
            optimizer.step()

            # Stats (get scalar value)
            loss_val   = loss.item()
            total_loss += loss_val

            # Count correct predictions
            if device_str == "cuda":
                pred = output.argmax(-1).cpu().numpy()
                tgt  = target.cpu().numpy().astype(int)
            else:
                pred = output.argmax(-1).numpy()
                tgt  = target.numpy().astype(int)

            correct += (pred == tgt).sum()
            total   += len(tgt)

            if batch_idx % log_interval == 0:
                elapsed  = time.time() - epoch_start
                samples_per_sec = (batch_idx + 1) * batch_size / max(elapsed, 1e-6)
                acc = 100.0 * correct / max(total, 1)
                print(f"Epoch {epoch+1}/{num_epochs} "
                      f"[{batch_idx * batch_size:>5d}/{len(train_ds)}] "
                      f"Loss: {loss_val:.4f} "
                      f"Acc: {acc:.1f}% "
                      f"Speed: {samples_per_sec:.0f} samples/s")

                # Record profiler step
                tc.Profiler.instance().record_step(loss_val, optimizer.get_lr(),
                                                    samples_per_sec)

        epoch_time = time.time() - epoch_start
        train_acc  = 100.0 * correct / max(total, 1)
        avg_loss   = total_loss / len(train_loader)

        # Evaluation
        model.eval()
        test_correct = 0
        test_total   = 0

        for data, target in test_loader:
            output = model(data)
            if device_str == "cuda":
                pred = output.argmax(-1).cpu().numpy()
                tgt  = target.cpu().numpy().astype(int)
            else:
                pred = output.argmax(-1).numpy()
                tgt  = target.numpy().astype(int)
            test_correct += (pred == tgt).sum()
            test_total   += len(tgt)

        test_acc = 100.0 * test_correct / max(test_total, 1)

        print(f"\n--- Epoch {epoch+1}/{num_epochs} Summary ---")
        print(f"  Train Loss: {avg_loss:.4f}  Train Acc: {train_acc:.2f}%")
        print(f"  Test  Acc: {test_acc:.2f}%")
        print(f"  Time: {epoch_time:.1f}s")
        print()

    # Print profiler report
    tc.Profiler.instance().print_report()

    # GPU memory stats
    if device_str == "cuda":
        stats = tc.cuda_memory_stats()
        print(f"Peak VRAM: {stats['peak_bytes'] / 1e6:.1f} MB")
        print(f"Reserved:  {stats['total_reserved'] / 1e6:.1f} MB")

    print("\nTraining complete!")
    return model


if __name__ == "__main__":
    train()
