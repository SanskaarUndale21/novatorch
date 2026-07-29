"""
Train a small CNN on MNIST.

    python examples/mnist_cnn.py --epochs 3 --batch-size 128

Downloads MNIST on first run (about 11 MB) into ./data/mnist.
Expect ~99% test accuracy after 3 epochs on any recent GPU.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import novatorch as nt
from novatorch.data import DataLoader, MNISTDataset


class CNN(nt.nn.Module):
    def __init__(self, dropout=0.25):
        super().__init__()
        self.conv1 = nt.Conv2d(1, 16, 3, padding=1)
        self.conv2 = nt.Conv2d(16, 32, 3, padding=1)
        self.pool = nt.MaxPool2d(2)
        self.fc1 = nt.Linear(32 * 7 * 7, 128)
        self.fc2 = nt.Linear(128, 10)
        self.dropout = dropout

    def forward(self, x):
        x = self.pool(nt.relu(self.conv1(x)))          # [B, 16, 14, 14]
        x = self.pool(nt.relu(self.conv2(x)))          # [B, 32,  7,  7]
        x = x.flatten(1)
        x = nt.relu(self.fc1(x))
        x = nt.functional.dropout(x, self.dropout, self.training)
        return self.fc2(x)


def evaluate(model, loader):
    model.eval()
    correct = total = 0
    with nt.no_grad():
        for images, labels in loader:
            preds = model(images).argmax(1)
            correct += int((preds.numpy() == labels.numpy()).sum())
            total += labels.numel
    model.train()
    return correct / max(total, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--data", default="./data/mnist")
    parser.add_argument("--save", default="mnist_cnn.npz")
    args = parser.parse_args()

    if not nt.cuda_available():
        print("This example needs a CUDA GPU.")
        return 1

    props = nt.device_properties(0)
    print(f"novatorch {nt.__version__} on {props['name']} (sm_{props['compute_capability']})")

    train_set = MNISTDataset(args.data, train=True)
    test_set = MNISTDataset(args.data, train=False)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=512, shuffle=False)
    print(f"train: {len(train_set)} images   test: {len(test_set)} images")

    model = CNN()
    optimizer = nt.Adam(model.parameters(), lr=args.lr)
    loss_fn = nt.CrossEntropyLoss()
    scheduler = nt.optim.CosineAnnealingLR(optimizer, T_max=args.epochs * len(train_loader))
    print(f"model parameters: {model.num_parameters():,}")

    for epoch in range(args.epochs):
        start = time.time()
        running = 0.0
        seen = 0
        for step, (images, labels) in enumerate(train_loader):
            logits = model(images)
            loss = loss_fn(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.clip_grad_norm(5.0)
            optimizer.step()
            scheduler.step()

            running += loss.item()
            seen += 1
            if step % 100 == 0:
                print(f"  epoch {epoch + 1} step {step:4d}/{len(train_loader)}  "
                      f"loss {loss.item():.4f}  lr {optimizer.get_lr():.2e}")

        nt.synchronize()
        elapsed = time.time() - start
        acc = evaluate(model, test_loader)
        print(f"epoch {epoch + 1}/{args.epochs}  avg loss {running / max(seen, 1):.4f}  "
              f"test accuracy {acc * 100:.2f}%  ({elapsed:.1f}s, "
              f"{len(train_set) / elapsed:.0f} img/s)")

    nt.save(model, args.save)
    print(f"saved weights to {args.save}")
    print(f"peak GPU memory: {nt.cuda_memory_stats(0)['peak_bytes'] / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
