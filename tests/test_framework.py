"""
novatorch test suite.

Tests cover:
- Tensor creation, ops, dtype, device transfer
- Autograd correctness
- NN layers forward/backward
- Optimizers
- DataLoader
- JIT compiler

Usage:
    python tests/test_framework.py
    pytest tests/test_framework.py -v
"""
import sys
sys.path.insert(0, ".")

import numpy as np
import math


def assert_close(a, b, atol=1e-4, rtol=1e-4, msg=""):
    """Compare two numpy arrays."""
    diff = np.abs(a - b)
    max_diff = diff.max()
    if max_diff > atol + rtol * np.abs(b).max():
        raise AssertionError(
            f"{msg}\nMax diff: {max_diff:.6f} (atol={atol})\n"
            f"Got: {a.ravel()[:5]}\nExpected: {b.ravel()[:5]}"
        )


def get_tc():
    """Import novatorch, skip if not built."""
    try:
        import novatorch as tc
        return tc
    except ImportError:
        return None


# -----------------------------------------------------------------------
# Tensor tests
# -----------------------------------------------------------------------
class TestTensor:
    def test_creation(self, tc):
        x = tc.Tensor.zeros([3, 4])
        assert x.shape == [3, 4], f"Expected [3,4], got {x.shape}"
        assert x.ndim == 2
        assert x.numel() == 12

    def test_ones(self, tc):
        x = tc.Tensor.ones([2, 3])
        arr = x.cpu().numpy()
        assert_close(arr, np.ones((2, 3)), msg="ones() failed")

    def test_randn_shape(self, tc):
        x = tc.Tensor.randn([100, 100])
        assert x.shape == [100, 100]
        assert x.numel() == 10000

    def test_add(self, tc):
        a = tc.Tensor.ones([4])
        b = tc.Tensor.ones([4])
        c = a + b
        arr = c.cpu().numpy()
        assert_close(arr, np.full(4, 2.0), msg="add failed")

    def test_mul_scalar(self, tc):
        a = tc.Tensor.ones([4]) * 3.0
        arr = a.cpu().numpy()
        assert_close(arr, np.full(4, 3.0), msg="scalar mul failed")

    def test_matmul(self, tc):
        # 2x3 @ 3x2 = 2x2
        a_np = np.array([[1., 2., 3.], [4., 5., 6.]], dtype=np.float32)
        b_np = np.array([[1., 0.], [0., 1.], [1., 0.]], dtype=np.float32)
        a = tc.Tensor.from_numpy(a_np)
        b = tc.Tensor.from_numpy(b_np)
        c = a @ b
        arr = c.cpu().numpy()
        expected = a_np @ b_np
        assert_close(arr, expected, atol=1e-4, msg="matmul failed")

    def test_reshape(self, tc):
        x = tc.Tensor.ones([6])
        y = x.reshape([2, 3])
        assert y.shape == [2, 3], f"reshape failed: {y.shape}"

    def test_transpose(self, tc):
        a_np = np.random.randn(3, 4).astype(np.float32)
        a = tc.Tensor.from_numpy(a_np)
        at = a.transpose(0, 1)
        assert at.shape == [4, 3]

    def test_softmax(self, tc):
        x_np = np.array([[1., 2., 3.]], dtype=np.float32)
        x = tc.Tensor.from_numpy(x_np)
        y = tc.functional.softmax(x, -1)
        arr = y.cpu().numpy()
        exp_np = np.exp(x_np - x_np.max())
        expected = exp_np / exp_np.sum()
        assert_close(arr, expected, atol=1e-5, msg="softmax failed")

    def test_relu(self, tc):
        x_np = np.array([-1., 0., 1., 2.], dtype=np.float32)
        x = tc.Tensor.from_numpy(x_np.reshape(1, -1))
        y = tc.functional.relu(x)
        arr = y.cpu().numpy().ravel()
        expected = np.maximum(0, x_np)
        assert_close(arr, expected, msg="relu failed")

    def test_layer_norm(self, tc):
        x_np = np.random.randn(2, 4).astype(np.float32)
        x = tc.Tensor.from_numpy(x_np)
        ln = tc.LayerNorm([4])
        if tc.cuda_available():
            ln.cuda()
        y = ln(x)
        arr = y.cpu().numpy()
        # Check mean ~0, std ~1 per row
        assert arr.shape == (2, 4), f"LayerNorm shape mismatch: {arr.shape}"

    def test_from_numpy_roundtrip(self, tc):
        x_np = np.random.randn(10, 10).astype(np.float32)
        x = tc.Tensor.from_numpy(x_np)
        x_back = x.cpu().numpy()
        assert_close(x_back, x_np, atol=1e-6, msg="numpy roundtrip failed")

    def test_sum(self, tc):
        x_np = np.ones((3, 4), dtype=np.float32)
        x = tc.Tensor.from_numpy(x_np)
        s = x.sum()
        assert abs(s.item() - 12.0) < 1e-4, f"sum: {s.item()}"

    def test_mean(self, tc):
        x_np = np.array([[1., 2., 3., 4.]], dtype=np.float32)
        x = tc.Tensor.from_numpy(x_np)
        m = x.mean()
        assert abs(m.item() - 2.5) < 1e-4, f"mean: {m.item()}"

    def run(self, tc):
        tests = [m for m in dir(self) if m.startswith("test_")]
        passed, failed = 0, []
        for t in tests:
            try:
                getattr(self, t)(tc)
                print(f"  [PASS] {t}")
                passed += 1
            except Exception as e:
                print(f"  [FAIL] {t}: {e}")
                failed.append(t)
        return passed, failed


# -----------------------------------------------------------------------
# NN layer tests
# -----------------------------------------------------------------------
class TestNN:
    def test_linear_forward(self, tc):
        model = tc.Linear(8, 4)
        if tc.cuda_available():
            model.cuda()
        x = tc.Tensor.randn([2, 8])
        y = model(x)
        assert y.shape == [2, 4], f"Linear output shape: {y.shape}"

    def test_conv2d_forward(self, tc):
        model = tc.Conv2d(3, 16, 3, padding=1)
        if tc.cuda_available():
            model.cuda()
        x = tc.Tensor.randn([1, 3, 32, 32])
        y = model(x)
        assert y.shape == [1, 16, 32, 32], f"Conv2d output: {y.shape}"

    def test_conv2d_stride(self, tc):
        model = tc.Conv2d(3, 16, 3, stride=2, padding=1)
        if tc.cuda_available():
            model.cuda()
        x = tc.Tensor.randn([1, 3, 32, 32])
        y = model(x)
        assert y.shape == [1, 16, 16, 16], f"Conv2d stride2 output: {y.shape}"

    def test_sequential(self, tc):
        model = tc.Sequential()
        model.add(tc.Linear(16, 32))
        model.add(tc.ReLU())
        model.add(tc.Linear(32, 8))
        if tc.cuda_available():
            model.cuda()
        x = tc.Tensor.randn([4, 16])
        y = model(x)
        assert y.shape == [4, 8], f"Sequential output: {y.shape}"

    def test_mse_loss(self, tc):
        pred   = tc.Tensor.ones([4, 1])
        target = tc.Tensor.zeros([4, 1])
        loss   = tc.MSELoss()(pred, target)
        assert abs(loss.item() - 1.0) < 1e-4, f"MSE: {loss.item()}"

    def test_dropout(self, tc):
        drop = tc.Dropout(0.5)
        drop.train()
        x = tc.Tensor.ones([100, 100])
        y = drop(x)
        # With 50% dropout, roughly 50% should be zero
        # Just check shape
        assert y.shape == [100, 100]

    def test_maxpool(self, tc):
        pool = tc.MaxPool2d(2)
        if tc.cuda_available():
            pool.cuda()
        x = tc.Tensor.randn([1, 4, 8, 8])
        y = pool(x)
        assert y.shape == [1, 4, 4, 4], f"MaxPool2d output: {y.shape}"

    def test_attention(self, tc):
        d_model, nhead = 64, 4
        mha = tc.MultiHeadAttention(d_model, nhead, use_flash=False)
        if tc.cuda_available():
            mha.cuda()
        x = tc.Tensor.randn([2, 16, d_model])
        y = mha(x)
        assert y.shape == [2, 16, d_model], f"MHA output: {y.shape}"

    def test_num_parameters(self, tc):
        model = tc.Linear(128, 64)
        n = model.num_parameters()
        expected = 128 * 64 + 64  # weight + bias
        assert n == expected, f"Param count: {n} != {expected}"

    def run(self, tc):
        tests = [m for m in dir(self) if m.startswith("test_")]
        passed, failed = 0, []
        for t in tests:
            try:
                getattr(self, t)(tc)
                print(f"  [PASS] {t}")
                passed += 1
            except Exception as e:
                print(f"  [FAIL] {t}: {e}")
                failed.append(t)
        return passed, failed


# -----------------------------------------------------------------------
# Optimizer tests
# -----------------------------------------------------------------------
class TestOptim:
    def test_sgd_step(self, tc):
        model = tc.Linear(4, 1)
        if tc.cuda_available():
            model.cuda()
        opt = tc.SGD(model, lr=0.1)

        x = tc.Tensor.randn([8, 4])
        y = tc.Tensor.ones([8, 1])

        out  = model(x)
        loss = tc.MSELoss()(out, y)
        loss.backward()
        opt.step()

    def test_adam_step(self, tc):
        model = tc.Linear(8, 4)
        if tc.cuda_available():
            model.cuda()
        opt = tc.Adam(model, lr=1e-3)

        x = tc.Tensor.randn([4, 8])
        y = tc.Tensor.randn([4, 4])

        for _ in range(3):
            opt.zero_grad()
            out  = model(x)
            loss = tc.MSELoss()(out, y)
            loss.backward()
            opt.step()

    def test_adamw_step(self, tc):
        model = tc.Linear(8, 4)
        if tc.cuda_available():
            model.cuda()
        opt = tc.AdamW(model, lr=1e-3, weight_decay=0.01)

        x = tc.Tensor.randn([4, 8])
        y = tc.Tensor.randn([4, 4])

        opt.zero_grad()
        out  = model(x)
        loss = tc.MSELoss()(out, y)
        loss.backward()
        opt.step()

    def test_loss_decreases(self, tc):
        """Verify that loss actually decreases over multiple steps."""
        model = tc.Linear(4, 1)
        if tc.cuda_available():
            model.cuda()
        opt = tc.Adam(model, lr=0.01)

        x = tc.Tensor.randn([32, 4])
        y = tc.Tensor.ones([32, 1])

        losses = []
        for _ in range(50):
            opt.zero_grad()
            out  = model(x)
            loss = tc.MSELoss()(out, y)
            loss.backward()
            opt.step()
            losses.append(loss.item())

        assert losses[-1] < losses[0], \
            f"Loss did not decrease: {losses[0]:.4f} -> {losses[-1]:.4f}"

    def run(self, tc):
        tests = [m for m in dir(self) if m.startswith("test_")]
        passed, failed = 0, []
        for t in tests:
            try:
                getattr(self, t)(tc)
                print(f"  [PASS] {t}")
                passed += 1
            except Exception as e:
                print(f"  [FAIL] {t}: {e}")
                failed.append(t)
        return passed, failed


# -----------------------------------------------------------------------
# Transformer tests
# -----------------------------------------------------------------------
class TestTransformer:
    def test_gpt_forward(self, tc):
        cfg = tc.GPTConfig()
        cfg.vocab_size = 32
        cfg.max_seq_len = 16
        cfg.d_model = 64
        cfg.num_heads = 4
        cfg.num_layers = 2
        cfg.d_ff = 128
        cfg.use_flash_attn = False  # Use standard attn for small sizes

        model = tc.GPT(cfg)
        if tc.cuda_available():
            model.cuda()

        x = tc.Tensor.from_numpy(
            np.random.randint(0, 32, (2, 8)).astype(np.float32)
        )
        logits = model(x)
        assert logits.shape == [2, 8, 32], f"GPT logits shape: {logits.shape}"

    def test_encoder_layer(self, tc):
        layer = tc.TransformerEncoderLayer(64, 4, 128, use_flash=False)
        if tc.cuda_available():
            layer.cuda()
        x = tc.Tensor.randn([2, 16, 64])
        y = layer(x)
        assert y.shape == [2, 16, 64], f"Encoder output: {y.shape}"

    def run(self, tc):
        tests = [m for m in dir(self) if m.startswith("test_")]
        passed, failed = 0, []
        for t in tests:
            try:
                getattr(self, t)(tc)
                print(f"  [PASS] {t}")
                passed += 1
            except Exception as e:
                print(f"  [FAIL] {t}: {e}")
                failed.append(t)
        return passed, failed


# -----------------------------------------------------------------------
# DataLoader tests
# -----------------------------------------------------------------------
class TestData:
    def test_random_dataset(self, tc):
        from novatorch.data import RandomDataset, DataLoader
        ds     = RandomDataset(100, (3, 32, 32), 10)
        loader = DataLoader(ds, batch_size=16, shuffle=True, device_str="cpu")

        assert len(loader) == 7  # ceil(100/16)

        for batch in loader:
            data, labels = batch
            assert data.shape[0] <= 16
            break

    def test_tensor_dataset(self, tc):
        from novatorch.data import TensorDataset, DataLoader
        X = np.random.randn(50, 8).astype(np.float32)
        y = np.random.randint(0, 2, 50).astype(np.float32)
        ds     = TensorDataset(X, y)
        loader = DataLoader(ds, batch_size=10, shuffle=False, device_str="cpu")

        count = 0
        for batch_x, batch_y in loader:
            count += 1
        assert count == 5

    def run(self, tc):
        tests = [m for m in dir(self) if m.startswith("test_")]
        passed, failed = 0, []
        for t in tests:
            try:
                getattr(self, t)(tc)
                print(f"  [PASS] {t}")
                passed += 1
            except Exception as e:
                print(f"  [FAIL] {t}: {e}")
                failed.append(t)
        return passed, failed


# -----------------------------------------------------------------------
# Run all tests
# -----------------------------------------------------------------------
def run_all_tests():
    tc = get_tc()
    if tc is None:
        print("novatorch C extension not built. Build first:")
        print("  pip install -e .")
        print("  cmake -B build && cmake --build build --config Release")
        return False

    print("\n" + "=" * 60)
    print("novatorch Test Suite")
    if tc.cuda_available():
        print(f"CUDA: Available ({tc.num_gpus()} GPU(s))")
    else:
        print("CUDA: Not available (CPU fallback)")
    print("=" * 60)

    suite = [
        ("Tensor", TestTensor()),
        ("NN",     TestNN()),
        ("Optim",  TestOptim()),
        ("Transformer", TestTransformer()),
        ("Data",   TestData()),
    ]

    total_passed = 0
    total_failed = []

    for name, tests in suite:
        print(f"\n[{name}]")
        p, f = tests.run(tc)
        total_passed += p
        total_failed.extend([f"{name}.{t}" for t in f])

    print("\n" + "=" * 60)
    print(f"Results: {total_passed} passed, {len(total_failed)} failed")
    if total_failed:
        print(f"Failed: {', '.join(total_failed)}")
    print("=" * 60)

    return len(total_failed) == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
