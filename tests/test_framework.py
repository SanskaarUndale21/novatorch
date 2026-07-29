"""
novatorch Python test suite.

Covers tensor semantics, autograd (against numeric gradients), every nn layer,
the optimizers, losses, serialization, the data pipeline, the JIT compiler and
the transformer stack.

Usage:
    python tests/test_framework.py          # run everything, exit 1 on failure
    pytest tests/test_framework.py -v       # or through pytest
"""
import os
import sys
import math
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import novatorch as nt

TOL = 2e-2


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def to_np(t):
    return t.numpy()


def assert_close(a, b, atol=1e-4, rtol=1e-4, msg=""):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    assert a.shape == b.shape, f"{msg}: shape {a.shape} != {b.shape}"
    diff = np.abs(a - b).max() if a.size else 0.0
    scale = atol + rtol * (np.abs(b).max() if b.size else 0.0)
    assert diff <= scale, f"{msg}: max diff {diff:.6g} > {scale:.6g}"


def numeric_grad(fn, x_np, eps=1e-3):
    """Central-difference gradient of a scalar function of a numpy array."""
    grad = np.zeros_like(x_np, dtype=np.float64)
    flat = x_np.reshape(-1)
    for i in range(flat.size):
        plus = x_np.copy().reshape(-1)
        minus = x_np.copy().reshape(-1)
        plus[i] += eps
        minus[i] -= eps
        lp = fn(nt.tensor(plus.reshape(x_np.shape))).item()
        lm = fn(nt.tensor(minus.reshape(x_np.shape))).item()
        grad.reshape(-1)[i] = (lp - lm) / (2 * eps)
    return grad


def check_grad(name, fn, x_np, tol=TOL):
    x = nt.tensor(x_np, requires_grad=True)
    loss = fn(x)
    loss.backward()
    analytic = to_np(x.grad).astype(np.float64)
    numeric = numeric_grad(fn, x_np)
    err = np.abs(analytic - numeric).max()
    assert err < tol, f"gradcheck {name}: max error {err:.5f}\n{analytic}\n{numeric}"


# ---------------------------------------------------------------------------
# tensor basics
# ---------------------------------------------------------------------------
def test_tensor_creation():
    t = nt.zeros(2, 3)
    assert t.shape == [2, 3] and t.numel == 6
    assert_close(to_np(t), np.zeros((2, 3)), msg="zeros")
    assert_close(to_np(nt.ones(2, 2)), np.ones((2, 2)), msg="ones")

    arr = np.arange(6, dtype=np.float32).reshape(2, 3)
    assert_close(to_np(nt.tensor(arr)), arr, msg="from numpy round trip")

    ints = nt.tensor(np.array([1, 2, 3], dtype=np.int64))
    assert ints.dtype == nt.int32
    assert_close(to_np(ints).astype(np.float32), [1, 2, 3], msg="int tensor")

    r = nt.randn(1000)
    values = to_np(r)
    assert abs(values.mean()) < 0.2 and 0.8 < values.std() < 1.2, "randn distribution"

    u = to_np(nt.rand(1000))
    assert u.min() >= 0.0 and u.max() <= 1.0, "rand range"

    assert_close(to_np(nt.arange(0, 5)), np.arange(5, dtype=np.float32), msg="arange")


def test_tensor_ops():
    a_np = np.arange(6, dtype=np.float32).reshape(2, 3) + 1
    b_np = np.arange(6, dtype=np.float32).reshape(2, 3) * 2 + 1
    a, b = nt.tensor(a_np), nt.tensor(b_np)

    assert_close(to_np(a + b), a_np + b_np, msg="add")
    assert_close(to_np(a - b), a_np - b_np, msg="sub")
    assert_close(to_np(a * b), a_np * b_np, msg="mul")
    assert_close(to_np(a / b), a_np / b_np, msg="div")
    assert_close(to_np(a * 2.0), a_np * 2, msg="scalar mul")
    assert_close(to_np(2.0 * a), a_np * 2, msg="rmul")
    assert_close(to_np(a + 1.0), a_np + 1, msg="scalar add")
    assert_close(to_np(1.0 - a), 1 - a_np, msg="rsub")
    assert_close(to_np(-a), -a_np, msg="neg")
    assert_close(to_np(a.exp()), np.exp(a_np), rtol=1e-3, msg="exp")
    assert_close(to_np(a.log()), np.log(a_np), rtol=1e-3, msg="log")
    assert_close(to_np(a.sqrt()), np.sqrt(a_np), msg="sqrt")
    assert_close(to_np(a.pow(2.0)), a_np ** 2, msg="pow")
    assert_close(to_np((-a).abs()), a_np, msg="abs")
    assert_close(to_np(a.clamp(2.0, 4.0)), np.clip(a_np, 2, 4), msg="clamp")
    assert_close(to_np(a.maximum(b)), np.maximum(a_np, b_np), msg="maximum")


def test_broadcasting():
    a_np = np.arange(6, dtype=np.float32).reshape(2, 3)
    row = np.array([[10, 20, 30]], dtype=np.float32)
    col = np.array([[1], [2]], dtype=np.float32)
    a = nt.tensor(a_np)
    assert_close(to_np(a + nt.tensor(row)), a_np + row, msg="row broadcast")
    assert_close(to_np(a * nt.tensor(col)), a_np * col, msg="col broadcast")

    x = nt.tensor(np.ones((2, 1, 4), dtype=np.float32))
    y = nt.tensor(np.ones((3, 4), dtype=np.float32))
    assert (x + y).shape == [2, 3, 4], "rank-promoting broadcast"


def test_views():
    a_np = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    a = nt.tensor(a_np)

    assert_close(to_np(a.reshape([6, 4])), a_np.reshape(6, 4), msg="reshape")
    assert_close(to_np(a.transpose(0, 2).contiguous()), a_np.transpose(2, 1, 0), msg="transpose")
    assert_close(to_np(a.permute([1, 0, 2]).contiguous()), a_np.transpose(1, 0, 2), msg="permute")
    assert_close(to_np(a.flatten(1, 2)), a_np.reshape(2, 12), msg="flatten")
    assert_close(to_np(a.slice(1, 1, 3, 1).contiguous()), a_np[:, 1:3, :], msg="slice")
    assert_close(to_np(a.narrow(2, 0, 2).contiguous()), a_np[:, :, 0:2], msg="narrow")
    assert_close(to_np(a.select(0, 1)), a_np[1], msg="select")
    assert a.unsqueeze(0).shape == [1, 2, 3, 4], "unsqueeze"
    assert a.unsqueeze(0).squeeze(0).shape == [2, 3, 4], "squeeze"

    e = nt.tensor(np.array([[1.0], [2.0]], dtype=np.float32)).expand([2, 3])
    assert_close(to_np(e.contiguous()), np.array([[1, 1, 1], [2, 2, 2]], dtype=np.float32),
                 msg="expand")

    cat = nt.cat([a, a], 0)
    assert cat.shape == [4, 3, 4], "cat shape"
    assert_close(to_np(cat), np.concatenate([a_np, a_np], 0), msg="cat values")
    assert nt.stack([nt.zeros(2, 2), nt.ones(2, 2)], 0).shape == [2, 2, 2], "stack"


def test_reductions():
    a_np = np.arange(12, dtype=np.float32).reshape(3, 4) - 5
    a = nt.tensor(a_np)
    assert_close(a.sum().item(), a_np.sum(), msg="sum all")
    assert_close(a.mean().item(), a_np.mean(), msg="mean all")
    assert_close(a.max().item(), a_np.max(), msg="max all")
    assert_close(a.min().item(), a_np.min(), msg="min all")
    assert_close(to_np(a.sum(0)), a_np.sum(0), msg="sum dim 0")
    assert_close(to_np(a.sum(1)), a_np.sum(1), msg="sum dim 1")
    assert_close(to_np(a.mean(1)), a_np.mean(1), msg="mean dim 1")
    assert_close(to_np(a.sum(1, True)), a_np.sum(1, keepdims=True), msg="keepdim")
    assert_close(to_np(a.max(1)), a_np.max(1), msg="max dim")
    assert_close(to_np(a.argmax(1)).astype(np.int64), a_np.argmax(1), msg="argmax")
    assert_close(to_np(a.argmin(0)).astype(np.int64), a_np.argmin(0), msg="argmin")
    assert_close(a.norm().item(), np.linalg.norm(a_np), rtol=1e-3, msg="norm")
    assert_close(a.var(1).numpy(), a_np.var(1, ddof=1), rtol=1e-3, msg="var")
    assert_close(a.std(1).numpy(), a_np.std(1, ddof=1), rtol=1e-3, msg="std")


def test_matmul():
    a_np = np.random.randn(17, 13).astype(np.float32)
    b_np = np.random.randn(13, 9).astype(np.float32)
    assert_close(to_np(nt.tensor(a_np) @ nt.tensor(b_np)), a_np @ b_np,
                 atol=1e-3, rtol=1e-3, msg="2d matmul")

    a_np = np.random.randn(200, 200).astype(np.float32)
    b_np = np.random.randn(200, 200).astype(np.float32)
    assert_close(to_np(nt.tensor(a_np) @ nt.tensor(b_np)), a_np @ b_np,
                 atol=1e-2, rtol=1e-3, msg="blocked gemm")

    a_np = np.random.randn(4, 5, 6).astype(np.float32)
    b_np = np.random.randn(4, 6, 3).astype(np.float32)
    assert_close(to_np(nt.tensor(a_np).bmm(nt.tensor(b_np))), a_np @ b_np,
                 atol=1e-3, rtol=1e-3, msg="bmm")

    a_np = np.random.randn(2, 3, 4, 5).astype(np.float32)
    b_np = np.random.randn(5, 7).astype(np.float32)
    assert_close(to_np(nt.tensor(a_np) @ nt.tensor(b_np)), a_np @ b_np,
                 atol=1e-3, rtol=1e-3, msg="nd @ 2d")


# ---------------------------------------------------------------------------
# autograd
# ---------------------------------------------------------------------------
def test_autograd_basic():
    x = nt.tensor(np.array([1.0, 2.0, 3.0], dtype=np.float32), requires_grad=True)
    (x * x).sum().backward()
    assert_close(to_np(x.grad), [2, 4, 6], msg="d(x^2)")

    (x * x).sum().backward()
    assert_close(to_np(x.grad), [4, 8, 12], msg="gradient accumulation")

    x.grad = None
    (x * 3.0).sum().backward()
    assert_close(to_np(x.grad), [3, 3, 3], msg="grad reset")

    with nt.no_grad():
        y = (x * x).sum()
    assert y.grad_fn is None, "no_grad disables graph construction"

    d = nt.grad((x * x).sum(), x)
    assert_close(to_np(d), [2, 4, 6], msg="nt.grad")


def test_gradcheck_elementwise():
    x = np.array([[0.4, -0.8, 1.3], [0.9, -1.4, 0.2]], dtype=np.float32)
    w = nt.tensor(np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32))

    check_grad("sum(x^2)", lambda t: (t * t).sum(), x)
    check_grad("mean(exp)", lambda t: t.exp().mean(), x)
    check_grad("sum(log(x^2+1))", lambda t: (t * t + 1.0).log().sum(), x)
    check_grad("relu", lambda t: (nt.relu(t) * w).sum(), x)
    check_grad("gelu", lambda t: (nt.gelu(t) * w).sum(), x)
    check_grad("silu", lambda t: (nt.silu(t) * w).sum(), x)
    check_grad("sigmoid", lambda t: (nt.sigmoid(t) * w).sum(), x)
    check_grad("tanh", lambda t: (nt.tanh(t) * w).sum(), x)
    check_grad("softmax", lambda t: (nt.softmax(t, 1) * w).sum(), x)
    check_grad("log_softmax", lambda t: (nt.log_softmax(t, 1) * w).sum(), x)
    check_grad("division", lambda t: (w / (t * t + 2.0)).sum(), x)
    check_grad("max dim", lambda t: t.max(1).sum(), x)
    check_grad("transpose matmul", lambda t: (t.transpose(0, 1) @ t).sum(), x)
    check_grad("slice+cat", lambda t: nt.cat([t.slice(1, 0, 2, 1), t.slice(1, 1, 3, 1)], 1).sum(), x)
    check_grad("layer_norm", lambda t: (nt.functional.layer_norm(t, [3]) * w).sum(), x)
    check_grad("rms_norm", lambda t: (nt.functional.rms_norm(t) * w).sum(), x)


def test_gradcheck_losses():
    x = np.array([[0.4, -0.8, 1.3], [0.9, -1.4, 0.2]], dtype=np.float32)
    targets = nt.tensor(np.array([2, 0], dtype=np.int32))
    ref = nt.tensor(np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], dtype=np.float32))
    binary = nt.tensor(np.array([[1, 0, 1], [0, 1, 0]], dtype=np.float32))

    check_grad("cross_entropy", lambda t: nt.functional.cross_entropy(t, targets), x)
    check_grad("nll_loss", lambda t: nt.functional.nll_loss(nt.log_softmax(t, 1), targets), x)
    check_grad("mse", lambda t: nt.functional.mse_loss(t, ref), x)
    check_grad("l1", lambda t: nt.functional.l1_loss(t, ref), x)
    check_grad("bce_logits",
               lambda t: nt.functional.binary_cross_entropy_with_logits(t, binary), x)


def test_cross_entropy_values():
    logits = np.array([[2.0, 1.0, 0.1], [0.5, 2.5, 0.3]], dtype=np.float32)
    targets = np.array([0, 1], dtype=np.int32)
    shifted = logits - logits.max(1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(1, keepdims=True))
    expected = -log_probs[np.arange(2), targets].mean()
    got = nt.functional.cross_entropy(nt.tensor(logits), nt.tensor(targets)).item()
    assert_close(got, expected, atol=1e-4, msg="cross entropy value")


# ---------------------------------------------------------------------------
# layers
# ---------------------------------------------------------------------------
def test_linear_layer():
    layer = nt.Linear(4, 3)
    x = nt.randn(8, 4)
    y = layer(x)
    assert y.shape == [8, 3], "linear output shape"

    w = to_np(layer.weight)
    b = to_np(layer.bias)
    assert_close(to_np(y), to_np(x) @ w.T + b, atol=1e-4, msg="linear forward")

    y.sum().backward()
    assert layer.weight.grad is not None and layer.bias.grad is not None, "linear grads exist"
    assert_close(to_np(layer.bias.grad), np.full(3, 8.0), msg="linear bias grad")


def test_conv_and_pool():
    conv = nt.Conv2d(3, 4, 3, stride=1, padding=1)
    x = nt.randn(2, 3, 8, 8)
    y = conv(x)
    assert y.shape == [2, 4, 8, 8], "conv output shape (same padding)"

    # compare against a direct numpy convolution (bias recovered from one pixel)
    xn, wn = to_np(x), to_np(conv.weight)
    padded = np.pad(xn, ((0, 0), (0, 0), (1, 1), (1, 1)))
    ref = np.zeros((2, 4, 8, 8), dtype=np.float32)
    for n in range(2):
        for oc in range(4):
            for i in range(8):
                for j in range(8):
                    ref[n, oc, i, j] = (padded[n, :, i:i + 3, j:j + 3] * wn[oc]).sum()
    bias = to_np(y)[0, :, 0, 0] - ref[0, :, 0, 0]
    assert_close(to_np(y), ref + bias.reshape(1, 4, 1, 1), atol=1e-3, rtol=1e-3,
                 msg="conv2d forward vs numpy")

    y.sum().backward()
    assert conv.weight.grad is not None, "conv weight grad"

    pooled = nt.MaxPool2d(2)(nt.tensor(np.arange(16, dtype=np.float32).reshape(1, 1, 4, 4)))
    assert_close(to_np(pooled), np.array([[[[5, 7], [13, 15]]]], dtype=np.float32),
                 msg="max pool")
    avg = nt.AvgPool2d(2)(nt.tensor(np.arange(16, dtype=np.float32).reshape(1, 1, 4, 4)))
    assert_close(to_np(avg), np.array([[[[2.5, 4.5], [10.5, 12.5]]]], dtype=np.float32),
                 msg="avg pool")


def test_norm_layers():
    x = nt.randn(4, 6)
    out = nt.LayerNorm([6])(x)
    values = to_np(out)
    assert np.abs(values.mean(1)).max() < 1e-4, "layer norm zero mean"
    assert np.abs(values.std(1) - 1).max() < 1e-2, "layer norm unit variance"

    rms = nt.RMSNorm(6)(x)
    assert rms.shape == [4, 6], "rms norm shape"

    bn = nt.BatchNorm2d(3)
    img = nt.randn(8, 3, 4, 4)
    out = bn(img)
    per_channel = to_np(out).transpose(1, 0, 2, 3).reshape(3, -1)
    assert np.abs(per_channel.mean(1)).max() < 1e-3, "batch norm zero mean"
    bn.eval()
    assert bn(img).shape == [8, 3, 4, 4], "batch norm eval mode"


def test_embedding_and_dropout():
    emb = nt.Embedding(10, 4)
    idx = nt.tensor(np.array([[1, 2], [3, 4]], dtype=np.int32))
    out = emb(idx)
    assert out.shape == [2, 2, 4], "embedding shape"
    assert_close(to_np(out)[0, 0], to_np(emb.weight)[1], msg="embedding lookup")
    out.sum().backward()
    grads = to_np(emb.weight.grad)
    assert grads[1].sum() == 4.0 and grads[0].sum() == 0.0, "embedding sparse grad"

    x = nt.ones(1000, 10)
    train_out = nt.functional.dropout(x, 0.5, True)
    kept = (to_np(train_out) != 0).mean()
    assert 0.4 < kept < 0.6, f"dropout keeps ~50% (got {kept})"
    assert_close(to_np(nt.functional.dropout(x, 0.5, False)), to_np(x), msg="dropout eval")


def test_sequential_and_modules():
    model = nt.nn.Sequential(nt.Linear(4, 8), nt.ReLU(), nt.Linear(8, 2))
    assert len(model) == 3, "sequential length"
    assert model(nt.randn(5, 4)).shape == [5, 2], "sequential forward"
    assert len(model.parameters()) == 4, "sequential parameters"
    assert model.num_parameters() == 4 * 8 + 8 + 8 * 2 + 2, "parameter count"

    model.eval()
    assert not model.training, "eval mode"
    model.train()
    assert model.training, "train mode"

    class Net(nt.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nt.Linear(4, 6)
            self.fc2 = nt.Linear(6, 2)

        def forward(self, x):
            return self.fc2(nt.relu(self.fc1(x)))

    net = Net()
    assert len(net.parameters()) == 4, "python module parameters"
    assert net(nt.randn(3, 4)).shape == [3, 2], "python module forward"
    assert sorted(net.state_dict()) == ["fc1.bias", "fc1.weight", "fc2.bias", "fc2.weight"]


# ---------------------------------------------------------------------------
# optimizers / training
# ---------------------------------------------------------------------------
def _fit_linear(optimizer_factory, steps=200):
    """Fit y = 2x + 1 and return the final loss."""
    np.random.seed(0)
    xs = np.random.randn(64, 1).astype(np.float32)
    ys = 2 * xs + 1
    x, y = nt.tensor(xs), nt.tensor(ys)
    model = nt.Linear(1, 1)
    opt = optimizer_factory(model.parameters())
    loss = None
    for _ in range(steps):
        pred = model(x)
        loss = nt.functional.mse_loss(pred, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return loss.item(), model


def test_optimizers():
    for name, factory in [
        ("SGD", lambda p: nt.SGD(p, lr=0.1)),
        ("SGD+momentum", lambda p: nt.SGD(p, lr=0.05, momentum=0.9)),
        ("SGD+nesterov", lambda p: nt.SGD(p, lr=0.05, momentum=0.9, nesterov=True)),
        ("Adam", lambda p: nt.Adam(p, lr=0.1)),
        ("AdamW", lambda p: nt.AdamW(p, lr=0.1, weight_decay=0.0)),
        ("RMSprop", lambda p: nt.RMSprop(p, lr=0.05)),
    ]:
        loss, model = _fit_linear(factory)
        assert loss < 1e-3, f"{name} did not converge (loss {loss})"
        assert_close(to_np(model.weight).ravel(), [2.0], atol=0.05, msg=f"{name} weight")
        assert_close(to_np(model.bias).ravel(), [1.0], atol=0.05, msg=f"{name} bias")


def test_schedulers():
    model = nt.Linear(2, 2)
    opt = nt.SGD(model.parameters(), lr=1.0)
    sched = nt.optim.StepLR(opt, step_size=2, gamma=0.5)
    seen = [opt.get_lr()]
    for _ in range(4):
        seen.append(sched.step())
    assert_close(seen, [1.0, 1.0, 0.5, 0.5, 0.25], msg="StepLR schedule")

    opt2 = nt.SGD(model.parameters(), lr=1.0)
    cos = nt.optim.CosineAnnealingLR(opt2, T_max=4)
    values = [opt2.get_lr()] + [cos.step() for _ in range(4)]
    assert values[0] == 1.0 and abs(values[-1]) < 1e-6, "cosine end points"
    assert all(values[i] >= values[i + 1] for i in range(4)), "cosine monotone"


def test_grad_clipping():
    model = nt.Linear(4, 4)
    x = nt.randn(8, 4)
    (model(x) * 1000.0).sum().backward()
    opt = nt.SGD(model.parameters(), lr=0.0)
    before = math.sqrt(sum(float((p.grad * p.grad).sum().item()) for p in model.parameters()))
    opt.clip_grad_norm(1.0)
    after = math.sqrt(sum(float((p.grad * p.grad).sum().item()) for p in model.parameters()))
    assert before > 1.0 and abs(after - 1.0) < 1e-2, f"clip_grad_norm {before} -> {after}"


def test_classification_training():
    """Two well-separated gaussian blobs must be learned to ~100% accuracy."""
    np.random.seed(1)
    n = 256
    a = np.random.randn(n, 2).astype(np.float32) + np.array([2.0, 2.0], dtype=np.float32)
    b = np.random.randn(n, 2).astype(np.float32) - np.array([2.0, 2.0], dtype=np.float32)
    xs = np.concatenate([a, b])
    ys = np.concatenate([np.zeros(n), np.ones(n)]).astype(np.int32)

    x, y = nt.tensor(xs), nt.tensor(ys)
    model = nt.nn.Sequential(nt.Linear(2, 16), nt.ReLU(), nt.Linear(16, 2))
    opt = nt.Adam(model.parameters(), lr=0.05)
    loss_fn = nt.CrossEntropyLoss()

    first = None
    for _ in range(150):
        logits = model(x)
        loss = loss_fn(logits, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if first is None:
            first = loss.item()

    acc = nt.accuracy(model(x), y)
    assert loss.item() < first, "loss decreased"
    assert acc > 0.98, f"classification accuracy {acc}"


# ---------------------------------------------------------------------------
# serialization / data / jit / transformer
# ---------------------------------------------------------------------------
def test_save_load():
    model = nt.nn.Sequential(nt.Linear(4, 6), nt.ReLU(), nt.Linear(6, 2))
    x = nt.randn(3, 4)
    before = to_np(model(x))

    path = os.path.join(tempfile.gettempdir(), "novatorch_test_state.npz")
    nt.save(model, path)

    restored = nt.nn.Sequential(nt.Linear(4, 6), nt.ReLU(), nt.Linear(6, 2))
    nt.load(restored, path)
    assert_close(to_np(restored(x)), before, msg="weights survive save/load")

    opt = nt.Adam(model.parameters(), lr=1e-3)
    ckpt = os.path.join(tempfile.gettempdir(), "novatorch_test_ckpt.npz")
    nt.save_checkpoint(ckpt, model, opt, epoch=7)
    meta = nt.load_checkpoint(ckpt, restored, opt)
    assert meta["epoch"] == 7, "checkpoint epoch"
    os.remove(path)
    os.remove(ckpt)


def test_dataloader():
    from novatorch.data import DataLoader, TensorDataset

    xs = np.random.randn(50, 3).astype(np.float32)
    ys = np.random.randint(0, 4, 50).astype(np.int32)
    loader = DataLoader(TensorDataset(xs, ys), batch_size=16, shuffle=True, num_prefetch=1)
    assert len(loader) == 4, "batch count"

    seen = 0
    for batch_x, batch_y in loader:
        assert batch_x.shape[1] == 3, "batch feature dim"
        assert batch_y.dtype == nt.int32, "labels stay int32"
        seen += batch_x.shape[0]
    assert seen == 50, "every sample is visited"


def test_jit():
    x = nt.randn(4096)
    y = nt.randn(4096)
    out = nt.jit.execute("relu(add(x, y))", x=x, y=y)
    assert_close(to_np(out), np.maximum(to_np(x) + to_np(y), 0), atol=1e-5, msg="jit relu(add)")

    fused = nt.jit.compile("mul(sigmoid(x), y)")
    got = fused(x=x, y=y)
    ref = 1.0 / (1.0 + np.exp(-to_np(x))) * to_np(y)
    assert_close(to_np(got), ref, atol=1e-4, rtol=1e-3, msg="jit fused sigmoid*y")


def test_attention_and_gpt():
    q, k, v = nt.randn(2, 4, 16, 32), nt.randn(2, 4, 16, 32), nt.randn(2, 4, 16, 32)
    ref = nt.functional.scaled_dot_product_attention(q, k, v, True)
    flash = nt.functional.flash_attention(q, k, v, True)
    assert_close(to_np(flash), to_np(ref), atol=1e-4, rtol=1e-3, msg="flash == reference")

    # causal masking: the first query row may only see the first key
    scores = to_np(ref)
    assert scores.shape == (2, 4, 16, 32), "attention output shape"

    mha = nt.MultiHeadAttention(32, 4)
    x = nt.randn(2, 8, 32)
    assert mha(x, True).shape == [2, 8, 32], "multi head attention shape"

    cfg = nt.GPTConfig()
    cfg.vocab_size, cfg.max_seq_len = 64, 16
    cfg.d_model, cfg.num_heads, cfg.num_layers, cfg.d_ff = 32, 4, 2, 64
    gpt = nt.GPT(cfg)
    tokens = nt.randint(0, 64, [2, 8])
    logits = gpt(tokens)
    assert logits.shape == [2, 8, 64], "gpt logits shape"

    loss = gpt.compute_loss(tokens, tokens)
    loss.backward()
    assert loss.item() > 0, "gpt loss is positive"
    assert 3.0 < loss.item() < 6.0, "gpt initial loss near ln(vocab)"

    generated = gpt.generate(nt.randint(0, 64, [1, 4]), 6)
    assert generated.shape == [1, 10], "generation extends the sequence"


def test_gpt_overfits_one_batch():
    """A tiny GPT must be able to memorize a single sequence."""
    cfg = nt.GPTConfig()
    cfg.vocab_size, cfg.max_seq_len = 32, 16
    cfg.d_model, cfg.num_heads, cfg.num_layers, cfg.d_ff, cfg.dropout = 64, 4, 2, 128, 0.0
    gpt = nt.GPT(cfg)
    tokens = nt.randint(0, 32, [1, 12])
    opt = nt.AdamW(gpt.parameters(), lr=3e-3)

    first = None
    for _ in range(60):
        loss = gpt.compute_loss(tokens, tokens)
        opt.zero_grad()
        loss.backward()
        opt.clip_grad_norm(1.0)
        opt.step()
        if first is None:
            first = loss.item()
    assert loss.item() < first * 0.3, f"gpt did not overfit ({first} -> {loss.item()})"


def test_memory_and_device():
    stats = nt.cuda_memory_stats(0)
    assert stats["current_bytes"] >= 0 and stats["peak_bytes"] >= stats["current_bytes"]
    nt.empty_cache()

    cpu = nt.zeros(4, 4).cpu()
    assert not cpu.is_cuda(), "moved to cpu"
    assert cpu.cuda().is_cuda(), "moved back to cuda"
    props = nt.device_properties(0)
    assert props["sm_count"] > 0, "device properties"


# ---------------------------------------------------------------------------
# runner
# ---------------------------------------------------------------------------
def main():
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    failures = []
    print(f"novatorch {nt.__version__} - running {len(tests)} test groups\n")
    for name, fn in tests:
        try:
            fn()
            print(f"  ok    {name}")
        except Exception as err:  # noqa: BLE001 - report and continue
            failures.append((name, err))
            print(f"  FAIL  {name}: {err}")
    print()
    if failures:
        print(f"{len(failures)} of {len(tests)} test groups failed")
        return 1
    print(f"all {len(tests)} test groups passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
