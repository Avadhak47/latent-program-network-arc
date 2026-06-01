"""Smoke + correctness tests.

Run with ``pytest -q`` or directly with ``python tests/test_smoke.py``.
The PyTorch tests are skipped automatically if torch is not installed.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# --------------------------------------------------------------------------- #
# NumPy autograd: finite-difference gradient checks
# --------------------------------------------------------------------------- #
def _numgrad(f, x, eps=1e-6):
    g = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    while not it.finished:
        i = it.multi_index
        o = x[i]
        x[i] = o + eps; a = f()
        x[i] = o - eps; b = f()
        x[i] = o
        g[i] = (a - b) / (2 * eps)
        it.iternext()
    return g


def test_autograd_matmul_gelu():
    from numpy_lpn.autograd import Tensor
    rng = np.random.default_rng(0)
    A = Tensor(rng.standard_normal((4, 5)), True)
    B = Tensor(rng.standard_normal((5, 3)), True)
    W = rng.standard_normal((4, 3))
    A.grad = None; B.grad = None
    out = ((A @ B).gelu() * Tensor(W)).sum()
    out.backward()
    ng = _numgrad(lambda: float(np.sum(_gelu(A.data @ B.data) * W)), A.data)
    rel = np.abs(ng - A.grad).max() / (np.abs(ng).max() + 1e-8)
    assert rel < 1e-4, rel


def _gelu(x):
    import numpy as _np
    c = _np.sqrt(2 / _np.pi)
    return 0.5 * x * (1 + _np.tanh(c * (x + 0.044715 * x ** 3)))


def test_autograd_cross_entropy():
    from numpy_lpn.autograd import Tensor, softmax_cross_entropy
    rng = np.random.default_rng(1)
    L = Tensor(rng.standard_normal((6, 5)), True)
    tgt = np.array([0, 1, 2, 3, 4, 0])
    L.grad = None
    softmax_cross_entropy(L, tgt).backward()
    ng = _numgrad(lambda: float(softmax_cross_entropy(Tensor(L.data), tgt).data), L.data)
    rel = np.abs(ng - L.grad).max() / (np.abs(ng).max() + 1e-8)
    assert rel < 1e-4, rel


# --------------------------------------------------------------------------- #
# NumPy LPN: shapes, training reduces loss, search reduces demo loss
# --------------------------------------------------------------------------- #
def test_numpy_forward_shapes():
    from numpy_lpn.model import LPN
    from numpy_lpn.grids import to_canvas, VOCAB
    m = LPN(maxg=8, d=16, latent=8, n_enc=1, n_dec=1, seed=0)
    g = np.array([[1, 2], [3, 0]])
    xt, _, _ = to_canvas(g, 8)
    yt, _, _ = to_canvas(g, 8)
    mu = m.encode(xt, yt)
    assert mu.data.shape == (1, 8)
    cl, hl, wl = m.decode(xt, mu)
    assert cl.data.shape == (64, VOCAB)
    assert hl.data.shape == (1, 8) and wl.data.shape == (1, 8)


def test_numpy_search_reduces_demo_loss():
    from numpy_lpn.model import LPN
    from numpy_lpn import synth
    m = LPN(maxg=12, d=16, latent=8, n_enc=1, n_dec=1, seed=2)
    task = synth.sample_task(np.random.default_rng(3), 12, 3)
    mus = m.task_latents(task["train"])
    z0 = mus.mean(0, keepdims=True)
    before = m._demo_loss_value(z0, task["train"])
    _, after = m.search_latent(task["train"], z0, steps=25, lr=0.2)
    assert after <= before + 1e-6


def test_numpy_train_step_runs():
    from numpy_lpn.model import LPN, Adam
    from numpy_lpn.train_demo import train_step
    m = LPN(maxg=12, d=16, latent=8, n_enc=1, n_dec=1, seed=0)
    opt = Adam(m.params(), lr=2e-3)
    rng = np.random.default_rng(0)
    losses = [train_step(m, opt, rng, 4, 0.1, 1e-3) for _ in range(20)]
    assert np.mean(losses[-5:]) < np.mean(losses[:5])  # learning happens


# --------------------------------------------------------------------------- #
# PyTorch LPN (skipped if torch unavailable)
# --------------------------------------------------------------------------- #
def _has_torch():
    try:
        import torch  # noqa
        return True
    except Exception:
        return False


def test_pytorch_smoke():
    if not _has_torch():
        print("torch not installed -> skipping pytorch smoke test")
        return
    import torch
    from lpn.model import LPN, LPNConfig
    from lpn.data import encode_task
    from lpn import synth, search as search_mod

    cfg = LPNConfig(maxg=12, d_model=32, latent=16, n_enc=1, n_dec=1,
                    n_heads=4, d_ff=64)
    model = LPN(cfg)
    task = synth.sample_task(np.random.default_rng(0), 12, 3)
    enc = encode_task(task, cfg.maxg, cfg.pad_weight)

    loss = model.task_loss(enc)
    assert loss.requires_grad
    loss.backward()                      # gradients flow

    # demo loss differentiable wrt z; search reduces it
    z0 = model.task_latents(enc).mean(0, keepdim=True)
    before = model.demo_loss(enc, z0).item()
    zb, _ = search_mod.search_latent(model, enc, z0, steps=15, lr=0.1)
    after = model.demo_loss(enc, zb).item()
    assert after <= before + 1e-5

    grids = search_mod.solve(model, enc, [task["test"][0][0]], search_steps=8, restarts=2)
    pred = grids[0][0]
    assert pred.ndim == 2
    print("pytorch smoke OK")


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("PASS", fn.__name__)
    print("all tests passed")
