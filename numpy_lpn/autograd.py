"""A tiny reverse-mode autograd engine built on NumPy.

This exists so the *dependency-free* demo of the Latent Program Network can be
trained on a CPU with nothing but NumPy installed.  It supports exactly the
operations the LPN needs (dense layers, layer-norm, GELU/tanh, embedding
lookup, fused softmax cross-entropy, concatenation, pooling) and nothing more.

The design mirrors Karpathy's micrograd but operates on ``np.ndarray`` values
instead of scalars, and every primitive's backward pass is gradient-checked in
``tests/`` so the demo's reported numbers can be trusted.
"""
from __future__ import annotations

import numpy as np


def _unbroadcast(grad: np.ndarray, shape: tuple) -> np.ndarray:
    """Sum ``grad`` so its shape matches ``shape`` (reverse of broadcasting)."""
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for axis, dim in enumerate(shape):
        if dim == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad.reshape(shape)


class Tensor:
    """A node in the autograd graph wrapping an ``np.ndarray``."""

    __slots__ = ("data", "grad", "requires_grad", "_backward", "_parents")

    def __init__(self, data, requires_grad: bool = False):
        self.data = np.asarray(data, dtype=np.float64)
        self.requires_grad = requires_grad
        self.grad = None
        self._backward = lambda: None
        self._parents: tuple = ()

    # -- construction helpers -------------------------------------------------
    @property
    def shape(self):
        return self.data.shape

    def __repr__(self):
        return f"Tensor(shape={self.data.shape}, requires_grad={self.requires_grad})"

    def _child(self, data, parents, backward):
        out = Tensor(data, requires_grad=any(p.requires_grad for p in parents))
        if out.requires_grad:
            out._parents = parents
            out._backward = backward
        return out

    def _accumulate(self, g):
        self.grad = g if self.grad is None else self.grad + g

    # -- elementwise ----------------------------------------------------------
    def __add__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        out_data = self.data + other.data

        def _backward():
            if self.requires_grad:
                self._accumulate(_unbroadcast(out.grad, self.data.shape))
            if other.requires_grad:
                other._accumulate(_unbroadcast(out.grad, other.data.shape))

        out = self._child(out_data, (self, other), _backward)
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        out_data = self.data * other.data

        def _backward():
            if self.requires_grad:
                self._accumulate(_unbroadcast(out.grad * other.data, self.data.shape))
            if other.requires_grad:
                other._accumulate(_unbroadcast(out.grad * self.data, other.data.shape))

        out = self._child(out_data, (self, other), _backward)
        return out

    def __pow__(self, p: float):
        out_data = self.data ** p

        def _backward():
            if self.requires_grad:
                self._accumulate(out.grad * (p * self.data ** (p - 1)))

        out = self._child(out_data, (self,), _backward)
        return out

    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        return self + (-other)

    def __truediv__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        return self * (other ** -1.0)

    __radd__ = __add__
    __rmul__ = __mul__

    # -- linear algebra -------------------------------------------------------
    def matmul(self, other: "Tensor"):
        out_data = self.data @ other.data

        def _backward():
            if self.requires_grad:
                self._accumulate(out.grad @ other.data.T)
            if other.requires_grad:
                other._accumulate(self.data.T @ out.grad)

        out = self._child(out_data, (self, other), _backward)
        return out

    def __matmul__(self, other):
        return self.matmul(other)

    def transpose(self):
        out_data = self.data.T

        def _backward():
            if self.requires_grad:
                self._accumulate(out.grad.T)

        out = self._child(out_data, (self,), _backward)
        return out

    @property
    def T(self):
        return self.transpose()

    # -- reductions -----------------------------------------------------------
    def sum(self, axis=None, keepdims=False):
        out_data = self.data.sum(axis=axis, keepdims=keepdims)

        def _backward():
            if self.requires_grad:
                g = out.grad
                if axis is not None and not keepdims:
                    g = np.expand_dims(g, axis)
                self._accumulate(np.broadcast_to(g, self.data.shape).copy())

        out = self._child(out_data, (self,), _backward)
        return out

    def mean(self, axis=None, keepdims=False):
        if axis is None:
            n = self.data.size
        else:
            n = self.data.shape[axis]
        return self.sum(axis=axis, keepdims=keepdims) * (1.0 / n)

    # -- nonlinearities -------------------------------------------------------
    def relu(self):
        out_data = np.maximum(self.data, 0.0)

        def _backward():
            if self.requires_grad:
                self._accumulate(out.grad * (self.data > 0))

        out = self._child(out_data, (self,), _backward)
        return out

    def tanh(self):
        t = np.tanh(self.data)

        def _backward():
            if self.requires_grad:
                self._accumulate(out.grad * (1 - t * t))

        out = self._child(t, (self,), _backward)
        return out

    def gelu(self):
        # tanh approximation of GELU
        c = np.sqrt(2.0 / np.pi)
        x = self.data
        inner = c * (x + 0.044715 * x ** 3)
        t = np.tanh(inner)
        out_data = 0.5 * x * (1.0 + t)

        def _backward():
            if self.requires_grad:
                dinner = c * (1.0 + 3 * 0.044715 * x ** 2)
                dt = (1 - t * t) * dinner
                grad = 0.5 * (1.0 + t) + 0.5 * x * dt
                self._accumulate(out.grad * grad)

        out = self._child(out_data, (self,), _backward)
        return out

    # -- backward -------------------------------------------------------------
    def backward(self):
        topo, seen = [], set()

        def build(node):
            if id(node) in seen:
                return
            seen.add(id(node))
            for p in node._parents:
                build(p)
            topo.append(node)

        build(self)
        self.grad = np.ones_like(self.data)
        for node in reversed(topo):
            node._backward()


# -- functional helpers (some are fused primitives for stability) ------------

def cat2(a: Tensor, b: Tensor) -> Tensor:
    """Concatenate two ``(N, d)`` tensors along the feature axis."""
    out_data = np.concatenate([a.data, b.data], axis=1)
    da = a.data.shape[1]

    def _backward():
        if a.requires_grad:
            a._accumulate(out.grad[:, :da])
        if b.requires_grad:
            b._accumulate(out.grad[:, da:])

    out = a._child(out_data, (a, b), _backward)
    return out


def embedding(table: Tensor, idx: np.ndarray) -> Tensor:
    """Gather rows ``table[idx]``; ``idx`` is an integer array of shape ``(N,)``."""
    idx = np.asarray(idx, dtype=np.int64)
    out_data = table.data[idx]

    def _backward():
        if table.requires_grad:
            g = np.zeros_like(table.data)
            np.add.at(g, idx, out.grad)
            table._accumulate(g)

    out = table._child(out_data, (table,), _backward)
    return out


def layer_norm(x: Tensor, gamma: Tensor, beta: Tensor, eps: float = 1e-5) -> Tensor:
    """Layer norm over the last axis with learned scale/shift (fused)."""
    data = x.data
    mu = data.mean(axis=-1, keepdims=True)
    xc = data - mu
    var = (xc ** 2).mean(axis=-1, keepdims=True)
    inv = 1.0 / np.sqrt(var + eps)
    norm = xc * inv
    out_data = norm * gamma.data + beta.data
    D = data.shape[-1]

    def _backward():
        g = out.grad
        if gamma.requires_grad:
            gamma._accumulate(_unbroadcast(g * norm, gamma.data.shape))
        if beta.requires_grad:
            beta._accumulate(_unbroadcast(g, beta.data.shape))
        if x.requires_grad:
            gn = g * gamma.data
            dx = inv * (gn - gn.mean(axis=-1, keepdims=True)
                        - norm * (gn * norm).mean(axis=-1, keepdims=True))
            x._accumulate(dx)

    out = x._child(out_data, (x, gamma, beta), _backward)
    return out


def softmax_cross_entropy(logits: Tensor, target: np.ndarray, weight=None) -> Tensor:
    """Mean softmax cross-entropy over ``N`` rows.

    ``logits`` is ``(N, K)``, ``target`` an int array ``(N,)``.  ``weight`` is an
    optional per-row ``(N,)`` weight (used to mask padding cells).  Implemented as
    a single fused primitive for numerical stability.
    """
    z = logits.data
    z = z - z.max(axis=1, keepdims=True)
    exp = np.exp(z)
    sm = exp / exp.sum(axis=1, keepdims=True)
    n = z.shape[0]
    if weight is None:
        weight = np.ones(n)
    weight = np.asarray(weight, dtype=np.float64)
    wsum = weight.sum() + 1e-8
    logp = np.log(sm[np.arange(n), target] + 1e-12)
    loss_val = -(weight * logp).sum() / wsum

    def _backward():
        if logits.requires_grad:
            d = sm.copy()
            d[np.arange(n), target] -= 1.0
            d *= (weight / wsum)[:, None]
            logits._accumulate(out.grad * d)

    out = logits._child(loss_val, (logits,), _backward)
    return out


def softmax(x: Tensor) -> Tensor:
    """Row-wise softmax over the last axis (graph op, used by attention)."""
    z = x.data - x.data.max(axis=-1, keepdims=True)
    e = np.exp(z)
    sm = e / e.sum(axis=-1, keepdims=True)

    def _backward():
        if x.requires_grad:
            g = out.grad
            dot = (g * sm).sum(axis=-1, keepdims=True)
            x._accumulate(sm * (g - dot))

    out = x._child(sm, (x,), _backward)
    return out


def attention(q: Tensor, k: Tensor, v: Tensor, scale: float) -> Tensor:
    """Single-head scaled dot-product attention.

    ``q`` is ``(Nq, d)``, ``k``/``v`` are ``(Nk, d)``.  Returns ``(Nq, d)``.
    """
    scores = (q @ k.T) * scale            # (Nq, Nk)
    attn = softmax(scores)
    return attn @ v


def softmax_np(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)
