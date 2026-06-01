"""The Latent Program Network (LPN), implemented with the tiny NumPy autograd.

Architecture (a small "world model" over ARC grids):

    encoder   E(X, Y) -> z      infers a *latent program* (the rule) from one
                                demonstration pair via self-attention.
    decoder   D(X, z) -> Y_hat  *executes* the latent program on an input grid
                                using cross-attention from output positions to
                                input cells, plus a head that predicts the
                                output grid's height and width.

Training uses **leave-one-out rule inference**: infer z from demo pair i, then
reconstruct a *different* demo pair j of the same task.  This forces z to encode
the transferable rule rather than a memorised output.  At test time we *search*
the latent space (gradient ascent on demonstration likelihood) before decoding
the held-out input -- this is the defining feature of the LPN approach.
"""
from __future__ import annotations

import numpy as np

from . import autograd as ag
from .autograd import Tensor, embedding, layer_norm, softmax_cross_entropy, cat2, attention
from .grids import VOCAB, PAD, to_canvas, from_canvas, position_index


def _xavier(rng, shape, gain=1.0):
    fan_in = shape[0]
    fan_out = shape[-1]
    s = gain * np.sqrt(2.0 / (fan_in + fan_out))
    return rng.standard_normal(shape) * s


class LPN:
    def __init__(self, maxg=16, d=32, latent=24, n_enc=2, n_dec=2, ff=64,
                 shape_weight=0.5, pad_weight=0.1, seed=0):
        self.maxg = maxg
        self.d = d
        self.latent = latent
        self.n_enc = n_enc
        self.n_dec = n_dec
        self.ff = ff
        self.shape_weight = shape_weight
        self.pad_weight = pad_weight   # down-weight "outside the grid" cells in the loss
        self.scale = 1.0 / np.sqrt(d)
        self.cells = maxg * maxg
        rng = np.random.default_rng(seed)
        self.P = {}
        self._rows, self._cols = position_index(maxg)

        def P(name, data):
            self.P[name] = Tensor(data, requires_grad=True)

        # embeddings
        P("color", _xavier(rng, (VOCAB, d)))
        P("row", _xavier(rng, (maxg, d)))
        P("col", _xavier(rng, (maxg, d)))
        # encoder combine
        P("enc_comb_W", _xavier(rng, (2 * d, d)))
        P("enc_comb_b", np.zeros(d))
        # encoder self-attention blocks
        for i in range(n_enc):
            self._attn_params(rng, f"enc{i}")
            self._mlp_params(rng, f"enc{i}")
        # pooled -> latent
        P("mu_W", _xavier(rng, (d, latent)))
        P("mu_b", np.zeros(latent))
        # decoder z projection
        P("zin_W", _xavier(rng, (latent, d)))
        P("zin_b", np.zeros(d))
        # decoder cross-attention blocks
        for i in range(n_dec):
            self._cross_params(rng, f"dec{i}")
            self._mlp_params(rng, f"dec{i}")
            P(f"dec{i}_zf_W", _xavier(rng, (latent, d)))
            P(f"dec{i}_zf_b", np.zeros(d))
        # same-position "copy" path: gives every output cell direct access to
        # the input cell beneath it (identity / recolour / edits become easy;
        # the attention path handles non-local rules like reflect / tile).
        P("copy_W", _xavier(rng, (d, d)))
        # output cell head
        P("out_ln_g", np.ones(d)); P("out_ln_b", np.zeros(d))
        P("out_W", _xavier(rng, (d, VOCAB))); P("out_b", np.zeros(VOCAB))
        # shape head
        P("sh_W", _xavier(rng, (2 * d, ff))); P("sh_b", np.zeros(ff))
        P("sh_h_W", _xavier(rng, (ff, maxg))); P("sh_h_b", np.zeros(maxg))
        P("sh_w_W", _xavier(rng, (ff, maxg))); P("sh_w_b", np.zeros(maxg))

    # -- parameter group helpers ---------------------------------------------
    def _attn_params(self, rng, pre):
        d = self.d
        for nm in ("q", "k", "v", "o"):
            self.P[f"{pre}_{nm}_W"] = Tensor(_xavier(rng, (d, d)), True)
        self.P[f"{pre}_ln1_g"] = Tensor(np.ones(d), True)
        self.P[f"{pre}_ln1_b"] = Tensor(np.zeros(d), True)

    def _cross_params(self, rng, pre):
        d = self.d
        for nm in ("q", "k", "v", "o"):
            self.P[f"{pre}_{nm}_W"] = Tensor(_xavier(rng, (d, d)), True)
        self.P[f"{pre}_ln1_g"] = Tensor(np.ones(d), True)
        self.P[f"{pre}_ln1_b"] = Tensor(np.zeros(d), True)

    def _mlp_params(self, rng, pre):
        d, ff = self.d, self.ff
        self.P[f"{pre}_fc1_W"] = Tensor(_xavier(rng, (d, ff)), True)
        self.P[f"{pre}_fc1_b"] = Tensor(np.zeros(ff), True)
        self.P[f"{pre}_fc2_W"] = Tensor(_xavier(rng, (ff, d)), True)
        self.P[f"{pre}_fc2_b"] = Tensor(np.zeros(d), True)
        self.P[f"{pre}_ln2_g"] = Tensor(np.ones(d), True)
        self.P[f"{pre}_ln2_b"] = Tensor(np.zeros(d), True)

    # -- building blocks ------------------------------------------------------
    def _pos(self):
        return embedding(self.P["row"], self._rows) + embedding(self.P["col"], self._cols)

    def _input_features(self, xtok):
        return embedding(self.P["color"], xtok) + self._pos()

    def _dense(self, x, pre):
        return x @ self.P[f"{pre}_W"] + self.P[f"{pre}_b"]

    def _mlp(self, x, pre):
        h = layer_norm(x, self.P[f"{pre}_ln2_g"], self.P[f"{pre}_ln2_b"])
        h = (h @ self.P[f"{pre}_fc1_W"] + self.P[f"{pre}_fc1_b"]).relu()
        h = h @ self.P[f"{pre}_fc2_W"] + self.P[f"{pre}_fc2_b"]
        return x + h

    def _self_attn(self, x, pre):
        h = layer_norm(x, self.P[f"{pre}_ln1_g"], self.P[f"{pre}_ln1_b"])
        q = h @ self.P[f"{pre}_q_W"]
        k = h @ self.P[f"{pre}_k_W"]
        v = h @ self.P[f"{pre}_v_W"]
        a = attention(q, k, v, self.scale) @ self.P[f"{pre}_o_W"]
        return x + a

    def _cross_attn(self, q_in, mem, pre):
        h = layer_norm(q_in, self.P[f"{pre}_ln1_g"], self.P[f"{pre}_ln1_b"])
        q = h @ self.P[f"{pre}_q_W"]
        k = mem @ self.P[f"{pre}_k_W"]
        v = mem @ self.P[f"{pre}_v_W"]
        a = attention(q, k, v, self.scale) @ self.P[f"{pre}_o_W"]
        return q_in + a

    # -- encoder / decoder ----------------------------------------------------
    def _masked_mean(self, c, mask):
        """Weighted mean of token features ``c`` over a boolean/float ``mask``."""
        w = np.asarray(mask, dtype=np.float64).reshape(-1, 1)
        w = w / (w.sum() + 1e-8)
        return (c * Tensor(w)).sum(axis=0, keepdims=True)

    def encode(self, xtok, ytok):
        xf = self._input_features(xtok)
        yf = embedding(self.P["color"], ytok) + self._pos()
        c = (cat2(xf, yf) @ self.P["enc_comb_W"] + self.P["enc_comb_b"]).gelu()
        for i in range(self.n_enc):
            c = self._self_attn(c, f"enc{i}")
            c = self._mlp(c, f"enc{i}")
        # pool over cells that are "active" in either the input or output grid,
        # so the latent reflects the rule and not the (dominant) PAD background.
        active = (np.asarray(xtok) != PAD) | (np.asarray(ytok) != PAD)
        if not active.any():
            active = np.ones_like(active)
        g = self._masked_mean(c, active)              # (1, d)
        mu = g @ self.P["mu_W"] + self.P["mu_b"]      # (1, latent)
        return mu

    def decode(self, xtok, z):
        mem = self._input_features(xtok)
        zproj = (z @ self.P["zin_W"] + self.P["zin_b"]).gelu()    # (1, d)
        q = self._pos() + zproj
        for i in range(self.n_dec):
            q = self._cross_attn(q, mem, f"dec{i}")
            zf = z @ self.P[f"dec{i}_zf_W"] + self.P[f"dec{i}_zf_b"]
            q = q + zf
            q = self._mlp(q, f"dec{i}")
        q = q + mem @ self.P["copy_W"]            # same-position copy connection
        qn = layer_norm(q, self.P["out_ln_g"], self.P["out_ln_b"])
        cell_logits = qn @ self.P["out_W"] + self.P["out_b"]      # (cells, VOCAB)
        # shape head pools over the input's active cells (its extent informs the
        # output extent) concatenated with the latent program.
        active_in = (np.asarray(xtok) != PAD)
        if not active_in.any():
            active_in = np.ones_like(active_in)
        pooled = self._masked_mean(q, active_in)
        s = (cat2(pooled, zproj) @ self.P["sh_W"] + self.P["sh_b"]).gelu()
        h_logits = s @ self.P["sh_h_W"] + self.P["sh_h_b"]        # (1, maxg)
        w_logits = s @ self.P["sh_w_W"] + self.P["sh_w_b"]
        return cell_logits, h_logits, w_logits

    # -- losses ---------------------------------------------------------------
    def _cell_weight(self, H, W):
        """1.0 inside the target output grid, ``pad_weight`` outside it."""
        m = np.full((self.maxg, self.maxg), self.pad_weight)
        m[:H, :W] = 1.0
        return m.reshape(-1)

    def loss_pair(self, xtok, ytok_target, H, W, z):
        cl, hl, wl = self.decode(xtok, z)
        loss = softmax_cross_entropy(cl, ytok_target, self._cell_weight(H, W))
        loss = loss + softmax_cross_entropy(hl, np.array([H - 1])) * self.shape_weight
        loss = loss + softmax_cross_entropy(wl, np.array([W - 1])) * self.shape_weight
        return loss

    # -- parameter access -----------------------------------------------------
    def params(self):
        return list(self.P.values())

    def zero_grad(self):
        for p in self.P.values():
            p.grad = None

    def state_dict(self):
        return {k: v.data.copy() for k, v in self.P.items()}

    def load_state_dict(self, sd):
        for k, v in sd.items():
            if k in self.P:
                self.P[k].data = np.asarray(v, dtype=np.float64)

    # -- inference / latent search -------------------------------------------
    def task_latents(self, train_pairs):
        mus = []
        for (inp, outp) in train_pairs:
            xt, _, _ = to_canvas(inp, self.maxg)
            yt, _, _ = to_canvas(outp, self.maxg)
            mus.append(self.encode(xt, yt).data.copy())
        return np.concatenate(mus, axis=0)   # (n, latent)

    def _demo_loss_value(self, z_arr, train_pairs):
        """Total demonstration loss for a fixed latent (no graph)."""
        total = 0.0
        z = Tensor(z_arr)
        for (inp, outp) in train_pairs:
            xt, _, _ = to_canvas(inp, self.maxg)
            yt, H, W = to_canvas(outp, self.maxg)
            total += self.loss_pair(xt, yt, H, W, z).data
        return float(total)

    def search_latent(self, train_pairs, z0, steps=40, lr=0.2):
        """Gradient ascent on demonstration likelihood (Adam) from ``z0``."""
        z = Tensor(z0.copy(), requires_grad=True)
        m = np.zeros_like(z.data); v = np.zeros_like(z.data)
        b1, b2, eps = 0.9, 0.999, 1e-8
        best = (self._demo_loss_value(z.data, train_pairs), z.data.copy())
        for t in range(1, steps + 1):
            z.grad = None
            self.zero_grad()
            total = None
            for (inp, outp) in train_pairs:
                xt, _, _ = to_canvas(inp, self.maxg)
                yt, H, W = to_canvas(outp, self.maxg)
                lp = self.loss_pair(xt, yt, H, W, z)
                total = lp if total is None else total + lp
            total.backward()
            g = z.grad
            m = b1 * m + (1 - b1) * g
            v = b2 * v + (1 - b2) * (g * g)
            mhat = m / (1 - b1 ** t); vhat = v / (1 - b2 ** t)
            z.data = z.data - lr * mhat / (np.sqrt(vhat) + eps)
            val = self._demo_loss_value(z.data, train_pairs)
            if val < best[0]:
                best = (val, z.data.copy())
        return best[1], best[0]

    def predict_grid(self, inp, z_arr):
        xt, _, _ = to_canvas(inp, self.maxg)
        cl, hl, wl = self.decode(xt, Tensor(z_arr))
        colors = np.argmax(cl.data, axis=1)
        H = int(np.argmax(hl.data)) + 1
        W = int(np.argmax(wl.data)) + 1
        return from_canvas(colors, H, W, self.maxg)

    def solve(self, task, search_steps=40, lr=0.2, max_restarts=3):
        """Return up to two candidate output grids for the first test input.

        Candidate latents are the per-demo encodings plus their mean; the
        ``max_restarts`` most promising (lowest initial demonstration loss) are
        refined by gradient search.  Attempt 1 uses the best searched latent;
        attempt 2 uses the un-searched mean latent, matching ARC's two-attempt
        protocol.
        """
        train_pairs = task["train"]
        test_inp = task["test"][0][0]
        mus = self.task_latents(train_pairs)
        z_mean = mus.mean(axis=0, keepdims=True)
        cands = [z_mean] + [mus[i:i + 1] for i in range(len(mus))]
        # rank candidates by how well they already fit the demos, keep the best
        cands.sort(key=lambda z: self._demo_loss_value(z, train_pairs))
        cands = cands[:max(1, max_restarts)]
        best = None
        for z0 in cands:
            zopt, val = self.search_latent(train_pairs, z0, steps=search_steps, lr=lr)
            if best is None or val < best[1]:
                best = (zopt, val)
        attempt1 = self.predict_grid(test_inp, best[0])
        attempt2 = self.predict_grid(test_inp, z_mean)
        return [attempt1, attempt2], best[1]


class Adam:
    def __init__(self, params, lr=2e-3, betas=(0.9, 0.999), eps=1e-8, wd=0.0):
        self.params = params
        self.lr = lr; self.b1, self.b2 = betas; self.eps = eps; self.wd = wd
        self.m = [np.zeros_like(p.data) for p in params]
        self.v = [np.zeros_like(p.data) for p in params]
        self.t = 0

    def step(self):
        self.t += 1
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            g = p.grad + self.wd * p.data
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * (g * g)
            mhat = self.m[i] / (1 - self.b1 ** self.t)
            vhat = self.v[i] / (1 - self.b2 ** self.t)
            p.data = p.data - self.lr * mhat / (np.sqrt(vhat) + self.eps)

    def zero_grad(self):
        for p in self.params:
            p.grad = None
