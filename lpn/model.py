"""The Latent Program Network (LPN) in PyTorch.

    encoder   E(X, Y) -> q(z | X, Y)     infers a latent *program* from one
                                          demonstration pair (self-attention).
    decoder   D(X, z) -> p(Y | X, z)      executes the program on an input grid
                                          (cross-attention to the input + a
                                          same-position copy path) and predicts
                                          the output grid's height and width.

The training objective is **leave-one-out rule inference**: infer z from demo
pair i, then reconstruct a *different* pair j of the same task, plus a small KL
regulariser that keeps the latent space smooth so it can be *searched* at test
time (see ``search.py``).  This is the defining feature of the LPN approach
(Bonnet & Macfarlane, "Searching Latent Program Spaces", 2024).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .grids import VOCAB, PAD, position_index, to_canvas, from_canvas


@dataclass
class LPNConfig:
    maxg: int = 30
    d_model: int = 128
    latent: int = 64
    n_enc: int = 4
    n_dec: int = 4
    n_heads: int = 8
    d_ff: int = 256
    dropout: float = 0.0
    pad_weight: float = 0.1     # loss weight for "outside the grid" cells
    shape_weight: float = 0.5
    kl_weight: float = 1e-3


def masked_mean(x, keep):
    """Mean of ``x`` (B, N, D) over positions where ``keep`` (B, N) is True."""
    w = keep.float().unsqueeze(-1)
    return (x * w).sum(1) / w.sum(1).clamp_min(1e-6)


class Block(nn.Module):
    """Pre-norm attention (+ optional cross memory) + feed-forward."""

    def __init__(self, cfg: LPNConfig):
        super().__init__()
        d = cfg.d_model
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, cfg.n_heads, dropout=cfg.dropout,
                                          batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, cfg.d_ff), nn.GELU(),
                                nn.Linear(cfg.d_ff, d))

    def forward(self, x, mem=None, key_padding_mask=None):
        h = self.ln1(x)
        kv = h if mem is None else mem
        a, _ = self.attn(h, kv, kv, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + a
        x = x + self.ff(self.ln2(x))
        return x


class LPN(nn.Module):
    def __init__(self, cfg: LPNConfig):
        super().__init__()
        self.cfg = cfg
        d, cells = cfg.d_model, cfg.maxg * cfg.maxg
        self.cells = cells
        self.color = nn.Embedding(VOCAB, d)
        self.pos = nn.Parameter(torch.randn(cells, d) * 0.02)
        self.role_in = nn.Parameter(torch.randn(d) * 0.02)
        self.role_out = nn.Parameter(torch.randn(d) * 0.02)
        self.combine = nn.Linear(2 * d, d)
        self.enc = nn.ModuleList(Block(cfg) for _ in range(cfg.n_enc))
        self.mu = nn.Linear(d, cfg.latent)
        self.logvar = nn.Linear(d, cfg.latent)
        self.z_in = nn.Linear(cfg.latent, d)
        self.dec = nn.ModuleList(Block(cfg) for _ in range(cfg.n_dec))
        self.zfilm = nn.ModuleList(nn.Linear(cfg.latent, d) for _ in range(cfg.n_dec))
        self.copy = nn.Linear(d, d)
        self.out_ln = nn.LayerNorm(d)
        self.out = nn.Linear(d, VOCAB)
        self.shape_fc = nn.Linear(2 * d, cfg.d_ff)
        self.shape_h = nn.Linear(cfg.d_ff, cfg.maxg)
        self.shape_w = nn.Linear(cfg.d_ff, cfg.maxg)
        self.register_buffer("pos_idx", torch.arange(cells), persistent=False)

    # -- encoder / decoder ----------------------------------------------------
    def encode(self, in_tok, out_tok):
        pos = self.pos.unsqueeze(0)
        xf = self.color(in_tok) + pos + self.role_in
        yf = self.color(out_tok) + pos + self.role_out
        c = F.gelu(self.combine(torch.cat([xf, yf], dim=-1)))
        active = (in_tok != PAD) | (out_tok != PAD)         # (B, cells)
        kpm = ~active
        for blk in self.enc:
            c = blk(c, key_padding_mask=kpm)
        g = masked_mean(c, active)
        return self.mu(g), self.logvar(g)

    def decode(self, in_tok, z):
        pos = self.pos.unsqueeze(0)
        mem = self.color(in_tok) + pos
        in_pad = (in_tok == PAD)
        zproj = F.gelu(self.z_in(z))                        # (B, d)
        q = pos + zproj.unsqueeze(1)
        for blk, film in zip(self.dec, self.zfilm):
            q = blk(q, mem=mem, key_padding_mask=in_pad)
            q = q + film(z).unsqueeze(1)
        q = q + self.copy(mem)
        cell_logits = self.out(self.out_ln(q))              # (B, cells, VOCAB)
        pooled = masked_mean(q, ~in_pad)
        s = F.gelu(self.shape_fc(torch.cat([pooled, zproj], dim=-1)))
        return cell_logits, self.shape_h(s), self.shape_w(s)

    @staticmethod
    def reparam(mu, logvar):
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)

    # -- losses ---------------------------------------------------------------
    def _decode_loss(self, in_tok, z, tgt_tok, weight, H, W):
        cl, hl, wl = self.decode(in_tok, z)
        M = cl.shape[0]
        ce = F.cross_entropy(cl.reshape(-1, VOCAB), tgt_tok.reshape(-1),
                             reduction="none").reshape(M, -1)
        cell = (ce * weight).sum() / weight.sum().clamp_min(1e-6)
        shape = F.cross_entropy(hl, H) + F.cross_entropy(wl, W)
        return cell + self.cfg.shape_weight * shape

    def task_loss(self, task):
        """Leave-one-out objective for a single encoded task (see module docs)."""
        in_tok, out_tok = task["in_tok"], task["out_tok"]
        weight, H, W = task["weight"], task["H"], task["W"]
        dev = self.pos.device
        in_tok, out_tok = in_tok.to(dev), out_tok.to(dev)
        weight, H, W = weight.to(dev), H.to(dev), W.to(dev)
        n = in_tok.shape[0]
        mu, logvar = self.encode(in_tok, out_tok)
        z = self.reparam(mu, logvar)                        # (n, latent)
        i_idx = torch.arange(n, device=dev).repeat_interleave(n)   # program source
        j_idx = torch.arange(n, device=dev).repeat(n)             # grid to predict
        loss = self._decode_loss(in_tok[j_idx], z[i_idx], out_tok[j_idx],
                                 weight[j_idx], H[j_idx], W[j_idx])
        kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        return loss + self.cfg.kl_weight * kl

    # -- inference ------------------------------------------------------------
    @torch.no_grad()
    def task_latents(self, task):
        dev = self.pos.device
        mu, _ = self.encode(task["in_tok"].to(dev), task["out_tok"].to(dev))
        return mu

    def demo_loss(self, task, z):
        """Total demonstration loss of a single latent ``z`` (1, latent).

        Differentiable in ``z`` so the test-time search can backprop into it.
        """
        dev = self.pos.device
        in_tok, out_tok = task["in_tok"].to(dev), task["out_tok"].to(dev)
        weight, H, W = task["weight"].to(dev), task["H"].to(dev), task["W"].to(dev)
        n = in_tok.shape[0]
        zr = z.expand(n, -1)
        return self._decode_loss(in_tok, zr, out_tok, weight, H, W)

    @torch.no_grad()
    def predict_grid(self, in_grid, z):
        dev = self.pos.device
        xt, _, _ = to_canvas(in_grid, self.cfg.maxg)
        xt = torch.as_tensor(xt, device=dev).unsqueeze(0)
        cl, hl, wl = self.decode(xt, z)
        colors = cl.argmax(-1)[0].cpu().numpy()
        H = int(hl.argmax()) + 1
        W = int(wl.argmax()) + 1
        return from_canvas(colors, H, W, self.cfg.maxg)
