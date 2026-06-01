"""Test-time search over the latent program space.

Given a new task we encode each demonstration pair to a latent, then refine the
most promising candidates by gradient descent on the *demonstration* loss
(how well a latent explains the given input->output pairs).  Decoding the test
input with the best-fitting latent is the model's answer.  Searching here -- not
just amortised encoding -- is what makes the LPN robust to novel tasks.
"""
from __future__ import annotations

import torch


def search_latent(model, task, z0, steps=64, lr=0.1):
    """Refine a single latent ``z0`` (1, latent) to better fit the demos."""
    z = z0.clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([z], lr=lr)
    best_z, best_loss = z.detach().clone(), float("inf")
    for _ in range(steps):
        opt.zero_grad()
        loss = model.demo_loss(task, z)
        loss.backward()
        opt.step()
        with torch.no_grad():
            cur = model.demo_loss(task, z).item()
        if cur < best_loss:
            best_loss, best_z = cur, z.detach().clone()
    return best_z, best_loss


def best_latent(model, task, steps=64, lr=0.1, restarts=4):
    """Return ``(z_searched, z_mean)`` for a task.

    Candidate latents are the per-demo encodings plus their mean; the
    ``restarts`` candidates that already fit the demos best are refined by
    :func:`search_latent` and the overall best is returned.
    """
    mu = model.task_latents(task)                      # (n, latent)
    z_mean = mu.mean(0, keepdim=True)
    cands = [z_mean] + [mu[i:i + 1] for i in range(mu.shape[0])]
    with torch.no_grad():
        cands.sort(key=lambda z: model.demo_loss(task, z).item())
    best_z, best_loss = None, float("inf")
    for z0 in cands[:max(1, restarts)]:
        z, loss = search_latent(model, task, z0, steps=steps, lr=lr)
        if loss < best_loss:
            best_z, best_loss = z, loss
    return best_z, z_mean


def solve(model, task_enc, test_inputs, search_steps=64, lr=0.1, restarts=4):
    """Return two candidate output grids per test input (ARC pass@2)."""
    z_best, z_mean = best_latent(model, task_enc, steps=search_steps, lr=lr,
                                 restarts=restarts)
    out = []
    for g in test_inputs:
        out.append([model.predict_grid(g, z_best), model.predict_grid(g, z_mean)])
    return out
