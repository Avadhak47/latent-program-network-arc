"""Train + evaluate the NumPy LPN on a CPU and write artifacts.

This is the demo that actually runs inside the sandbox.  It trains on
*procedurally generated* ARC-style tasks (see ``synth.py``) and evaluates on
(a) held-out synthetic tasks and (b) the bundled *real* ARC-AGI-1 / ARC-AGI-2
samples, which are never used for training.

Training is checkpoint/resume friendly so it can run in short wall-clock
budgets:

    # train in ~30s chunks, resuming each time, until --steps reached
    python -m numpy_lpn.train_demo --budget_s 30 --resume
    # once trained, run the full evaluation + write metrics/examples
    python -m numpy_lpn.train_demo --final --resume
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from .autograd import Tensor
from .model import LPN, Adam
from .grids import to_canvas
from . import synth
from . import data as arc_data

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT = os.path.join(ROOT, "artifacts", "checkpoint.npz")


def render(grid) -> str:
    return "\n".join(" ".join(str(int(v)) for v in row) for row in np.asarray(grid))


def grids_equal(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and bool(np.all(a == b))


# -- checkpointing ------------------------------------------------------------

def save_ckpt(path, model, opt, step, run):
    d = {f"P::{k}": v.data for k, v in model.P.items()}
    for i in range(len(opt.params)):
        d[f"M::{i}"] = opt.m[i]
        d[f"V::{i}"] = opt.v[i]
    d["meta::t"] = np.array(opt.t)
    d["meta::step"] = np.array(step)
    d["meta::run"] = np.array(run)
    np.savez(path, **d)


def load_ckpt(path, model, opt):
    z = np.load(path)
    for k in model.P:
        model.P[k].data = z[f"P::{k}"].astype(np.float64)
    for i in range(len(opt.params)):
        opt.m[i] = z[f"M::{i}"]
        opt.v[i] = z[f"V::{i}"]
    opt.t = int(z["meta::t"])
    return int(z["meta::step"]), float(z["meta::run"])


# -- training / evaluation ----------------------------------------------------

def train_step(model, opt, rng, batch, sigma, beta):
    total = None
    for _ in range(batch):
        task = synth.sample_task(rng, model.maxg, n_demos=3)
        pairs = task["train"]
        i, j = rng.choice(len(pairs), size=2, replace=False)
        xi, yi = pairs[i]
        xj, yj = pairs[j]
        xit, _, _ = to_canvas(xi, model.maxg)
        yit, _, _ = to_canvas(yi, model.maxg)
        mu = model.encode(xit, yit)
        eps = rng.standard_normal(mu.data.shape)
        z = mu + Tensor(sigma * eps)
        xjt, _, _ = to_canvas(xj, model.maxg)
        yjt, H, W = to_canvas(yj, model.maxg)
        loss = model.loss_pair(xjt, yjt, H, W, z)
        loss = loss + (mu * mu).mean() * beta
        total = loss if total is None else total + loss
    total = total * (1.0 / batch)
    model.zero_grad()
    total.backward()
    opt.step()
    return float(total.data)


def evaluate(model, tasks, search_steps, lr, label, with_search=True, max_restarts=3):
    s1 = s2 = ns = n = 0
    for task in tasks:
        if not task["test"] or task["test"][0][1] is None:
            continue
        gt = task["test"][0][1]
        n += 1
        if with_search:
            attempts, _ = model.solve(task, search_steps=search_steps, lr=lr,
                                      max_restarts=max_restarts)
            if grids_equal(attempts[0], gt):
                s1 += 1
            if grids_equal(attempts[0], gt) or grids_equal(attempts[1], gt):
                s2 += 1
        mus = model.task_latents(task["train"])
        pred = model.predict_grid(task["test"][0][0], mus.mean(axis=0, keepdims=True))
        if grids_equal(pred, gt):
            ns += 1
    return {"label": label, "n": n,
            "solve@1_search": s1, "solve@2_search": s2, "solve@1_nosearch": ns,
            "acc@1_search": (s1 / n if n else 0.0),
            "acc@2_search": (s2 / n if n else 0.0),
            "acc@1_nosearch": (ns / n if n else 0.0)}


def build(args):
    model = LPN(maxg=args.maxg, d=args.d, latent=args.latent,
                n_enc=args.n_enc, n_dec=args.n_dec, seed=args.seed)
    opt = Adam(model.params(), lr=args.lr)
    return model, opt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=900)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--maxg", type=int, default=16)
    ap.add_argument("--d", type=int, default=32)
    ap.add_argument("--latent", type=int, default=24)
    ap.add_argument("--n_enc", type=int, default=2)
    ap.add_argument("--n_dec", type=int, default=2)
    ap.add_argument("--sigma", type=float, default=0.1)
    ap.add_argument("--beta", type=float, default=1e-3)
    ap.add_argument("--search_steps", type=int, default=30)
    ap.add_argument("--search_lr", type=float, default=0.2)
    ap.add_argument("--eval_synth", type=int, default=48)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default=os.path.join(ROOT, "artifacts"))
    ap.add_argument("--budget_s", type=float, default=0.0,
                    help="train at most this many seconds this invocation (0=all)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--final_restarts", type=int, default=2,
                    help="latent-search restarts used in --final evaluation")
    ap.add_argument("--no_probe", action="store_true", help="skip the quick probe eval")
    ap.add_argument("--final", action="store_true",
                    help="skip training; run full evaluation + write artifacts")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    model, opt = build(args)
    step, run = 0, 0.0
    if (args.resume or args.final) and os.path.exists(CKPT):
        step, run = load_ckpt(CKPT, model, opt)
    n_params = sum(p.data.size for p in model.params())

    if not args.final:
        rng = np.random.default_rng(args.seed + step + 1)
        t0 = time.time()
        did = 0
        while step < args.steps:
            run_loss = train_step(model, opt, rng, args.batch, args.sigma, args.beta)
            run = run_loss if (step == 0 and run == 0.0) else 0.98 * run + 0.02 * run_loss
            step += 1
            did += 1
            if args.budget_s and (time.time() - t0) >= args.budget_s:
                break
        save_ckpt(CKPT, model, opt, step, run)
        probe = "skipped"
        if not args.no_probe:
            ev = evaluate(model, [synth.sample_task(np.random.default_rng(123 + i), args.maxg, 3)
                                  for i in range(16)], 12, args.search_lr,
                          "synth_probe", max_restarts=1)
            probe = f"{ev['acc@1_search']:.2f}"
        print(f"step {step:4d}/{args.steps} | params {n_params:,} | loss {run:.3f} | "
              f"probe acc@1 {probe} | +{did} steps in "
              f"{time.time()-t0:.0f}s | {'DONE' if step>=args.steps else 'more'}")
        return

    # -- final evaluation -----------------------------------------------------
    eval_rng = np.random.default_rng(args.seed + 9999)
    synth_eval = [synth.sample_task(eval_rng, args.maxg, 3) for _ in range(args.eval_synth)]
    real = arc_data.load_samples(ROOT)
    results = {"config": vars(args), "n_params": int(n_params), "trained_steps": step}
    results["synth_heldout"] = evaluate(model, synth_eval, args.search_steps,
                                        args.search_lr, "synth_heldout",
                                        max_restarts=args.final_restarts)
    r = results["synth_heldout"]
    print(f"[SYNTH heldout] n={r['n']} acc@1(search)={r['acc@1_search']:.2f} "
          f"acc@2(search)={r['acc@2_search']:.2f} acc@1(no-search)={r['acc@1_nosearch']:.2f}")
    for name, tasks in real.items():
        results[name] = evaluate(model, tasks, args.search_steps, args.search_lr,
                                 name, max_restarts=args.final_restarts)
        r = results[name]
        print(f"[REAL {name}] n={r['n']} solve@2(search)={r['solve@2_search']} "
              f"solve@1(search)={r['solve@1_search']} solve@1(no-search)={r['solve@1_nosearch']}")

    np.savez(os.path.join(args.out, "lpn_weights.npz"), **model.state_dict())
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)

    lines = []
    for name, tasks in real.items():
        for task in tasks:
            if not task["test"] or task["test"][0][1] is None:
                continue
            attempts, _ = model.solve(task, search_steps=args.search_steps,
                                      lr=args.search_lr, max_restarts=args.final_restarts)
            gt = task["test"][0][1]
            ok = grids_equal(attempts[0], gt) or grids_equal(attempts[1], gt)
            lines += [f"=== {name}/{task.get('id','?')}  solved={ok} ===",
                      "[input]\n" + render(task["test"][0][0]),
                      "[target]\n" + render(gt),
                      "[prediction]\n" + render(attempts[0]), ""]
    with open(os.path.join(args.out, "real_examples.txt"), "w") as f:
        f.write("\n".join(lines))
    print(f"saved weights + metrics + examples to {args.out}")


if __name__ == "__main__":
    main()
