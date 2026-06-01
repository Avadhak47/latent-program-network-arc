"""Train the LPN.

Curriculum:
  * **pre-train** on the procedural ARC-style generator (``synth.py``) so the
    encoder/decoder learn the basic "infer a rule, execute it" loop;
  * optionally **fine-tune** by mixing in the real ARC training split
    (``--data``) with colour/geometry augmentation.

Example:
    python -m lpn.train --config configs/gpu_base.yaml \
        --data data/ARC-AGI-1/training --eval_data data/ARC-AGI-1/evaluation
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch
import yaml

from .model import LPN, LPNConfig
from .data import load_dir, encode_task, ARCDataset
from . import synth
from .evaluate import evaluate


def load_config(path, overrides):
    cfg = {"model": {}, "train": {}}
    if path and os.path.exists(path):
        with open(path) as f:
            loaded = yaml.safe_load(f) or {}
        cfg["model"].update(loaded.get("model", {}))
        cfg["train"].update(loaded.get("train", {}))
    cfg["train"].update({k: v for k, v in overrides.items() if v is not None})
    return cfg


def sample_batch(real_tasks, rng, batch, synth_frac, maxg, pad_weight):
    tasks = []
    for _ in range(batch):
        if real_tasks and rng.random() >= synth_frac:
            t = real_tasks[rng.integers(len(real_tasks))]
            tasks.append(encode_task(t, maxg, pad_weight, rng=rng, recolor=True, geom=True))
        else:
            t = synth.sample_task(rng, maxg, n_demos=3)
            tasks.append(encode_task(t, maxg, pad_weight))
    return tasks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="")
    ap.add_argument("--data", default="", help="real ARC training dir to fine-tune on")
    ap.add_argument("--eval_data", default="", help="ARC dir for periodic evaluation")
    ap.add_argument("--out", default="checkpoints/lpn.pt")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--synth_frac", type=float, default=None,
                    help="probability a batch task is synthetic (vs real)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = load_config(args.config, {"steps": args.steps, "batch": args.batch,
                                    "lr": args.lr, "synth_frac": args.synth_frac})
    tr = cfg["train"]
    steps = int(tr.get("steps", 20000))
    batch = int(tr.get("batch", 16))
    lr = float(tr.get("lr", 3e-4))
    wd = float(tr.get("weight_decay", 0.01))
    warmup = int(tr.get("warmup", 500))
    synth_frac = float(tr.get("synth_frac", 1.0 if not args.data else 0.5))
    eval_every = int(tr.get("eval_every", 2000))
    grad_clip = float(tr.get("grad_clip", 1.0))

    model_cfg = LPNConfig(**cfg["model"])
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = LPN(model_cfg).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    def lr_at(step):
        if step < warmup:
            return lr * step / max(1, warmup)
        p = (step - warmup) / max(1, steps - warmup)
        return 0.5 * lr * (1 + np.cos(np.pi * min(1.0, p)))

    real_tasks = load_dir(args.data) if args.data else []
    eval_tasks = load_dir(args.eval_data) if args.eval_data else []
    n_params = sum(p.numel() for p in model.parameters())
    print(f"LPN params: {n_params:,} | device {args.device} | real tasks {len(real_tasks)} "
          f"| steps {steps} batch {batch}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    model.train()
    t0 = time.time()
    run = 0.0
    for step in range(1, steps + 1):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        tasks = sample_batch(real_tasks, rng, batch, synth_frac,
                             model_cfg.maxg, model_cfg.pad_weight)
        opt.zero_grad()
        loss = sum(model.task_loss(t) for t in tasks) / len(tasks)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()
        run = loss.item() if step == 1 else 0.98 * run + 0.02 * loss.item()
        if step % 100 == 0:
            print(f"step {step:6d}/{steps} | loss {run:.4f} | lr {lr_at(step):.2e} "
                  f"| {time.time()-t0:.0f}s")
        if eval_tasks and (step % eval_every == 0 or step == steps):
            model.eval()
            res = evaluate(model, eval_tasks[:120], search_steps=48, lr=0.1, restarts=3)
            print(f"  [eval] task_acc {res['task_acc']:.3f} "
                  f"input_acc@2 {res['input_acc@2']:.3f} "
                  f"({res['solved_tasks']}/{res['n_tasks']})")
            model.train()
        if step % 1000 == 0 or step == steps:
            torch.save({"model": model.state_dict(), "config": cfg["model"],
                        "step": step}, args.out)
    print(f"saved checkpoint to {args.out}")


if __name__ == "__main__":
    main()
