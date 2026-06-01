#!/usr/bin/env python3
"""Single entry point: train the LPN on a GPU, then evaluate it on ARC-AGI.

One command does the whole job. Every model and training hyper-parameter is a
CLI flag (flags override anything in --config). The device is auto-detected
(CUDA if available) and mixed precision is used on GPU by default.

Examples
--------
# Train (synthetic pre-train) + evaluate on the bundled real samples
python run.py --mode all --eval-data data/samples

# Full run on the real datasets with custom model + hyper-parameters
python run.py --mode all \
    --config configs/gpu_base.yaml \
    --train-data data/ARC-AGI-1/data/training \
    --eval-data  data/ARC-AGI-2/data/evaluation \
    --d-model 384 --latent 192 --n-enc 8 --n-dec 8 --n-heads 12 \
    --steps 200000 --batch 48 --lr 2.5e-4 --synth-frac 0.4 \
    --search-steps 96 --restarts 6 --out checkpoints/lpn.pt

# Evaluate an existing checkpoint only
python run.py --mode eval --ckpt checkpoints/lpn.pt --eval-data data/ARC-AGI-2/data/evaluation
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from lpn.model import LPN, LPNConfig
from lpn.data import load_dir, encode_task
from lpn import synth
from lpn.evaluate import evaluate
from lpn.train import load_config, sample_batch


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["train", "eval", "all"], default="all")
    p.add_argument("--config", default="", help="YAML defaults (CLI flags override it)")

    g = p.add_argument_group("model")
    g.add_argument("--maxg", type=int)
    g.add_argument("--d-model", type=int, dest="d_model")
    g.add_argument("--latent", type=int)
    g.add_argument("--n-enc", type=int, dest="n_enc")
    g.add_argument("--n-dec", type=int, dest="n_dec")
    g.add_argument("--n-heads", type=int, dest="n_heads")
    g.add_argument("--d-ff", type=int, dest="d_ff")
    g.add_argument("--dropout", type=float)
    g.add_argument("--pad-weight", type=float, dest="pad_weight")
    g.add_argument("--shape-weight", type=float, dest="shape_weight")
    g.add_argument("--kl-weight", type=float, dest="kl_weight")

    g = p.add_argument_group("training")
    g.add_argument("--steps", type=int)
    g.add_argument("--batch", type=int)
    g.add_argument("--lr", type=float)
    g.add_argument("--weight-decay", type=float, dest="weight_decay")
    g.add_argument("--warmup", type=int)
    g.add_argument("--grad-clip", type=float, dest="grad_clip")
    g.add_argument("--synth-frac", type=float, dest="synth_frac")
    g.add_argument("--eval-every", type=int, dest="eval_every")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--device", default=None, help="cuda|cpu (default: auto)")
    g.add_argument("--amp", action="store_true", default=None, help="force mixed precision")
    g.add_argument("--no-amp", dest="amp", action="store_false")
    g.add_argument("--compile", action="store_true", help="torch.compile the model")

    g = p.add_argument_group("data / io")
    g.add_argument("--train-data", default="", dest="train_data")
    g.add_argument("--eval-data", default="", dest="eval_data")
    g.add_argument("--out", default="checkpoints/lpn.pt")
    g.add_argument("--ckpt", default="", help="checkpoint to load for --mode eval")

    g = p.add_argument_group("evaluation")
    g.add_argument("--search-steps", type=int, default=64, dest="search_steps")
    g.add_argument("--search-lr", type=float, default=0.1, dest="search_lr")
    g.add_argument("--restarts", type=int, default=4)
    g.add_argument("--eval-limit", type=int, default=0, dest="eval_limit")
    return p


MODEL_KEYS = ["maxg", "d_model", "latent", "n_enc", "n_dec", "n_heads", "d_ff",
              "dropout", "pad_weight", "shape_weight", "kl_weight"]
TRAIN_KEYS = ["steps", "batch", "lr", "weight_decay", "warmup", "grad_clip",
              "synth_frac", "eval_every"]


def assemble_config(args):
    """Merge YAML config with CLI overrides (CLI wins when provided)."""
    cfg = load_config(args.config, {})
    for k in MODEL_KEYS:
        v = getattr(args, k, None)
        if v is not None:
            cfg["model"][k] = v
    for k in TRAIN_KEYS:
        v = getattr(args, k, None)
        if v is not None:
            cfg["train"][k] = v
    return cfg


# --------------------------------------------------------------------------- #
# training
# --------------------------------------------------------------------------- #
def train(model, cfg, args, device):
    tr = cfg["train"]
    steps = int(tr.get("steps", 20000))
    batch = int(tr.get("batch", 16))
    lr = float(tr.get("lr", 3e-4))
    wd = float(tr.get("weight_decay", 0.01))
    warmup = int(tr.get("warmup", 500))
    grad_clip = float(tr.get("grad_clip", 1.0))
    eval_every = int(tr.get("eval_every", 2000))
    synth_frac = float(tr.get("synth_frac", 1.0 if not args.train_data else 0.5))
    mcfg = model.cfg

    use_amp = args.amp if args.amp is not None else (device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    rng = np.random.default_rng(args.seed)

    def lr_at(s):
        if s < warmup:
            return lr * s / max(1, warmup)
        p = (s - warmup) / max(1, steps - warmup)
        return 0.5 * lr * (1 + np.cos(np.pi * min(1.0, p)))

    real = load_dir(args.train_data) if args.train_data else []
    eval_tasks = load_dir(args.eval_data) if args.eval_data else []
    print(f"training: {sum(p.numel() for p in model.parameters()):,} params | "
          f"device {device} | amp {use_amp} | real tasks {len(real)} | "
          f"steps {steps} batch {batch}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    model.train()
    t0, run = time.time(), 0.0
    for step in range(1, steps + 1):
        for pg in opt.param_groups:
            pg["lr"] = lr_at(step)
        tasks = sample_batch(real, rng, batch, synth_frac, mcfg.maxg, mcfg.pad_weight)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            loss = sum(model.task_loss(t) for t in tasks) / len(tasks)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(opt)
        scaler.update()
        run = loss.item() if step == 1 else 0.98 * run + 0.02 * loss.item()
        if step % 100 == 0:
            print(f"step {step:6d}/{steps} | loss {run:.4f} | lr {lr_at(step):.2e} "
                  f"| {time.time()-t0:.0f}s")
        if eval_tasks and (step % eval_every == 0 or step == steps):
            model.eval()
            res = evaluate(model, eval_tasks[:120], args.search_steps, args.search_lr,
                           args.restarts)
            print(f"  [eval] task_acc {res['task_acc']:.3f} "
                  f"input_acc@2 {res['input_acc@2']:.3f}")
            model.train()
        if step % 1000 == 0 or step == steps:
            torch.save({"model": model.state_dict(), "config": cfg["model"],
                        "step": step}, args.out)
    print(f"saved checkpoint -> {args.out}")


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main():
    args = build_parser().parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(args.seed)

    if args.mode in ("train", "all"):
        cfg = assemble_config(args)
        model = LPN(LPNConfig(**cfg["model"])).to(device)
        if args.compile:
            model = torch.compile(model)
        train(model, cfg, args, device)
        ckpt_path = args.out
    else:
        ckpt_path = args.ckpt or args.out

    if args.mode in ("eval", "all"):
        sd = torch.load(ckpt_path, map_location=device)
        model = LPN(LPNConfig(**sd["config"])).to(device)
        model.load_state_dict(sd["model"])
        model.eval()
        tasks = load_dir(args.eval_data) if args.eval_data else []
        if args.eval_limit:
            tasks = tasks[: args.eval_limit]
        if not tasks:
            print("no --eval-data provided; skipping evaluation")
            return
        print(f"evaluating {len(tasks)} tasks from {args.eval_data} ...")
        res = evaluate(model, tasks, args.search_steps, args.search_lr, args.restarts)
        summary = {k: v for k, v in res.items() if k != "per_task"}
        print(json.dumps(summary, indent=2))
        mpath = os.path.splitext(ckpt_path)[0] + ".metrics.json"
        with open(mpath, "w") as f:
            json.dump(res, f, indent=2)
        print(f"saved metrics -> {mpath}")


if __name__ == "__main__":
    main()
