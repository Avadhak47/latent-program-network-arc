"""ARC-AGI evaluation: exact-match accuracy under the two-attempt protocol.

A test input counts as solved if either of two candidate grids matches the
ground truth exactly.  A task counts as solved if *all* of its test inputs are
solved (this is how ARC-AGI scores submissions).
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from .data import load_dir, encode_task
from .model import LPN, LPNConfig
from . import search as search_mod


def grids_equal(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and bool(np.all(a == b))


@torch.no_grad()
def evaluate(model, tasks, search_steps=64, lr=0.1, restarts=4, verbose=False):
    cfg = model.cfg
    n_inputs = solved_inputs = solved_tasks = n_tasks = 0
    per = []
    for t in tasks:
        tests = [(i, o) for i, o in t["test"] if o is not None]
        if len(t["train"]) < 1 or not tests:
            continue
        enc = encode_task(t, cfg.maxg, cfg.pad_weight)
        # search must build a graph, so run it outside no_grad
        with torch.enable_grad():
            cand = search_mod.solve(model, enc, [i for i, _ in tests],
                                    search_steps=search_steps, lr=lr, restarts=restarts)
        ok_all = True
        for (inp, gt), attempts in zip(tests, cand):
            hit = grids_equal(attempts[0], gt) or grids_equal(attempts[1], gt)
            n_inputs += 1; solved_inputs += int(hit); ok_all &= hit
        n_tasks += 1; solved_tasks += int(ok_all)
        per.append({"id": t.get("id", "?"), "solved": ok_all})
        if verbose:
            print(f"  {t.get('id','?')}: {'SOLVED' if ok_all else 'x'}")
    return {"n_tasks": n_tasks, "solved_tasks": solved_tasks,
            "task_acc": solved_tasks / max(1, n_tasks),
            "n_inputs": n_inputs, "solved_inputs": solved_inputs,
            "input_acc@2": solved_inputs / max(1, n_inputs), "per_task": per}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True, help="directory of ARC task JSON files")
    ap.add_argument("--search_steps", type=int, default=64)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--restarts", type=int, default=4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    sd = torch.load(args.ckpt, map_location=args.device)
    cfg = LPNConfig(**sd["config"])
    model = LPN(cfg).to(args.device)
    model.load_state_dict(sd["model"])
    model.eval()

    tasks = load_dir(args.data)
    if args.limit:
        tasks = tasks[: args.limit]
    res = evaluate(model, tasks, args.search_steps, args.lr, args.restarts, verbose=True)
    print(json.dumps({k: v for k, v in res.items() if k != "per_task"}, indent=2))


if __name__ == "__main__":
    main()
