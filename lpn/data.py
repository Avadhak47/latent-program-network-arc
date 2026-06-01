"""ARC task loading and tensor encoding for the PyTorch LPN.

The unit of work is a *task*: a handful of demonstration ``(input, output)``
pairs plus held-out test pairs.  ``encode_task`` turns one task into the canvas
tensors the model consumes.  Batches are simply lists of encoded tasks, because
the leave-one-out objective is defined per task (see ``model.task_loss``).
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np
import torch

from .grids import to_canvas, region_weight, PAD, augment_pairs


# -- raw JSON loading ---------------------------------------------------------

def _pairs(split):
    return [(np.asarray(e["input"], np.int64),
             np.asarray(e["output"], np.int64) if e.get("output") is not None else None)
            for e in split]


def load_task_file(path):
    with open(path) as f:
        raw = json.load(f)
    return {"id": os.path.splitext(os.path.basename(path))[0],
            "train": [(i, o) for i, o in _pairs(raw.get("train", []))],
            "test": _pairs(raw.get("test", []))}


def load_dir(path):
    out = []
    for p in sorted(glob.glob(os.path.join(path, "**", "*.json"), recursive=True)):
        try:
            out.append(load_task_file(p))
        except Exception:
            pass
    return out


# -- tensor encoding ----------------------------------------------------------

def encode_pairs(pairs, maxg, pad_weight):
    in_tok, out_tok, weight, Hs, Ws = [], [], [], [], []
    for inp, outp in pairs:
        xi, _, _ = to_canvas(inp, maxg)
        yo, H, W = to_canvas(outp, maxg)
        in_tok.append(xi); out_tok.append(yo)
        weight.append(region_weight(H, W, maxg, pad_weight))
        Hs.append(H - 1); Ws.append(W - 1)
    in_tok = torch.as_tensor(np.stack(in_tok))         # (n, cells)
    out_tok = torch.as_tensor(np.stack(out_tok))
    return {
        "in_tok": in_tok,
        "out_tok": out_tok,
        "in_pad": (in_tok == PAD),                      # (n, cells) bool
        "out_active": (out_tok != PAD),
        "weight": torch.as_tensor(np.stack(weight)),    # (n, cells) float
        "H": torch.as_tensor(np.asarray(Hs, np.int64)),
        "W": torch.as_tensor(np.asarray(Ws, np.int64)),
    }


def encode_task(task, maxg, pad_weight, rng=None, recolor=False, geom=False):
    pairs = task["train"]
    if rng is not None and (recolor or geom):
        pairs = augment_pairs(pairs, rng, maxg, recolor=recolor, geom=geom)
    enc = encode_pairs(pairs, maxg, pad_weight)
    enc["id"] = task.get("id", "?")
    enc["family"] = task.get("family", "?")
    return enc


class ARCDataset(torch.utils.data.Dataset):
    """Real-ARC dataset with optional on-the-fly augmentation."""

    def __init__(self, tasks, maxg, pad_weight=0.1, recolor=False, geom=False, seed=0):
        self.tasks = [t for t in tasks if len(t["train"]) >= 2]
        self.maxg = maxg
        self.pad_weight = pad_weight
        self.recolor = recolor
        self.geom = geom
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.tasks)

    def __getitem__(self, i):
        return encode_task(self.tasks[i], self.maxg, self.pad_weight,
                           rng=self.rng, recolor=self.recolor, geom=self.geom)


def collate(batch):
    """A batch is just the list of encoded tasks (per-task LOO objective)."""
    return batch
