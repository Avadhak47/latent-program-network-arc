"""Loading real ARC-AGI tasks (JSON) for the NumPy demo."""
from __future__ import annotations

import json
import os
import glob

import numpy as np


def _to_pairs(split):
    out = []
    for ex in split:
        out.append((np.asarray(ex["input"], dtype=np.int64),
                    np.asarray(ex["output"], dtype=np.int64)))
    return out


def load_task_file(path):
    with open(path) as f:
        raw = json.load(f)
    task = {"train": _to_pairs(raw.get("train", []))}
    # test outputs are present for the public training/evaluation splits
    test = []
    for ex in raw.get("test", []):
        out = ex.get("output")
        test.append((np.asarray(ex["input"], dtype=np.int64),
                     np.asarray(out, dtype=np.int64) if out is not None else None))
    task["test"] = test
    task["id"] = os.path.splitext(os.path.basename(path))[0]
    return task


def load_dir(path):
    """Load every ``*.json`` task under ``path`` (recursively)."""
    tasks = []
    for p in sorted(glob.glob(os.path.join(path, "**", "*.json"), recursive=True)):
        try:
            tasks.append(load_task_file(p))
        except Exception:
            pass
    return tasks


def load_samples(root):
    """Load the bundled real samples, tagged by dataset (arc1 / arc2)."""
    out = {}
    for name in ("arc1", "arc2"):
        d = os.path.join(root, "data", "samples", name)
        if os.path.isdir(d):
            out[name] = load_dir(d)
    return out
