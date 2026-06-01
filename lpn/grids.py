"""Grid <-> fixed-canvas encoding, masks, and ARC-style augmentation.

A grid is an ``H x W`` array of integer colours 0..9.  We embed each grid in the
top-left of a ``maxg x maxg`` canvas and use a special ``PAD`` token for cells
outside the grid.  Models attend over the canvas with a padding mask so the
empty region is ignored.
"""
from __future__ import annotations

import numpy as np

NUM_COLORS = 10
PAD = 10
VOCAB = NUM_COLORS + 1


def to_canvas(grid, maxg: int):
    """Return ``(tokens[maxg*maxg], H, W)`` for a single grid."""
    grid = np.asarray(grid, dtype=np.int64)
    H, W = grid.shape
    canvas = np.full((maxg, maxg), PAD, dtype=np.int64)
    canvas[:H, :W] = grid
    return canvas.reshape(-1), H, W


def from_canvas(tokens, H: int, W: int, maxg: int) -> np.ndarray:
    canvas = np.asarray(tokens, dtype=np.int64).reshape(maxg, maxg)
    grid = canvas[:H, :W].copy()
    grid[grid == PAD] = 0
    return grid


def position_index(maxg: int):
    rr, cc = np.meshgrid(np.arange(maxg), np.arange(maxg), indexing="ij")
    return rr.reshape(-1), cc.reshape(-1)


def region_weight(H: int, W: int, maxg: int, pad_weight: float) -> np.ndarray:
    """Per-cell loss weight: 1.0 inside the grid, ``pad_weight`` outside."""
    m = np.full((maxg, maxg), pad_weight, dtype=np.float32)
    m[:H, :W] = 1.0
    return m.reshape(-1)


# -- augmentation -------------------------------------------------------------

_GEOMS = ["id", "rot90", "rot180", "rot270", "fliph", "flipv", "transpose", "antitranspose"]


def apply_geom(grid, op):
    g = np.asarray(grid)
    return {
        "id": g,
        "rot90": np.rot90(g, 1),
        "rot180": np.rot90(g, 2),
        "rot270": np.rot90(g, 3),
        "fliph": g[:, ::-1],
        "flipv": g[::-1, :],
        "transpose": g.T,
        "antitranspose": g[::-1, ::-1].T,
    }[op].copy()


def augment_pairs(pairs, rng, maxg, recolor=True, geom=True):
    """Consistent colour-permutation + geometric augmentation across a task."""
    perm = np.arange(NUM_COLORS)
    if recolor:
        body = perm[1:].copy(); rng.shuffle(body); perm[1:] = body
    op = _GEOMS[rng.integers(len(_GEOMS))] if geom else "id"
    out = []
    for inp, outp in pairs:
        gi = apply_geom(perm[np.asarray(inp)], op)
        go = apply_geom(perm[np.asarray(outp)], op)
        if max(gi.shape) > maxg or max(go.shape) > maxg:
            gi, go = perm[np.asarray(inp)], perm[np.asarray(outp)]
        out.append((gi, go))
    return out
