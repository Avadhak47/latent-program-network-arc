"""Grid <-> fixed-canvas encoding and ARC-style data augmentation (NumPy demo)."""
from __future__ import annotations

import numpy as np

NUM_COLORS = 10          # ARC colours 0..9
PAD = 10                 # the "outside the grid" token
VOCAB = NUM_COLORS + 1   # 11 symbols total


def to_canvas(grid: np.ndarray, maxg: int):
    """Embed a small grid in the top-left of a ``maxg x maxg`` PAD canvas.

    Returns ``(tokens, H, W)`` where ``tokens`` is a flat ``(maxg*maxg,)`` int
    array in row-major order.
    """
    grid = np.asarray(grid, dtype=np.int64)
    H, W = grid.shape
    canvas = np.full((maxg, maxg), PAD, dtype=np.int64)
    canvas[:H, :W] = grid
    return canvas.reshape(-1), H, W


def from_canvas(tokens: np.ndarray, H: int, W: int, maxg: int) -> np.ndarray:
    """Inverse of :func:`to_canvas` given a predicted height/width."""
    canvas = np.asarray(tokens, dtype=np.int64).reshape(maxg, maxg)
    grid = canvas[:H, :W].copy()
    # any stray PAD inside the predicted region is treated as colour 0
    grid[grid == PAD] = 0
    return grid


def position_index(maxg: int):
    """Return ``(rows, cols)`` flat index arrays for a ``maxg x maxg`` canvas."""
    rr, cc = np.meshgrid(np.arange(maxg), np.arange(maxg), indexing="ij")
    return rr.reshape(-1), cc.reshape(-1)


# -- augmentation -------------------------------------------------------------

_GEOMS = ["id", "rot90", "rot180", "rot270", "fliph", "flipv", "transpose", "antitranspose"]


def apply_geom(grid: np.ndarray, op: str) -> np.ndarray:
    if op == "id":
        return grid
    if op == "rot90":
        return np.rot90(grid, 1)
    if op == "rot180":
        return np.rot90(grid, 2)
    if op == "rot270":
        return np.rot90(grid, 3)
    if op == "fliph":
        return grid[:, ::-1].copy()
    if op == "flipv":
        return grid[::-1, :].copy()
    if op == "transpose":
        return grid.T.copy()
    if op == "antitranspose":
        return grid[::-1, ::-1].T.copy()
    raise ValueError(op)


def augment_task(pairs, rng: np.random.Generator, maxg: int):
    """Apply a random colour permutation + geometric op consistently to a task.

    ``pairs`` is a list of ``(input, output)`` grids.  Augmentations that would
    push any grid past ``maxg`` are skipped (the identity op is used instead).
    """
    # colour permutation of 1..9 (keep 0 as background for stability)
    perm = np.arange(NUM_COLORS)
    body = perm[1:].copy()
    rng.shuffle(body)
    perm[1:] = body

    geom = _GEOMS[rng.integers(len(_GEOMS))]

    out = []
    for inp, outp in pairs:
        inp = perm[np.asarray(inp)]
        outp = perm[np.asarray(outp)]
        gi, go = apply_geom(inp, geom), apply_geom(outp, geom)
        if max(gi.shape) > maxg or max(go.shape) > maxg:
            gi, go = inp, outp
        out.append((gi, go))
    return out


def fits(grid, maxg: int) -> bool:
    return max(np.asarray(grid).shape) <= maxg
