"""Procedural ARC-style task generator.

Each task is a single latent *rule* (drawn from a family with random parameters)
applied to several random input grids.  This gives the Latent Program Network an
effectively unlimited stream of tasks that share structure with real ARC tasks,
so the encoder learns to *infer a rule from demonstrations* and the decoder
learns to *execute* it.  The real ARC samples are used only for held-out
evaluation, never for training, so numbers are not inflated.
"""
from __future__ import annotations

import numpy as np

from .grids import NUM_COLORS, fits


def _rand_grid(rng, lo=2, hi=6, density=0.55, ncolors=4):
    h = int(rng.integers(lo, hi + 1))
    w = int(rng.integers(lo, hi + 1))
    palette = rng.choice(np.arange(1, NUM_COLORS), size=min(ncolors, NUM_COLORS - 1),
                         replace=False)
    g = np.zeros((h, w), dtype=np.int64)
    mask = rng.random((h, w)) < density
    g[mask] = palette[rng.integers(len(palette), size=mask.sum())]
    return g


# -- individual rule families -------------------------------------------------

def _color_map(rng):
    perm = np.arange(NUM_COLORS)
    body = perm[1:].copy(); rng.shuffle(body); perm[1:] = body
    return ("color_map", lambda g: perm[g], dict(lo=2, hi=6))


def _geom(rng):
    op = rng.choice(["rot90", "rot180", "rot270", "fliph", "flipv", "transpose"])
    import numpy as _np
    fns = {
        "rot90": lambda g: _np.rot90(g, 1).copy(),
        "rot180": lambda g: _np.rot90(g, 2).copy(),
        "rot270": lambda g: _np.rot90(g, 3).copy(),
        "fliph": lambda g: g[:, ::-1].copy(),
        "flipv": lambda g: g[::-1, :].copy(),
        "transpose": lambda g: g.T.copy(),
    }
    return ("geom_" + op, fns[op], dict(lo=2, hi=6))


def _mirror_v(rng):
    return ("mirror_v", lambda g: np.vstack([g, g[::-1, :]]), dict(lo=2, hi=5))


def _mirror_h(rng):
    return ("mirror_h", lambda g: np.hstack([g, g[:, ::-1]]), dict(lo=2, hi=5))


def _tile(rng):
    a = int(rng.integers(1, 4)); b = int(rng.integers(1, 4))
    if a == 1 and b == 1:
        a = 2
    return (f"tile_{a}x{b}", lambda g: np.tile(g, (a, b)), dict(lo=2, hi=4))


def _recolor_one(rng):
    src = int(rng.integers(1, NUM_COLORS)); dst = int(rng.integers(1, NUM_COLORS))

    def fn(g):
        out = g.copy(); out[g == src] = dst; return out
    return (f"recolor_{src}->{dst}", fn, dict(lo=2, hi=6))


def _gravity(rng):
    def fn(g):
        out = np.zeros_like(g)
        for c in range(g.shape[1]):
            col = g[:, c]
            nz = col[col != 0]
            out[g.shape[0] - len(nz):, c] = nz
        return out
    return ("gravity_down", fn, dict(lo=3, hi=6))


def _border(rng):
    c = int(rng.integers(1, NUM_COLORS))

    def fn(g):
        out = g.copy()
        out[0, :] = c; out[-1, :] = c; out[:, 0] = c; out[:, -1] = c
        return out
    return (f"border_{c}", fn, dict(lo=3, hi=6))


def _shift(rng):
    dr = int(rng.integers(-1, 2)); dc = int(rng.integers(-1, 2))
    if dr == 0 and dc == 0:
        dc = 1
    return (f"shift_{dr}_{dc}", lambda g: np.roll(np.roll(g, dr, 0), dc, 1),
            dict(lo=3, hi=6))


def _identity(rng):
    return ("identity", lambda g: g.copy(), dict(lo=2, hi=6))


def _crop_tl(rng):
    def fn(g):
        h, w = g.shape
        return g[: max(1, h // 2), : max(1, w // 2)].copy()
    return ("crop_tl", fn, dict(lo=4, hi=8))


def _swap_colors(rng):
    a = int(rng.integers(1, NUM_COLORS)); b = int(rng.integers(1, NUM_COLORS))
    if a == b:
        b = 1 + (a % (NUM_COLORS - 1))

    def fn(g):
        o = g.copy(); o[g == a] = b; o[g == b] = a; return o
    return f"swap_{a}_{b}", fn, dict(lo=2, hi=6)


def _replace_bg(rng):
    c = int(rng.integers(1, NUM_COLORS))

    def fn(g):
        o = g.copy(); o[g == 0] = c; return o
    return f"replacebg_{c}", fn, dict(lo=2, hi=6)


def _scale2(rng):
    return "scale2", (lambda g: np.kron(g, np.ones((2, 2), dtype=np.int64))), dict(lo=2, hi=4)


def _quad_symmetry(rng):
    def fn(g):
        top = np.hstack([g, g[:, ::-1]])
        return np.vstack([top, top[::-1, :]])
    return "quad_sym", fn, dict(lo=2, hi=4)


def _symmetrize_h(rng):
    def fn(g):
        m = g[:, ::-1]; o = g.copy(); o[o == 0] = m[o == 0]; return o
    return "symmetrize_h", fn, dict(lo=2, hi=6)


def _crop_content(rng):
    def fn(g):
        nz = np.argwhere(g != 0)
        if nz.size == 0:
            return g.copy()
        (r0, c0), (r1, c1) = nz.min(0), nz.max(0)
        return g[r0:r1 + 1, c0:c1 + 1].copy()
    return "crop_content", fn, dict(lo=4, hi=8)


def _pad_border(rng):
    c = int(rng.integers(1, NUM_COLORS))
    return f"pad_{c}", (lambda g: np.pad(g, 1, constant_values=c)), dict(lo=2, hi=6)


def _stretch_v(rng):
    return "stretch_v", (lambda g: np.repeat(g, 2, axis=0)), dict(lo=2, hi=5)


def _fill_majority(rng):
    def fn(g):
        nz = g[g != 0]
        if nz.size == 0:
            return g.copy()
        vals, counts = np.unique(nz, return_counts=True)
        return np.full_like(g, int(vals[counts.argmax()]))
    return "fill_majority", fn, dict(lo=2, hi=6)


def _shift_fill(rng):
    dr = int(rng.integers(-1, 2)); dc = int(rng.integers(-1, 2))
    if dr == 0 and dc == 0:
        dc = 1

    def fn(g):
        o = np.zeros_like(g); h, w = g.shape
        for r in range(h):
            for c in range(w):
                nr, nc = r + dr, c + dc
                if 0 <= nr < h and 0 <= nc < w:
                    o[nr, nc] = g[r, c]
        return o
    return f"shiftfill_{dr}_{dc}", fn, dict(lo=3, hi=6)


FAMILIES = [_color_map, _geom, _mirror_v, _mirror_h, _tile, _recolor_one,
            _gravity, _border, _shift, _identity, _crop_tl,
            _swap_colors, _replace_bg, _scale2, _quad_symmetry, _symmetrize_h,
            _crop_content, _pad_border, _stretch_v, _fill_majority, _shift_fill]


def sample_task(rng, maxg: int, n_demos: int = 3):
    """Sample one task: ``n_demos`` demonstration pairs plus one test pair."""
    for _ in range(20):
        name, fn, cfg = FAMILIES[rng.integers(len(FAMILIES))](rng)
        pairs = []
        ok = True
        for _ in range(n_demos + 1):
            g = _rand_grid(rng, cfg["lo"], cfg["hi"])
            try:
                o = np.asarray(fn(g), dtype=np.int64)
            except Exception:
                ok = False; break
            if not (fits(g, maxg) and fits(o, maxg)) or o.size == 0:
                ok = False; break
            pairs.append((g, o))
        if ok and len(pairs) == n_demos + 1:
            return {"family": name, "train": pairs[:-1], "test": [pairs[-1]]}
    # fallback: identity task
    g = _rand_grid(rng, 2, 4)
    return {"family": "identity", "train": [(g, g.copy())] * n_demos,
            "test": [(g, g.copy())]}
