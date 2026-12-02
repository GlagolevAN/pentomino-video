"""Pentomino packing on the demand grid.

Objective: minimise the squared error between the demand field ``D`` and the
achieved coverage ``C`` (1 where a cell is covered, else 0).  A cell is covered
at most once, so adding a piece changes ``C`` from 0 to 1 on five cells and the
exact change in ``0.5 * sum (D - C)^2`` is

    delta = 2.5 - sum(D over the five cells)

so the gain of a placement is ``sum(D) - 2.5``.  That constant is what protects
dark contours: a piece has to average better than half-white over its cells to
be worth placing, and a piece sitting on a black sliver scores negative.  No
extra penalty term is needed -- it falls out of the objective.

Placement policy is *anchor-first*, not global-max.  Global-max matching pursuit
looks fine on sparse figures but on a dense region every placement ties at the
same score, so the order degenerates into random sequential adsorption, which
saturates at ~60% coverage and leaves a third of the white area as single-cell
static.  Instead we take the topmost-leftmost bright cell that is still
uncovered and choose the best piece *that covers that cell*.  No coverable
bright cell is ever skipped, which keeps dense regions dense, and the choice
among the pieces anchored there is still free, so shapes stay varied.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .shapes import ORIENTATIONS

NEG = -1e9
TIEBREAK = 1e-3

_JITTER_CACHE = {}


@dataclass(frozen=True, slots=True)
class Placement:
    """A piece: orientation index, top-left grid cell, and a render tilt."""

    oi: int
    y: int
    x: int
    rot: float = 0.0


def _hash01(*vals):
    """Stable hash to [0, 1); used to make rotation reproducible per position."""
    h = 0x811C9DC5
    for v in vals:
        h = (h ^ (int(v) & 0xFFFFFFFF)) * 0x01000193
        h &= 0xFFFFFFFF
    return h / 0xFFFFFFFF


def rotation_for(p, seed=0, probability=0.4, lo=-20.0, hi=20.0, step=5.0):
    """Tilt for a piece, derived from its identity and position.

    Deliberately *not* drawn from an RNG stream: a piece that is dropped and
    re-created in the same place must get the same angle, otherwise the mosaic
    flickers every time the churn budget replaces a figure.  Only newly placed
    pieces are decorated; surviving pieces keep the angle they were born with.
    """
    if probability <= 0.0:
        return 0.0
    if _hash01(p.oi + 1, p.y + 101, p.x + 1009, seed) >= probability:
        return 0.0
    n = max(0, int(round((hi - lo) / step)))
    k = min(n, int(_hash01(p.oi + 7, p.y + 13, p.x + 31, seed + 1) * (n + 1)))
    angle = lo + step * k
    return float(angle)


def decorate(pieces, seed=0, probability=0.4, lo=-20.0, hi=20.0, step=5.0):
    """Attach tilts to a batch of new placements."""
    return [
        replace(p, rot=rotation_for(p, seed, probability, lo, hi, step))
        for p in pieces
    ]


def _jitter(oi, shape):
    """Deterministic per-(orientation, offset) noise used only to break ties.

    Every piece covering a uniformly white area scores exactly ``2.5``, and a
    plain ``argmax`` always returns the same orientation -- which produced a
    mosaic of 147 identical F pieces out of 163.  The magnitude is far below any
    real difference in gain, so it only decides between equally good choices.
    """
    key = (oi, shape)
    j = _JITTER_CACHE.get(key)
    if j is None:
        rng = np.random.default_rng(1000 + oi)
        j = (rng.random(shape, dtype=np.float32) * TIEBREAK).astype(np.float32)
        _JITTER_CACHE[key] = j
    return j


class Packer:
    def __init__(self, demand):
        self.demand = np.ascontiguousarray(demand, dtype=np.float32)
        self.gh, self.gw = self.demand.shape
        self.want = self.demand > 0.5

        self.base_stack = np.full(
            (len(ORIENTATIONS), self.gh, self.gw), NEG, dtype=np.float32
        )
        for o in ORIENTATIONS:
            corr = self._correlate(o) - 0.5 * o.area
            corr = corr + _jitter(o.index, corr.shape)
            self.base_stack[o.index, :corr.shape[0], :corr.shape[1]] = corr

        self._build_candidates()

    def _correlate(self, o):
        ah = self.gh - o.h + 1
        aw = self.gw - o.w + 1
        acc = np.zeros((ah, aw), np.float32)
        for dy, dx in o.offsets:
            acc += self.demand[dy:dy + ah, dx:dx + aw]
        return acc

    def _build_candidates(self):
        """Every (orientation, placement offset) pair that covers a given cell."""
        oi, ady, adx, cy, cx = [], [], [], [], []
        for o in ORIENTATIONS:
            for dy, dx in o.offsets:
                oi.append(o.index)
                ady.append(dy)
                adx.append(dx)
                cy.append([oy - dy for oy, _ in o.offsets])
                cx.append([ox - dx for _, ox in o.offsets])
        self.c_oi = np.array(oi, dtype=np.int16)
        self.c_dy = np.array(ady, dtype=np.int16)
        self.c_dx = np.array(adx, dtype=np.int16)
        self.c_cy = np.array(cy, dtype=np.int16)
        self.c_cx = np.array(cx, dtype=np.int16)

    def best_at(self, y, x, free, tau):
        """Index of the best valid candidate anchored at ``(y, x)``, else -1."""
        cy = self.c_cy + y
        cx = self.c_cx + x
        inside = (
            (cy >= 0) & (cy < self.gh) & (cx >= 0) & (cx < self.gw)
        ).all(axis=1)
        if not inside.any():
            return -1
        cells_free = free[np.clip(cy, 0, self.gh - 1),
                          np.clip(cx, 0, self.gw - 1)].all(axis=1)
        valid = inside & cells_free
        if not valid.any():
            return -1

        py = np.clip(y - self.c_dy, 0, self.gh - 1)
        px = np.clip(x - self.c_dx, 0, self.gw - 1)
        score = np.where(valid, self.base_stack[self.c_oi, py, px], NEG)
        j = int(np.argmax(score))
        return j if score[j] >= tau else -1

    def fill(self, free, budget, tau):
        """Anchor-first fill of ``free``; mutates ``free``."""
        need = self.want & free
        ys, xs = np.nonzero(need)
        placed = []
        for y, x in zip(ys.tolist(), xs.tolist()):
            if not free[y, x]:
                continue
            j = self.best_at(y, x, free, tau)
            if j < 0:
                continue
            oi = int(self.c_oi[j])
            py, px = y - int(self.c_dy[j]), x - int(self.c_dx[j])
            for cy, cx in ORIENTATIONS[oi].cells_at(py, px):
                free[cy, cx] = False
            placed.append(Placement(oi, py, px))
            if len(placed) >= budget:
                break
        return placed


def solve(demand, budget=200, tau=0.75):
    """Fill a fresh grid from scratch."""
    packer = Packer(demand)
    gh, gw = demand.shape
    free = np.ones((gh, gw), bool)
    return packer.fill(free, budget, tau)


def occupancy(pieces, gh, gw):
    occ = np.zeros((gh, gw), bool)
    for p in pieces:
        for cy, cx in ORIENTATIONS[p.oi].cells_at(p.y, p.x):
            occ[cy, cx] = True
    return occ
