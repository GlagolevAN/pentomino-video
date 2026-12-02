"""The twelve free pentominoes and their 63 fixed orientations.

A free pentomino is a shape up to rotation and reflection: there are twelve.
A fixed orientation is a concrete cell set: 63 of them, counting reflections as
distinct. Pieces are cell sets, so a placement is a 5-cell vote on the demand
field, and two pieces may never share a cell.
"""

from __future__ import annotations

import numpy as np

GLYPHS = {
    "F": (".XX", "XX.", ".X."),
    "I": ("X", "X", "X", "X", "X"),
    "L": ("X", "X", "X", "XX"),
    "N": ("..XX", "XXX."),
    "P": ("XX", "XX", "X."),
    "T": ("XXX", ".X.", ".X."),
    "U": ("X.X", "XXX"),
    "V": ("X..", "X..", "XXX"),
    "W": ("X..", "XX.", ".XX"),
    "X": (".X.", "XXX", ".X."),
    "Y": (".X", "XX", ".X", ".X"),
    "Z": ("XX.", ".X.", ".XX"),
}


def _parse(rows):
    return frozenset(
        (r, c) for r, row in enumerate(rows) for c, ch in enumerate(row) if ch == "X"
    )


def _normalise(cells):
    r0 = min(r for r, _ in cells)
    c0 = min(c for _, c in cells)
    return frozenset((r - r0, c - c0) for r, c in cells)


def _rotate(cells):
    # clockwise on screen coordinates: row grows down, column grows right
    return frozenset((c, -r) for r, c in cells)


def _reflect(cells):
    return frozenset((r, -c) for r, c in cells)


def _variant(cells, k):
    out = _reflect(cells) if k >= 4 else cells
    for _ in range(k % 4):
        out = _rotate(out)
    return _normalise(out)


class Orientation:
    """One concrete shape: a normalised set of five cells."""

    __slots__ = ("shape", "variant", "offsets", "h", "w", "index", "_kernel")

    def __init__(self, shape, variant, cells, index):
        self.shape = shape
        self.variant = variant
        self.offsets = tuple(sorted(cells))
        self.h = 1 + max(r for r, _ in cells)
        self.w = 1 + max(c for _, c in cells)
        self.index = index
        self._kernel = None

    @property
    def area(self):
        return len(self.offsets)

    def cells_at(self, y, x):
        return [(y + dy, x + dx) for dy, dx in self.offsets]

    def kernel(self):
        if self._kernel is None:
            k = np.zeros((self.h, self.w), np.float32)
            for dy, dx in self.offsets:
                k[dy, dx] = 1.0
            self._kernel = k
        return self._kernel

    def __repr__(self):
        return f"<{self.shape}{self.variant}>"


def _build():
    orientations = []
    per_shape = {}
    for name, rows in GLYPHS.items():
        base = _normalise(_parse(rows))
        if len(base) != 5:
            raise ValueError(f"{name} is not a pentomino: {len(base)} cells")
        seen = {}
        for k in range(8):
            cells = _variant(base, k)
            if cells not in seen:
                seen[cells] = len(seen)
        group = []
        for cells, variant in seen.items():
            o = Orientation(name, variant, cells, len(orientations))
            orientations.append(o)
            group.append(o)
        per_shape[name] = group
    return orientations, per_shape


ORIENTATIONS, SHAPES = _build()

if len(ORIENTATIONS) != 63:
    raise AssertionError(f"expected 63 fixed pentominoes, got {len(ORIENTATIONS)}")
if len(SHAPES) != 12:
    raise AssertionError(f"expected 12 free pentominoes, got {len(SHAPES)}")
