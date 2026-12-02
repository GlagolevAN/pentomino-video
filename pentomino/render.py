"""Pieces to a binary canvas.

The gap between figures is a *render* property, not a packing constraint: the
layout tiles the grid tightly, and each piece is then eroded by ``seam`` pixels
before it is stamped down.  Eroding the piece's own union (rather than each of
its cells) leaves interior cell boundaries merged while every boundary between
two different pieces opens up by ``2 * seam`` pixels.  The result is pure
0/255 output with no antialiasing.
"""

from __future__ import annotations

import cv2
import numpy as np

from .shapes import ORIENTATIONS


class Renderer:
    def __init__(self, gw, gh, cell, seam):
        if seam < 1:
            raise ValueError("seam must be >= 1 px, otherwise adjacent pieces merge")
        if 2 * seam >= cell:
            raise ValueError(
                f"seam {seam} px is too wide for cell {cell} px: "
                "a one-cell-thick piece would vanish (need 2*seam < cell)"
            )
        self.gw, self.gh, self.cell, self.seam = gw, gh, cell, seam
        self.width, self.height = gw * cell, gh * cell

        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * seam + 1, 2 * seam + 1)
        )
        self.bitmaps = []
        for o in ORIENTATIONS:
            m = np.zeros((o.h * cell, o.w * cell), np.uint8)
            for dy, dx in o.offsets:
                m[dy * cell:(dy + 1) * cell, dx * cell:(dx + 1) * cell] = 255
            # Pad before eroding: cv2's default border value is +inf, so an
            # object touching the image border is not eroded at all.  Without
            # the pad, pieces that fill their bbox keep their bbox edge and
            # neighbouring pieces merge.
            p = seam
            m = cv2.copyMakeBorder(m, p, p, p, p, cv2.BORDER_CONSTANT, value=0)
            m = cv2.erode(m, kernel)
            m = m[p:p + o.h * cell, p:p + o.w * cell]
            if not m.any():
                raise ValueError(f"piece {o} erodes to nothing at seam {seam}")
            self.bitmaps.append(m)

    def frame(self, pieces):
        canvas = np.zeros((self.height, self.width), np.uint8)
        c = self.cell
        for p in pieces:
            bm = self.bitmaps[p.oi]
            y0, x0 = p.y * c, p.x * c
            canvas[y0:y0 + bm.shape[0], x0:x0 + bm.shape[1]] |= bm
        return canvas

    def count_components(self, canvas):
        """Connected white blobs; equals the piece count iff nothing touches."""
        n, _ = cv2.connectedComponents(canvas, connectivity=8)
        return n - 1
