"""Pieces to a binary canvas.

The gap between figures is a *render* property, not a packing constraint: the
layout tiles the grid tightly, and each piece is then eroded by ``seam`` pixels
before it is stamped down.  Eroding the piece's own union (rather than each of
its cells) leaves interior cell boundaries merged while every boundary between
two different pieces opens by ``2 * seam`` pixels.  The result is pure 0/255
output with no antialiasing.

Pieces may also be rendered at a tilt.  The rotated raster is scaled down just
enough to stay inside the *unrotated* piece's content box, which is what
guarantees a tilt can never make two figures touch -- the neighbour is already
clear by ``2 * seam`` and the tilt only ever shrinks inward.  Rotation uses
nearest-neighbour, so the canvas stays strictly binary.
"""

from __future__ import annotations

import cv2
import numpy as np

from .shapes import ORIENTATIONS


class Renderer:
    def __init__(self, gw, gh, cell, seam, rot_step=5.0, tilt_inset=2):
        if seam < 1:
            raise ValueError("seam must be >= 1 px, otherwise adjacent pieces merge")
        if 2 * seam >= cell:
            raise ValueError(
                f"seam {seam} px is too wide for cell {cell} px: "
                "a one-cell-thick piece would vanish (need 2*seam < cell)"
            )
        self.gw, self.gh, self.cell, self.seam = gw, gh, cell, seam
        self.width, self.height = gw * cell, gh * cell
        self.rot_step = rot_step
        self.tilt_inset = tilt_inset
        self._tilted = {}

        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * seam + 1, 2 * seam + 1)
        )
        self.bitmaps = []
        self.safe = []
        inset_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * tilt_inset + 1, 2 * tilt_inset + 1)
        )
        for o in ORIENTATIONS:
            union = np.zeros((o.h * cell, o.w * cell), np.uint8)
            for dy, dx in o.offsets:
                union[dy * cell:(dy + 1) * cell, dx * cell:(dx + 1) * cell] = 255
            # Pad before eroding: cv2's default border value is +inf, so an
            # object touching the image border is not eroded at all.  Without
            # the pad, pieces that fill their bbox keep their bbox edge and
            # neighbouring pieces merge.
            p = seam
            m = cv2.copyMakeBorder(union, p, p, p, p, cv2.BORDER_CONSTANT, value=0)
            m = cv2.erode(m, kernel)
            m = m[p:p + o.h * cell, p:p + o.w * cell]
            if not m.any():
                raise ValueError(f"piece {o} erodes to nothing at seam {seam}")
            self.bitmaps.append(m)
            q = max(1, tilt_inset)
            safe = cv2.copyMakeBorder(union, q, q, q, q, cv2.BORDER_CONSTANT, value=0)
            safe = cv2.erode(safe, inset_kernel)
            self.safe.append(safe[q:q + o.h * cell, q:q + o.w * cell])

    def _tilt(self, m, safe, degrees):
        """Rotate about the content centre, then clip to the piece's own cells.

        Clipping is what makes a tilt safe.  Every other piece is at least
        ``seam`` px inside its own cells, and cell sets are disjoint, so any
        pixel that stays within this piece's cells is at least ``seam`` px from
        a neighbour.  Shrinking the rotated shape to fit its *eroded* footprint
        instead would cost ~90% of its area -- the eroded skeleton of a
        pentomino is far too thin to contain a rotated copy of itself.

        Fitting the rotated bitmap into its axis-aligned bounding box is *not*
        enough: adjacent pieces interlock through the notches inside each
        other's bboxes, so a bbox-safe tilt can still close a gap that the
        unrotated layout kept open.  Measured: 480 pieces rendered as 364 blobs.
        """
        ys, xs = np.nonzero(m)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        crop = m[y0:y1, x0:x1]
        h, w = crop.shape

        side = int(np.ceil(np.hypot(h, w))) + 2
        square = np.zeros((side, side), np.uint8)
        oy, ox = (side - h) // 2, (side - w) // 2
        square[oy:oy + h, ox:ox + w] = crop

        mat = cv2.getRotationMatrix2D((side / 2.0 - 0.5, side / 2.0 - 0.5),
                                      degrees, 1.0)
        rot = cv2.warpAffine(square, mat, (side, side),
                             flags=cv2.INTER_NEAREST, borderValue=0)

        out = np.zeros_like(m)
        ty, tx = y0 - oy, x0 - ox
        sy, sx = max(0, -ty), max(0, -tx)
        dy, dx = max(0, ty), max(0, tx)
        hh = min(rot.shape[0] - sy, out.shape[0] - dy)
        ww = min(rot.shape[1] - sx, out.shape[1] - dx)
        if hh > 0 and ww > 0:
            out[dy:dy + hh, dx:dx + ww] = rot[sy:sy + hh, sx:sx + ww]
        out &= safe
        return out if out.any() else m

    def bitmap(self, oi, rot=0.0):
        if not rot:
            return self.bitmaps[oi]
        key = (oi, int(round(rot / self.rot_step)))
        bm = self._tilted.get(key)
        if bm is None:
            bm = self._tilt(self.bitmaps[oi], self.safe[oi],
                            key[1] * self.rot_step)
            self._tilted[key] = bm
        return bm

    def frame(self, pieces):
        canvas = np.zeros((self.height, self.width), np.uint8)
        c = self.cell
        for p in pieces:
            bm = self.bitmap(p.oi, p.rot)
            y0, x0 = p.y * c, p.x * c
            canvas[y0:y0 + bm.shape[0], x0:x0 + bm.shape[1]] |= bm
        return canvas

    def count_components(self, canvas):
        """Connected white blobs; equals the piece count iff nothing touches."""
        n, _ = cv2.connectedComponents(canvas, connectivity=8)
        return n - 1
