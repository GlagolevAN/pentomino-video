"""Frame to demand field.

The demand field ``D`` lives on the coarse placement grid: cell ``(y, x)`` of
``D`` says how much white ink should end up there, in ``[0, 1]``.  Everything
downstream only ever looks at this grid, which is what keeps the piece search
cheap and, more importantly, stable: a 1-cell jitter in the source of a 16 px
cell is invisible.
"""

from __future__ import annotations

import cv2
import numpy as np


def to_grid(gray, gw, gh, gamma=1.4, stretch=True):
    """Downsample a grayscale frame to the ``gh x gw`` demand grid."""
    small = cv2.resize(gray, (gw, gh), interpolation=cv2.INTER_AREA)
    d = small.astype(np.float32) / 255.0
    if stretch:
        lo = float(np.percentile(d, 3))
        hi = float(np.percentile(d, 97))
        if hi - lo > 0.18:
            d = np.clip((d - lo) / (hi - lo), 0.0, 1.0)
    if gamma != 1.0:
        d = np.power(d, gamma)
    return d


def decide_invert(d, deadband=0.04, previous=False):
    """Should the field be inverted so that the minority becomes the figures?

    Returns the new inversion state.  Inside the deadband the previous decision
    is kept, which stops 50/50 frames from flickering polarity.
    """
    m = float(d.mean())
    if m > 0.5 + deadband:
        return True
    if m < 0.5 - deadband:
        return False
    return previous


class PolarityTracker:
    """Per-frame polarity decision with hysteresis.

    ``keep``   -- tile the bright areas, whatever they happen to be.
    ``auto``   -- invert frames that are majority-bright, so the figures are
                  always the minority (silhouette) region.
    ``invert`` -- force inversion.
    """

    def __init__(self, mode="keep", deadband=0.04):
        if mode not in ("keep", "auto", "invert"):
            raise ValueError(f"unknown polarity mode {mode!r}")
        self.mode = mode
        self.deadband = deadband
        self.inverted = mode == "invert"

    def update(self, d):
        """Returns ``(field, flipped)``; ``flipped`` asks the caller to reset EMA."""
        if self.mode == "keep":
            return d, False
        if self.mode == "invert":
            return 1.0 - d, False
        new = decide_invert(d, self.deadband, self.inverted)
        flipped = new != self.inverted
        self.inverted = new
        return (1.0 - d if new else d), flipped


class Smoothed:
    """Exponential moving average of the demand field, in time."""

    def __init__(self, alpha=0.6):
        self.alpha = alpha
        self.value = None

    def reset(self):
        self.value = None

    def __call__(self, d):
        if self.value is None:
            self.value = d.copy()
        else:
            self.value = self.alpha * d + (1.0 - self.alpha) * self.value
        return self.value
