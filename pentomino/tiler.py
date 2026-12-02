"""Temporal evolution of the piece set.

The requirement is "most figures stay put except where the picture moved".  That
is enforced structurally rather than by tuning a per-frame similarity threshold:

1. every existing piece is scored by how white its own five cells still are;
2. pieces below ``keep_fit`` are dropped, but only as fast as a *change budget*
   allows -- a token bucket that refills at ``churn * budget`` per frame and
   accumulates up to ``credit_max`` frames' worth;
3. the tokens that remain are spent on new placements, anchored on the cells
   that lost their piece.

So a frame can never rearrange more than a bounded share of the mosaic, no
matter how violently the source changes; a hard edit becomes a dissolve over a
handful of frames rather than a jump.  When survival collapses (fewer than
``1 - burst_frac`` of the pieces still fit), the refill rate jumps to ``burst``
so a scene change resolves in a few frames instead of half a second.

The budget is tied to the *piece budget*, not to the current piece count.  A
percentage of the current count starves small sets: with one piece on screen,
``round(0.06 * 1)`` is 1, so every frame would drop the only piece and re-add
one, and the set could never grow.

There is deliberately no cut detector.  On this source, frame-to-frame
difference is dominated by fast motion and flashes (median diff over the whole
video is ~0.10, so any sane cut threshold fires on half the frames), while the
fit test above is a direct read on "did the piece still belong there".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .pack import Packer, Placement, decorate, occupancy, solve
from .shapes import ORIENTATIONS


@dataclass(frozen=True)
class StepInfo:
    kept: int
    dropped: int
    added: int
    moved: float

    @property
    def churn(self):
        return self.moved


class Tiler:
    def __init__(
        self,
        budget=200,
        tau=0.75,
        keep_fit=0.5,
        churn=0.06,
        burst=0.35,
        burst_frac=0.55,
        credit_max=1.0,
        grow=0.25,
        rot=0.4,
        rot_range=20.0,
        rot_step=5.0,
        seed=0,
    ):
        for name, value in (("churn", churn), ("burst", burst),
                            ("burst_frac", burst_frac)):
            if not 0.0 < value <= 1.0:
                raise ValueError(f"{name} must be in (0, 1]")
        self.budget = budget
        self.tau = tau
        self.keep_fit = keep_fit
        self.churn = churn
        self.burst = burst
        self.burst_frac = burst_frac
        self.credit_max = credit_max
        self.grow = grow
        self.rot = rot
        self.rot_range = rot_range
        self.rot_step = rot_step
        self.seed = seed
        self.credit = 0.0
        self.pieces: list[Placement] = []

    def decorate(self, pieces):
        """Tilt newly placed pieces only; survivors keep the angle they were born with."""
        return decorate(pieces, self.seed, self.rot,
                        -self.rot_range, self.rot_range, self.rot_step)

    def reset(self):
        self.pieces = []
        self.credit = 0.0

    def fit(self, demand, p):
        o = ORIENTATIONS[p.oi]
        total = 0.0
        for cy, cx in o.cells_at(p.y, p.x):
            total += demand[cy, cx]
        return total / o.area

    def step(self, demand):
        gh, gw = demand.shape

        if not self.pieces:
            new = self.decorate(solve(demand, budget=self.budget, tau=self.tau))
            self.pieces = new
            self.credit = 0.0
            return new, StepInfo(0, 0, len(new), 1.0)

        n = len(self.pieces)
        fits = np.array([self.fit(demand, p) for p in self.pieces])
        order = np.argsort(-fits)
        eligible = [int(i) for i in order if fits[i] >= self.keep_fit]

        rate = self.burst if len(eligible) < n * (1.0 - self.burst_frac) else self.churn
        self.credit = min(self.credit_max, self.credit + rate)
        drop_budget = int(self.credit * n)
        if drop_budget:
            self.credit -= drop_budget / n

        keep_ids = eligible[: max(1, n - drop_budget)]
        alive = [self.pieces[i] for i in keep_ids]
        dropped = n - len(alive)

        free = ~occupancy(alive, gh, gw)
        grow_budget = min(self.budget - len(alive),
                          max(2, int(self.grow * self.budget)))
        added = []
        if grow_budget > 0:
            added = self.decorate(Packer(demand).fill(free, grow_budget, self.tau))

        self.pieces = alive + added
        moved = dropped / max(1, n)
        return self.pieces, StepInfo(len(alive), dropped, len(added), moved)
