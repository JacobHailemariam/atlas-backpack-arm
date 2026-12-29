"""GestureReader: one hand's 21 points in, one GestureFrame out, every camera frame.

Per frame: smooth the points (1-euro), measure the thumb-index gap (pinch, with hysteresis), classify the pose
(handpose.PoseTracker), and tell an open palm from a fist by how open the fingers are. Every threshold is
relative to palm size, so the distance to the camera doesn't matter. Geometry only: no training, no network.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from . import handpose as HP

THUMB_TIP, INDEX_TIP = 4, 8
PINCH_ON = 0.33        # thumb-index gap / palm size below this = pinching ...
PINCH_OFF = 0.46       # ... and it stays pinching until the gap is above this
FIST_OPENNESS = 0.15   # a "palm" pose with openness below this ...
FIST_MAX_RATIO = 1.10  # ... and every finger fully folded is a fist. (A curled pinch has a half-bent index, ~1.2+.)
OPEN_ON, OPEN_OFF = 0.80, 0.30   # openness to count as an open palm, and to stop counting as one

Point = tuple[float, float]


@dataclass
class GestureFrame:
    hand: list[Point] | None = None   # smoothed points, pixels
    norm: Point | None = None         # index fingertip in 0..1 frame coordinates (x right, y down)
    pose: str | None = None           # palm | point | pinch | peace (confirmed)
    pinch: bool = False               # confirmed pinch pose
    pinch_held: bool = False          # thumb still on the finger (hysteresis on the gap, no confirm delay)
    point: bool = False
    peace: bool = False
    open_palm: bool = False
    fist: bool = False

    @property
    def name(self) -> str:
        for n in ("pinch", "fist", "peace", "point", "open_palm"):
            if getattr(self, n):
                return n
        return "hand" if self.hand else "none"


class GestureReader:
    def __init__(self):
        self.poses = HP.PoseTracker()
        self.smooth = HP.OneEuro(min_cutoff=1.0, beta=0.01)
        self._pinched = False
        self._open = False

    def read(self, hand: list[Point] | None, frame_w: int, frame_h: int, t: float) -> GestureFrame:
        if hand is None or len(hand) < 21:
            self._pinched = self._open = False
            self.poses.reset()
            self.smooth.reset()
            return GestureFrame()
        pts = [(float(x), float(y)) for x, y in self.smooth(hand[:21], t)]
        tip = pts[INDEX_TIP]
        g = GestureFrame(hand=pts, norm=(tip[0] / frame_w, tip[1] / frame_h))

        gap = math.dist(pts[THUMB_TIP], tip) / HP.palm_size(pts)
        self._pinched = gap < (PINCH_OFF if self._pinched else PINCH_ON)
        g.pinch_held = self._pinched

        g.pose = self.poses.update(pts, self._pinched, t)
        openness = HP.openness(pts)
        g.fist = g.pose == "palm" and openness < FIST_OPENNESS and max(HP.ratios(pts)) <= FIST_MAX_RATIO
        self._open = g.pose == "palm" and openness > (OPEN_OFF if self._open else OPEN_ON)
        g.open_palm = self._open
        g.pinch, g.point, g.peace = g.pose == "pinch", g.pose == "point", g.pose == "peace"
        return g
