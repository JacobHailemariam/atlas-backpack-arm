# Adapted from JAMES (james_core/handpose.py and james_core/motion.py), MIT, Chintha Victor Isaac.
# Trimmed to the parts Atlas uses; the logic is unchanged.
"""Hand geometry from 21 MediaPipe points: finger ratios, openness, a pose tracker, and the 1-euro filter.

Every measure is a ratio of distances inside the hand, so it does not change with how far the hand is from the
camera. The finger measure is wrist-to-tip over wrist-to-knuckle: about 1.9 for a straight finger, about 0.8 to
1.0 for a finger folded into a fist.
"""
from __future__ import annotations

import math

import numpy as np

WRIST = 0
FINGERS = ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20))     # (knuckle, middle joint, tip): index..pinky

FIST_RATIO = 1.05        # ratio at or below this: the finger is fully folded (openness 0)
OPEN_RATIO = 1.75        # at or above this: fully straight (openness 1)
UP_ON, UP_OFF = 1.50, 1.38   # a finger counts as "up" above UP_ON and stays up until it drops below UP_OFF
DOWN = 1.30              # a finger counts as "down" below this
PINCH_MIN_INDEX = 1.12   # a pinch needs the index half out: in a fist the thumb also touches the index
PEACE_SPREAD = 0.22      # index and middle tips at least this far apart (x palm size) for a V
CONFIRM_S = {"palm": 0.10, "point": 0.12, "pinch": 0.05, "peace": 0.15}


def palm_size(pts) -> float:
    return math.dist(pts[0], pts[9]) or 1.0


def ratios(pts) -> list[float]:
    w = pts[WRIST]
    return [math.dist(w, pts[t]) / max(math.dist(w, pts[k]), 1e-6) for k, _, t in FINGERS]


def openness(pts) -> float:
    """0.0 fist .. 1.0 open hand: the mean over the four fingers."""
    return float(np.mean([min(1.0, max(0.0, (r - FIST_RATIO) / (OPEN_RATIO - FIST_RATIO))) for r in ratios(pts)]))


class PoseTracker:
    """palm | point | pinch | peace for one hand, frame by frame. "palm" covers open, half open and fist.

    Each finger has hysteresis, and a new pose must be seen for CONFIRM_S before it replaces the current one,
    so one noisy frame changes nothing."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.pose: str | None = None
        self._cand, self._cand_t = None, 0.0
        self._up = [False] * 4
        self._carried = False             # a pinch that began in a fist: ignored until it ends

    def classify(self, pts, pinching: bool) -> str:
        r = ratios(pts)
        for i, v in enumerate(r):
            self._up[i] = v > (UP_OFF if self._up[i] else UP_ON)
        up, down = self._up, [v < DOWN for v in r]
        # Opening a fist, the thumb still touches the index. A pinch that began with the index folded is not a
        # pinch until it is released, so curling the hand never closes the claw by accident.
        self._carried = pinching and (self._carried or r[0] <= PINCH_MIN_INDEX)
        if pinching and not self._carried:
            return "pinch"
        if up[0] and up[1] and down[2] and down[3] and math.dist(pts[8], pts[12]) > PEACE_SPREAD * palm_size(pts):
            return "peace"
        if up[0] and not up[1] and down[1] and down[2] and down[3]:
            return "point"
        return "palm"

    def update(self, pts, pinching: bool, now: float) -> str:
        raw = self.classify(pts, pinching)
        if raw == self.pose:
            self._cand = None
            return self.pose
        if raw != self._cand:
            self._cand, self._cand_t = raw, now
        if self.pose is None or now - self._cand_t >= CONFIRM_S[raw] - 1e-9:
            self.pose, self._cand = raw, None
        return self.pose


class OneEuro:
    """1-euro filter (Casiez, Roussel, Vogel, CHI 2012) over an array of points. Time in seconds.

    Heavy smoothing when the points move slowly, almost none when they move fast: a still hand is steady and a
    moving hand does not lag. min_cutoff: smoothing at rest (lower = steadier). beta: how fast smoothing falls
    away with speed (higher = less lag)."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.01, d_cutoff: float = 1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    @staticmethod
    def _alpha(cutoff, dt: float):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self):
        self.x = self.dx = self.t = None

    def __call__(self, x, t: float) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if self.x is None or self.x.shape != x.shape:
            self.x, self.dx, self.t = x.copy(), np.zeros_like(x), t
            return x.copy()
        dt = max(t - self.t, 1e-3)
        self.t = t
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx = a_d * ((x - self.x) / dt) + (1 - a_d) * self.dx
        speed = np.linalg.norm(self.dx, axis=-1, keepdims=True)       # px/s per point
        a = self._alpha(self.min_cutoff + self.beta * speed, dt)
        self.x = a * x + (1 - a) * self.x
        return self.x.copy()
