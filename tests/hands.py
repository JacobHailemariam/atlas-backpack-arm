"""Test helpers: synthetic 21-point hands, a fake clock, and a rig that feeds hands through reader + controller.

synth() is adapted from JAMES (james_core/handpose.py), MIT, Chintha Victor Isaac.
"""
from __future__ import annotations

import math

import numpy as np

from atlas.controller import ArmController
from atlas.gestures import GestureReader
from atlas.handpose import FINGERS
from atlas.link import PrintLink

W, H = 640, 480

# finger: knuckle (x, y) in palm units (wrist at 0, middle knuckle at (0, -1)), lean in degrees, segment lengths
_HAND = (((-0.30, -0.93), -8, (0.42, 0.25, 0.20)),
         ((-0.05, -1.00), 0, (0.47, 0.29, 0.20)),
         ((0.18, -0.95), 7, (0.43, 0.27, 0.19)),
         ((0.38, -0.83), 15, (0.33, 0.20, 0.17)))
POSES = {   # curl per finger (0 straight .. 1 folded), spread, thumb: out | across | pinch
    "open": ((0, 0, 0, 0), 1.35, "out"),
    "fist": ((1, 1, 1, 1), 0.8, "across"),
    "point": ((0, 1, 1, 1), 0.8, "across"),
    "peace": ((0, 0, 1, 1), 2.2, "across"),
    "pinch": ((0.45, 0.55, 0.65, 0.75), 1.0, "pinch"),
}


def synth(pose: str, wrist=(320, 400), size: float = 120) -> list[tuple[float, float]]:
    """A right hand, palm to the camera, fingers up, in `pose`, with the wrist at `wrist` and the
    wrist-to-middle-knuckle length `size` pixels. Bent finger segments look shorter, as seen from the front."""
    curls, spread, thumb = POSES[pose]
    pts = [np.zeros(2)] * 21
    for (knuckle, lean, lengths), curl, (m, p, t) in zip(_HAND, curls, FINGERS):
        f = [np.array(knuckle, float)]
        d = math.radians(lean * spread)
        up, phi = np.array([math.sin(d), -math.cos(d)]), 0.0
        for length, k in zip(lengths, (85, 100, 70)):
            phi += math.radians(k * curl)
            f.append(f[-1] + up * length * math.cos(phi))
        pts[m], pts[p], pts[p + 1], pts[t] = f
    pts[1], pts[2] = np.array([-0.25, -0.22]), np.array([-0.45, -0.45])
    if thumb == "out":
        pts[3], pts[4] = np.array([-0.62, -0.64]), np.array([-0.76, -0.82])
    elif thumb == "across":
        pts[3], pts[4] = np.array([-0.38, -0.66]), np.array([-0.12, -0.70])
    else:                                             # pinch: the thumb tip meets the index tip
        pts[4] = pts[8] + np.array([-0.04, 0.03])
        pts[3] = (pts[2] + pts[4]) / 2 + np.array([-0.08, 0.0])
    return [(float(q[0] * size + wrist[0]), float(q[1] * size + wrist[1])) for q in pts]


def hand(pose, x=320, y=400, size=120):
    return synth(pose, (x, y), size)


def curled_pinch(index_ratio=1.18, gap=0.03):
    """Middle/ring/pinky folded, index bent to `index_ratio` (tip/knuckle distance), thumb tip `gap` palm sizes
    from the index tip. The shape that used to read as a fist and send STOP."""
    pts = [np.array(p, float) for p in hand("fist")]
    w, k = pts[0], pts[5]
    d = pts[8] - w
    pts[8] = w + d / np.linalg.norm(d) * math.dist(w, k) * index_ratio
    pts[7] = (pts[8] + pts[6]) / 2
    pts[4] = pts[8] + np.array([-1.0, 0.0]) * gap * math.dist(pts[0], pts[9])
    return [(float(x), float(y)) for x, y in pts]


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class Rig:
    """A GestureReader and an ArmController on a fake clock, writing to a PrintLink."""

    def __init__(self):
        self.clock = Clock()
        self.link = PrintLink(quiet=True)
        self.reader = GestureReader()
        self.arm = ArmController(self.link, clock=self.clock)

    def feed(self, pose, seconds, dt=1 / 30, **where):
        """Show `pose` (a name, a list of 21 points, or None for no hand) for `seconds` at 30 fps."""
        g = None
        for _ in range(round(seconds / dt)):
            self.clock.t += dt
            pts = hand(pose, **where) if isinstance(pose, str) else pose
            g = self.reader.read(pts, W, H, self.clock.t)
            self.arm.update(g)
        return g

    def armed(self):
        self.feed("open", 1.5)
        assert self.arm.armed
        return self
