"""MediaPipe Hand Landmarker wrapper: camera frame in, the driving hand's 21 points out.

Only one hand drives the arm: the largest one in view (the closest to the camera), and only if it is big enough
to be the operator's. Every other hand is returned in `others` so the HUD can draw it faded.
Needs the model file hand_landmarker.task (it ships in the repo root).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

Point = tuple[float, float]
MIN_PALM_FRAC = 0.05   # wrist-to-middle-knuckle under this fraction of the frame height = someone in the background


@dataclass
class TrackResult:
    hand: list[Point] | None = None
    others: list[list[Point]] = field(default_factory=list)


def pick_driver(hands: list[list[Point]], frame_h: int, min_palm_frac: float = MIN_PALM_FRAC) -> int | None:
    """Index of the hand allowed to drive, or None. (Background-hand rule by Victor Isaac.)
    Laptop webcam: a palm is about 0.16 of the frame height at 60 cm and under 0.05 beyond about 2 m. Without
    this, a passer-by's hand took over the moment the operator's hand left the picture."""
    if not hands:
        return None
    size = [math.dist(h[0], h[9]) for h in hands]
    i = max(range(len(hands)), key=size.__getitem__)
    return i if size[i] >= min_palm_frac * frame_h else None


class HandTracker:
    def __init__(self, model_path: str = "hand_landmarker.task"):
        import mediapipe as mp
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision

        self._mp = mp
        opts = vision.HandLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.VIDEO, num_hands=2)
        self._lm = vision.HandLandmarker.create_from_options(opts)
        self._t0 = time.monotonic()
        self._last_ms = -1

    def process(self, frame_bgr) -> TrackResult:
        import cv2
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        ms = max(int((time.monotonic() - self._t0) * 1000), self._last_ms + 1)   # VIDEO mode: strictly increasing
        self._last_ms = ms
        out = self._lm.detect_for_video(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb), ms)
        hands = [[(p.x * w, p.y * h) for p in lm] for lm in out.hand_landmarks]
        i = pick_driver(hands, h)
        if i is None:
            return TrackResult(others=hands)
        return TrackResult(hands[i], hands[:i] + hands[i + 1:])

    def close(self) -> None:
        self._lm.close()
