"""The gesture reader and the driving-hand rule, on synthetic hands (no camera, no MediaPipe)."""
import pytest

from atlas.gestures import GestureReader
from atlas.tracker import pick_driver
from tests.hands import H, W, curled_pinch, hand, synth


def read_for(pts_or_pose, seconds, reader=None, t=0.0):
    r = reader or GestureReader()
    for _ in range(round(seconds * 30)):
        t += 1 / 30
        g = r.read(hand(pts_or_pose) if isinstance(pts_or_pose, str) else pts_or_pose, W, H, t)
    return g


@pytest.mark.parametrize("pose,name", [("open", "open_palm"), ("fist", "fist"), ("point", "point"),
                                       ("peace", "peace"), ("pinch", "pinch")])
def test_each_pose_is_recognised(pose, name):
    assert read_for(pose, 0.5).name == name


def test_one_noisy_frame_changes_nothing():
    r = GestureReader()
    read_for("open", 0.5, r)
    g = r.read(hand("point"), W, H, 0.5 + 1 / 30)       # a single frame of another pose
    assert g.open_palm


def test_no_hand_is_empty():
    g = GestureReader().read(None, W, H, 1.0)
    assert g.hand is None and g.name == "none"


def test_pinch_that_starts_in_a_fist_is_not_a_pinch():
    r = GestureReader()
    read_for("fist", 0.5, r)
    pts = hand("fist")
    pts[4] = pts[8]                                      # thumb on the folded index
    assert not read_for(pts, 0.3, r, t=0.5).pinch


@pytest.mark.parametrize("ratio", [1.15, 1.25, 1.4])
@pytest.mark.parametrize("gap", [0.36, 0.45])
def test_thumb_near_a_half_bent_index_is_not_a_fist(ratio, gap):
    assert not read_for(curled_pinch(ratio, gap), 0.7).fist


def test_curled_pinch_opening_up_is_not_a_fist():
    r, t = GestureReader(), 0.0
    for ratio in [1.05] * 6 + [1.12, 1.18, 1.22, 1.25] + [1.25] * 20:
        t += 1 / 30
        g = r.read(curled_pinch(ratio, 0.03), W, H, t)
    assert not g.fist


def test_near_hand_drives_and_background_hand_does_not():
    near, far = synth("point", (320, 400), 90), synth("open", (100, 200), 15)   # 0.19 vs 0.03 of frame height
    assert pick_driver([near], H) == 0
    assert pick_driver([far], H) is None
    assert pick_driver([far, near], H) == 1
    assert pick_driver([], H) is None
