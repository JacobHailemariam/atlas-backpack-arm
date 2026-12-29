"""ArmController: safety, the joystick, the claw, presets and the send rate. Synthetic hands, fake clock."""
from atlas.controller import JOINTS
from atlas.gestures import GestureFrame
from tests.hands import Rig, curled_pinch, hand

RIGHT, LEFT, UP = 320 + 0.3 * 640, 320 - 0.3 * 640, 400 - 0.3 * 480


def joints_sent(rig, name):
    return [line for line in rig.link.log if line.startswith(f"J {name} ")]


# ---------- arming and stopping ----------

def test_starts_disarmed_and_ignores_motion():
    rig = Rig()
    rig.feed("point", 1.0, x=50)
    assert not rig.arm.armed and not any(line.startswith("J ") for line in rig.link.log)


def test_open_palm_arms_only_after_a_full_second():
    rig = Rig()
    rig.feed("open", 0.5)
    assert not rig.arm.armed
    rig.feed("open", 0.8)
    assert rig.arm.armed and "ARM 1" in rig.link.log


def test_voice_cannot_arm_but_can_always_stop():
    rig = Rig()
    assert not rig.arm.voice("raise") and not rig.arm.voice("grab") and not rig.arm.armed
    assert rig.arm.voice("stop") and rig.link.log == ["STOP"]


def test_fist_stops():
    rig = Rig().armed()
    rig.feed("fist", 0.6)
    assert not rig.arm.armed and rig.arm.state == "STOPPED" and rig.link.log.count("STOP") == 1


def test_fist_with_thumb_on_index_still_stops():
    rig = Rig().armed()
    pts = hand("fist")
    pts[4] = pts[8]
    rig.feed(pts, 0.6)
    assert not rig.arm.armed and "STOP" in rig.link.log


def test_curled_pinch_does_not_stop_the_arm():
    rig = Rig().armed()
    rig.feed(curled_pinch(1.05), 0.2)              # pinch begins with the index curled ...
    rig.feed(curled_pinch(1.25), 1.5)              # ... then the index opens up a bit
    assert rig.arm.armed and "STOP" not in rig.link.log


def test_hand_lost_holds_then_disarms():
    rig = Rig().armed()
    rig.feed(None, 0.5)
    assert rig.arm.armed and rig.arm.state == "HOLD"
    rig.feed(None, 2.0)
    assert not rig.arm.armed and "ARM 0" in rig.link.log


# ---------- joystick ----------

def test_open_palm_is_idle():
    rig = Rig().armed()
    before = dict(rig.arm.pos)
    rig.feed("open", 1.0, x=600, y=100)            # wave the open hand around
    assert rig.arm.pos == before and rig.arm.active_joint is None


def test_point_right_turns_only_the_base():
    rig = Rig().armed()
    rig.feed("point", 0.5)                         # clutch in at the centre: that's zero
    start = dict(rig.arm.pos)
    rig.feed("point", 1.0, x=RIGHT)
    assert rig.arm.active_joint == "base" and rig.arm.drive == 1.0 and rig.arm.pos["base"] > start["base"]
    assert all(rig.arm.pos[k] == start[k] for k in ("shoulder", "elbow", "wrist"))


def test_point_up_lifts_the_shoulder():
    rig = Rig().armed()
    rig.feed("point", 0.5)
    s0 = rig.arm.pos["shoulder"]
    rig.feed("point", 1.0, y=UP)
    assert rig.arm.active_joint == "shoulder" and rig.arm.pos["shoulder"] > s0


def test_peace_drives_the_far_joints():
    rig = Rig().armed()
    rig.feed("peace", 0.5)
    w0 = rig.arm.pos["wrist"]
    rig.feed("peace", 1.0, x=LEFT)
    assert rig.arm.active_joint == "wrist" and rig.arm.pos["wrist"] < w0


def test_small_offset_is_the_dead_zone():
    rig = Rig().armed()
    rig.feed("point", 0.5)
    start = dict(rig.arm.pos)
    rig.feed("point", 1.0, x=320 + 0.02 * 640)     # 2% of the frame: jitter
    assert rig.arm.pos == start and rig.arm.drive == 0.0


def test_unpoint_stops_and_pointing_again_rezeroes():
    rig = Rig().armed()
    rig.feed("point", 1.0, x=RIGHT)
    rig.feed("open", 0.5, x=RIGHT)                 # let go, the hand stays where it is
    held = dict(rig.arm.pos)
    assert rig.arm.active_joint is None
    rig.feed("point", 0.5, x=RIGHT)                # point again from here: new zero, no motion
    assert rig.arm.pos == held


def test_a_twitch_on_the_other_axis_does_not_switch_joints():
    rig = Rig().armed()
    rig.feed("point", 0.5)
    rig.feed("point", 0.5, x=RIGHT)                # moving the base
    s0 = rig.arm.pos["shoulder"]
    rig.feed("point", 1.0, x=320 + 0.1 * 640, y=UP)   # now mostly "up"
    assert rig.arm.active_joint == "base" and rig.arm.pos["shoulder"] == s0


def test_speed_is_capped_and_limits_hold():
    rig = Rig().armed()
    rig.feed("point", 0.5)
    b0 = rig.arm.pos["base"]
    rig.feed("point", 0.5, x=630)                  # full deflection for 0.5 s
    assert rig.arm.pos["base"] - b0 <= JOINTS["base"].max_speed * 0.5 + 1e-6
    rig.feed("point", 5.0, x=630)                  # keep pushing far past the end of travel
    assert rig.arm.pos["base"] == JOINTS["base"].hi


# ---------- claw ----------

def test_pinch_closes_the_claw_and_release_opens_it():
    rig = Rig().armed()
    rig.feed("pinch", 0.4)
    assert "CLAW 1" in rig.link.log
    rig.feed("open", 0.4)
    assert rig.link.log.count("CLAW 0") == 1


def claws(rig):
    return [line for line in rig.link.log if line.startswith("CLAW")]


def frame(pinch, held):
    return GestureFrame(hand=hand("open"), norm=(0.5, 0.8), pose="pinch" if pinch else "palm",
                        pinch=pinch, pinch_held=held)


def test_a_noisy_frame_during_a_pinch_keeps_the_claw_closed():
    rig = Rig().armed()
    for pinch, held in [(True, True), (False, True), (True, True)]:   # the pose flickers, the thumb stays put
        rig.arm.update(frame(pinch, held))
    assert claws(rig) == ["CLAW 1"]
    rig.arm.update(frame(False, False))                               # the thumb really leaves the finger
    assert claws(rig) == ["CLAW 1", "CLAW 0"]


def test_voice_grab_is_not_undone_by_the_next_frame():
    rig = Rig().armed()
    assert rig.arm.voice("grab")
    rig.feed("open", 0.5)                          # no pinch in view
    assert claws(rig) == ["CLAW 1"]


def test_rearming_never_opens_the_claw():
    rig = Rig().armed()
    rig.feed("pinch", 0.4)
    rig.arm.stop()
    rig.feed("open", 1.5)                          # re-arm with the hand open
    assert rig.arm.armed and claws(rig) == ["CLAW 1"]


# ---------- presets ----------

def test_preset_ignores_the_hand_until_it_arrives():
    rig = Rig().armed()
    assert rig.arm.voice("raise") and rig.arm.state == "PRESET"
    rig.feed("point", 1.0, x=600, y=100)           # pointing far away mid-preset: must not drag the arm
    assert not rig.arm.steering and rig.arm.pos["base"] == JOINTS["base"].home
    rig.feed("point", 1.0, x=600, y=100)           # shoulder needs 60 deg at 45 deg/s: arrived by now
    assert rig.arm.pos["shoulder"] == 150 and rig.arm.pos["elbow"] == 120
    assert rig.arm.steering and rig.arm.pos["base"] == JOINTS["base"].home   # steering back, re-zeroed: no jump


def test_preset_finishes_with_no_hand_in_view():
    rig = Rig().armed()
    rig.arm.goto_preset("raise")
    rig.feed(None, 1.5)
    assert rig.arm.pos["shoulder"] == 150
    assert joints_sent(rig, "shoulder")[-1] == "J shoulder 150.0"


def test_fist_stops_a_preset():
    rig = Rig().armed()
    rig.arm.goto_preset("raise")
    rig.feed("fist", 0.6)
    assert not rig.arm.armed and rig.arm.pos == rig.arm.target and rig.arm.pos["shoulder"] < 150


# ---------- send rate ----------

def test_preset_updates_are_rate_limited_and_end_exactly_on_target():
    rig = Rig().armed()
    rig.link.log.clear()
    rig.arm.goto_preset("raise")                   # shoulder 90 -> 150 at 45 deg/s: about 1.33 s
    rig.feed(None, 2.0)
    sh = joints_sent(rig, "shoulder")
    assert 10 <= len(sh) <= 16, sh                 # about 10 a second, not 30
    assert sh[-1] == "J shoulder 150.0"


def test_joystick_updates_are_rate_limited_too():
    rig = Rig().armed()
    rig.feed("point", 0.5)
    rig.link.log.clear()
    rig.feed("point", 1.0, x=RIGHT)
    assert 8 <= len(joints_sent(rig, "base")) <= 12
    rig.feed("open", 0.2)                          # stop: the exact final position goes out once
    assert joints_sent(rig, "base")[-1] == f"J base {rig.arm.pos['base']:.1f}"
