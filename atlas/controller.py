"""ArmController: gestures and voice commands in, safe joint commands out.

Safety, in order of priority:
  1. The arm starts DISARMED. Only an open palm held for ARM_HOLD_S arms it (voice cannot).
  2. A fist held for STOP_HOLD_S sends STOP and disarms. "james stop" and the space bar do the same.
     (Keep a real kill switch on the motor power too. This is not a substitute.)
  3. If the hand leaves the camera the arm holds still (HOLD); after LOST_DISARM_S it disarms.
  4. Every target is clamped to the joint's limits and every move is capped in deg/s, so a tracking glitch
     can never snap a joint across its range.

Steering is a joystick, one joint at a time. Hand position is never mapped to an angle:
  point (1 finger) -> where you start pointing is zero; move right/left = base, up/down = shoulder
  peace (2 fingers) -> same for the far joints: right/left = wrist, up/down = elbow
  pinch / release   -> claw close / open
The speed grows with the offset from the zero (a dead zone, then up to the joint's max speed). Only one joint
moves per gesture: the axis picked by the first real move.

Presets ("james raise", or a key) move to fixed angles at the same speed caps. Hand steering pauses until the
arm arrives, so the hand can't drag it off the preset.

Output: one text command per line, read by firmware/arm_receiver/arm_receiver.ino:
  ARM 1 | ARM 0 | STOP | J <joint> <degrees> | CLAW 1 | CLAW 0
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

from .gestures import GestureFrame


@dataclass
class Joint:
    lo: float
    hi: float
    home: float
    max_speed: float    # deg/s

    def clamp(self, v: float) -> float:
        return max(self.lo, min(self.hi, v))


JOINTS = {                                    # base capped at 270 deg so the cables can't wrap
    "base": Joint(0, 270, 135, 90),
    "shoulder": Joint(20, 160, 90, 45),
    "elbow": Joint(20, 160, 90, 60),
    "wrist": Joint(0, 180, 90, 90),
}
PRESETS = {
    "home": {"base": 135, "shoulder": 90, "elbow": 90, "wrist": 90},
    "raise": {"shoulder": 150, "elbow": 120},
    "reach": {"shoulder": 110, "elbow": 40},
    "tuck": {"shoulder": 30, "elbow": 150},
}

ARM_HOLD_S = 1.0       # open palm this long to arm
STOP_HOLD_S = 0.3      # fist this long to STOP
LOST_DISARM_S = 2.0    # hand gone this long while armed: disarm
GRACE_S = 0.3          # one dropped tracking frame must not restart the palm / fist timers
STICK_DEAD = 0.04      # joystick offset (fraction of the frame) ignored below this ...
STICK_FULL = 0.20      # ... and full speed at this offset
SEND_PERIOD_S = 0.1    # at most 10 updates/s per joint while it moves: the UNO Q's USB bridge backs up beyond that
DEADBAND_DEG = 1.0     # and only if it moved at least this much since the last update


class ArmController:
    def __init__(self, link, clock=time.monotonic):
        self.link, self.clock = link, clock
        self.armed = False
        self.state = "DISARMED"           # DISARMED | ARMED | HOLD | PRESET | STOPPED
        self.pos = {n: j.home for n, j in JOINTS.items()}     # where we have told the arm to be
        self.target = dict(self.pos)      # where it is heading
        self.steering = True              # False while a preset plays
        self.active_joint, self.drive = None, 0.0             # joystick joint and deflection -1..1, for the HUD
        self._pair = self._anchor = self._stick_joint = None
        self._palm_since = self._fist_since = None
        self._last_seen = self._last_tick = clock()
        self._claw = None                 # last claw state sent
        self._pinching = False            # the claw is closed by the current pinch
        self._sent, self._sent_t = {}, {}  # last value and time sent, per joint

    # ---------- public ----------
    def update(self, g: GestureFrame) -> str:
        """Call once per camera frame with that frame's gesture. Returns the state."""
        now = self.clock()
        dt = min(max(now - self._last_tick, 0.0), 0.2)
        self._last_tick = now
        if g.hand is None:
            self._no_hand(now)
        else:
            self._last_seen = now
            self._fist_since = (self._fist_since or now) if g.fist else None
            self._palm_since = (self._palm_since or now) if g.open_palm else None
            if self._fist_since is not None and now - self._fist_since >= STOP_HOLD_S:
                if self.state != "STOPPED":
                    self.stop()
                return self.state
            if not self.armed and self._palm_since is not None and now - self._palm_since >= ARM_HOLD_S:
                self._arm()
            if self.armed:
                if self.steering:
                    self._joystick(g, dt)
                self._claw_from_pinch(g)
                self.state = "ARMED" if self.steering else "PRESET"
        if self.armed:
            self._step(dt, now)
        return self.state

    def stop(self) -> None:
        """STOP from a fist, a key or a voice command: freeze and disarm."""
        self.link.send("STOP")
        self._disarm(stopped=True)

    def voice(self, cmd: str) -> bool:
        """Apply one voice command (see voice.py). Only "stop" works while disarmed."""
        if cmd == "stop":
            self.stop()
            return True
        if cmd == "grab":
            return self.set_claw(1)
        if cmd == "release":
            return self.set_claw(0)
        return self.goto_preset(cmd)

    def set_claw(self, closed: int) -> bool:
        if not self.armed:
            return False
        if closed != self._claw:
            self._claw = closed
            self.link.send(f"CLAW {closed}")
        return True

    def goto_preset(self, name: str) -> bool:
        if not self.armed or name not in PRESETS:
            return False
        self._release_stick()
        for joint, deg in PRESETS[name].items():
            self.target[joint] = JOINTS[joint].clamp(deg)
        self.steering = False
        self.state = "PRESET"
        return True

    def resync(self) -> None:
        """The board rebooted: it is back at home with nothing received. Forget what we told it."""
        self.pos = {n: j.home for n, j in JOINTS.items()}
        self.target = dict(self.pos)
        self._sent.clear()
        self._sent_t.clear()

    # ---------- internals ----------
    def _no_hand(self, now: float) -> None:
        gone = now - self._last_seen
        if gone > GRACE_S:
            self._palm_since = self._fist_since = None
        if not self.armed or not self.steering:       # disarmed, or a preset that keeps playing with no hand
            return
        if gone > LOST_DISARM_S:
            self._disarm()
        else:
            self.state = "HOLD"
            self._release_stick()

    def _joystick(self, g: GestureFrame, dt: float) -> None:
        pair = ("base", "shoulder") if g.point else ("wrist", "elbow") if g.peace else None
        if pair != self._pair:                    # gesture changed: let go, and re-zero on the next point/peace
            self._release_stick()
            self._pair = pair
        if pair is None:
            return
        if self._anchor is None:
            self._anchor = g.norm
        dx = g.norm[0] - self._anchor[0]
        dy = self._anchor[1] - g.norm[1]          # image y grows downwards: up is positive
        if self._stick_joint is None:             # no move yet: the larger axis picks the joint
            name, off = (pair[0], dx) if abs(dx) >= abs(dy) else (pair[1], dy)
        else:                                     # a move is under way: a twitch on the other axis can't switch
            name = self._stick_joint
            off = dx if name == pair[0] else dy
        mag = (abs(off) - STICK_DEAD) / (STICK_FULL - STICK_DEAD)
        self.drive = math.copysign(min(max(mag, 0.0), 1.0), off) if mag > 0 else 0.0
        if self.drive and self._stick_joint is None:
            self._stick_joint = name
        self.active_joint = name
        j = JOINTS[name]
        self.target = dict(self.pos)
        self.target[name] = j.clamp(self.pos[name] + self.drive * j.max_speed * dt)

    def _release_stick(self) -> None:
        self._anchor = self._stick_joint = self.active_joint = None
        self.drive = 0.0
        self.target = dict(self.pos)              # hold still

    def _claw_from_pinch(self, g: GestureFrame) -> None:
        """Close on a confirmed pinch. Open only when the thumb really leaves the finger (pinch_held goes false):
        one noisy frame can un-confirm a held pinch, and that must not drop what the claw holds. Only a pinch
        opens what a pinch closed, so a claw closed by voice isn't opened by the next frame. (The confirmed pose
        lags the raw gap by a few frames, so closing needs both: otherwise a release re-closes for a moment.)"""
        if g.pinch and g.pinch_held and not self._pinching:
            self._pinching = True
            self.set_claw(1)
        elif self._pinching and not g.pinch_held:
            self._pinching = False
            self.set_claw(0)

    def _step(self, dt: float, now: float) -> None:
        """Move each joint toward its target at its speed cap and send what changed."""
        for n, j in JOINTS.items():
            old, goal = self.pos[n], self.target[n]
            lim = j.max_speed * dt
            new = self.pos[n] = goal if abs(goal - old) <= lim else old + math.copysign(lim, goal - old)
            last = self._sent.get(n)
            if last is not None and round(new, 1) == last:    # the board would get the same number again
                continue
            if new != old and last is not None:       # still moving: rate-limit; a joint that stopped always sends
                if abs(new - last) < DEADBAND_DEG or now - self._sent_t[n] < SEND_PERIOD_S:
                    continue
            self.link.send(f"J {n} {new:.1f}")
            self._sent[n], self._sent_t[n] = round(new, 1), now
        if not self.steering and self.pos == self.target:
            self.steering = True                      # preset arrived: the hand steers again

    def _arm(self) -> None:
        self.armed, self.state, self.steering = True, "ARMED", True
        self._palm_since = None
        self.link.send("ARM 1")

    def _disarm(self, stopped: bool = False) -> None:
        if self.armed and not stopped:
            self.link.send("ARM 0")
        self.armed, self.steering = False, True
        self.state = "STOPPED" if stopped else "DISARMED"
        self._release_stick()
        self._pair = None
        self._palm_since = self._fist_since = None
        self._pinching = False          # the claw itself is NOT opened: re-arming must never drop what it holds
