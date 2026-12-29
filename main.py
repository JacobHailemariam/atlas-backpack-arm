"""Atlas: steer the arm with your hand (webcam) and your voice.

  python main.py                  # dry run: prints the commands, nothing moves
  python main.py --port COM3      # send them to the board (Mac: /dev/tty.usbmodemXXXX)
  python main.py --voice          # also listen for "james <command>"

Hand: open palm 1 s = arm · point + move = base / shoulder · peace + move = wrist / elbow · pinch = claw · fist = STOP
Keys: q quit · space STOP · h home · r raise · e reach · t tuck
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2

from atlas.controller import ArmController
from atlas.gestures import GestureReader
from atlas.link import PrintLink, SerialLink
from atlas.tracker import HandTracker

MODEL = Path(__file__).resolve().parent / "hand_landmarker.task"
BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
         (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
STATE_COLOR = {"DISARMED": (160, 160, 160), "ARMED": (90, 200, 90), "HOLD": (0, 190, 255),
               "PRESET": (230, 160, 60), "STOPPED": (60, 60, 230)}
KEY_PRESETS = {ord("h"): "home", ord("r"): "raise", ord("e"): "reach", ord("t"): "tuck"}


def main():
    ap = argparse.ArgumentParser(description="Atlas: hand and voice control for the arm")
    ap.add_argument("--port", help="serial port of the arm board (omit for a dry run)")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--voice", action="store_true", help="listen for voice commands (offline, Vosk)")
    ap.add_argument("--mic", type=int, help="microphone device number (default: the system default)")
    a = ap.parse_args()

    link = SerialLink(a.port) if a.port else PrintLink()
    arm, reader, tracker = ArmController(link), GestureReader(), HandTracker(str(MODEL))
    voice = None
    if a.voice:
        from atlas.voice import VoiceListener
        print("loading the voice model (the first run downloads ~40 MB)...")
        voice = VoiceListener(device=a.mic)
        voice.start()
        print("voice ready: james stop / grab / release / raise / reach / home / tuck")
    cap = cv2.VideoCapture(a.camera)
    if not cap.isOpened():
        raise SystemExit(f"camera {a.camera} not available (try --camera 1)")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print(f"camera {a.camera} stopped delivering frames")
                break
            frame = cv2.flip(frame, 1)            # a mirror: move your hand right, the arm turns right
            h, w = frame.shape[:2]
            tracked = tracker.process(frame)
            g = reader.read(tracked.hand, w, h, time.monotonic())
            if voice:
                for cmd in voice.poll():
                    print("voice:", cmd, "" if arm.voice(cmd) else "(ignored: arm with an open palm first)")
            arm.update(g)
            if link.poll():                       # board lost (rebooted or unplugged): it is disarmed, so are we
                arm.stop()
                arm.resync()
                print("board lost: check its power and USB, reconnecting...")

            draw_hud(frame, tracked, g, arm, voice, link)
            cv2.imshow("atlas", frame)
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            if k == ord(" "):
                arm.stop()
            if k in KEY_PRESETS:
                arm.goto_preset(KEY_PRESETS[k])
    finally:
        link.close()                              # sends STOP
        if voice:
            voice.close()
        cap.release()
        tracker.close()
        cv2.destroyAllWindows()


def draw_hud(frame, tracked, g, arm, voice, link) -> None:
    h, w = frame.shape[:2]
    color = STATE_COLOR[arm.state]
    for other in tracked.others:
        draw_hand(frame, other, (90, 90, 90), 1)
    if g.hand:
        draw_hand(frame, g.hand, color, 2)
    cv2.rectangle(frame, (0, 0), (w, 44), (20, 20, 20), -1)
    text(frame, f"{arm.state}   gesture: {g.name}", (12, 29), color, 0.75, 2)
    text(frame, "  ".join(f"{k} {v:5.1f}" for k, v in arm.pos.items()), (12, h - 14))
    if not arm.armed:
        hint = "hold an open palm to arm"
    elif not arm.steering:
        hint = "moving to preset... fist = STOP"
    elif arm.active_joint:
        hint = f"driving {arm.active_joint.upper()} at {arm.drive:+.0%} (un-point to stop)"
    else:
        hint = "POINT: base / shoulder · PEACE: wrist / elbow · pinch, index out = claw · fist = STOP"
    text(frame, hint, (12, h - 40))
    if voice:
        text(frame, f"voice: {voice.heard or '...'}", (12, 70), (255, 210, 120))
    if not link.connected:
        text(frame, "BOARD LOST: check power and USB, waiting for PONG...", (12, 96), (0, 0, 255), 0.6, 2)


def draw_hand(frame, pts, color, thick) -> None:
    p = [(int(x), int(y)) for x, y in pts]
    for a, b in BONES:
        cv2.line(frame, p[a], p[b], color, thick, cv2.LINE_AA)
    for q in p:
        cv2.circle(frame, q, 3, color, -1, cv2.LINE_AA)


def text(frame, s, org, color=(230, 230, 230), scale=0.55, thick=1) -> None:
    cv2.putText(frame, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


if __name__ == "__main__":
    main()
