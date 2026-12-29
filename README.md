<p align="center"><img src="media/hero.jpg" alt="Atlas: the arm worn on a backpack, and the arm on the build table" width="100%"></p>

# Atlas

**An extra arm you wear on your back, steered by your hand and your voice.** A laptop webcam watches one hand,
a microphone listens for a wake word, and a 4-joint arm with a claw does what you show or say. No joystick,
no gloves, no body-worn sensors. It is meant for people who need a hand they don't have: someone recovering from
an injury or living with limited mobility, or anyone whose job asks their arms to lift all day.

Built at [Cal Hacks 13.0](https://cal-hacks-13-0.devpost.com/), an MLH hackathon, October 23 to 25, 2026.
See [Credits](#credits) for who built what.

## How it works

```mermaid
flowchart LR
    cam["Webcam"] --> tr["tracker.py<br/>MediaPipe: 21 points<br/>of the nearest hand"]
    tr --> ge["gestures.py<br/>smoothing, pinch,<br/>pose, fist / open palm"]
    ge --> ctl["controller.py<br/>safety state machine,<br/>joystick, limits, speed caps"]
    mic["Microphone"] --> vo["voice.py<br/>Vosk, wake word 'james'"]
    vo --> ctl
    ctl -->|"text lines, max 10/s per joint"| ln["link.py<br/>USB serial, PING/PONG,<br/>reconnect"]
    ln --> fw["arm_receiver.ino<br/>Arduino UNO Q"]
    fw --> m["servos (PCA9685)<br/>base stepper (TB6600)"]
```

The laptop does all the perception and decisions. The board only executes a seven-command text protocol:

```
PING -> PONG | ARM 1 | ARM 0 | STOP | J <base|shoulder|elbow|wrist> <deg> | CLAW 1 | CLAW 0
```

## Run it

Python 3.11 or newer, a webcam, optionally a microphone. The hand model ships in the repo; the voice model
(about 40 MB) downloads on the first run with `--voice`.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py --voice             # dry run: prints the commands instead of moving anything
python main.py --voice --port COM3 # drive the real arm (Mac: /dev/tty.usbmodemXXXX)
python -m pytest -q                # 55 tests, no camera, mic or arm needed
```

| You do | Atlas does |
|:--|:--|
| ✋ **Open palm**, held 1 s | Arms. The only way to arm |
| ☝️ **Point** and move | Right/left turns the **base**, up/down lifts the **shoulder** |
| ✌️ **Peace sign** and move | Right/left turns the **wrist**, up/down bends the **elbow** |
| 🤏 **Pinch** with the index out (like an OK sign) / let go | The **claw** closes / opens. A pinch with the index curled in is ignored on purpose: it looks like a fist |
| ✊ **Fist** | **STOP**: freezes and disarms |
| 🗣️ "**james** stop / grab / release / raise / reach / home / tuck" | Voice commands. "stop" always works; the rest need the arm armed |
| Keys | `space` STOP, `h` `r` `e` `t` presets, `q` quit |

<p align="center"><img src="media/webcam-gestures.jpg" alt="The camera window recognising each gesture on a real hand" width="100%"></p>

## Design decisions

- **Geometry, not a trained classifier.** MediaPipe gives 21 landmarks. Each finger becomes one number,
  wrist-to-tip over wrist-to-knuckle (about 1.9 straight, 0.8 folded), which doesn't change with distance to the
  camera. With a weekend and no labelled data, rules with hysteresis and short confirm times were testable,
  deterministic and debuggable. On a real webcam they recognised all 879 labelled frames of the five gestures.
- **A joystick, not a mirror.** Hand position is never mapped to a joint angle. Where you start pointing is
  zero and the offset sets the speed, with a dead zone. A tremor or a lean can't move the arm, and only one joint
  moves at a time.
- **10 updates per second, per joint.** The UNO Q's USB goes through its Linux side and an RPC bridge to the
  microcontroller. Sending every camera frame backed the bridge up and the arm lagged by seconds. The controller
  now sends at most every 0.1 s while a joint moves, always ends on the exact position, and the firmware slews in
  between.
- **A wake word, from a measurement.** Limited to a few words, the recognizer turned crowd noise in the hall into
  6.6 false commands per minute, at confidence 0.8 to 1.0, so a threshold couldn't fix it. Requiring "james" just
  before the command took the same 100 s of noise to zero. "james stop" acts before you finish talking, but only
  when two partial results in a row agree.

## Safety, in layers

- **Controller:** starts disarmed; a held fist stops; losing the hand holds still, then disarms after 2 s; every
  joint has limits and a deg/s cap; a held pinch that flickers for a frame doesn't drop what the claw holds.
- **Link:** the board counts as connected only after it answers PING. If USB drops or the board reboots, the
  laptop disarms and reconnects by itself.
- **Firmware:** nothing moves before `ARM 1`; servos slew at most 60 deg/s; servos power up one at a time so their
  inrush can't brown out the board; a watchdog restores the PWM chip if a power dip resets it.
- **Hardware:** a physical kill switch on the motor power. The software is not a substitute.

## Wiring

| Joint | Motor | Board output |
|:--|:--|:--|
| base | NEMA 17 stepper on a TB6600 | D9 step, D3 direction, D4 enable |
| shoulder | 60 kg servo | PCA9685 channel 4 |
| elbow | 25 kg servo | channel 0 |
| wrist | 25 kg servo, held straight by the firmware (the claw mount is loose) | channel 1 |
| claw | two 9 g servos, mirrored | channels 15 (left jaw), 14 (right jaw) |

## Files

```
main.py                 the loop: camera -> tracker -> gestures -> controller -> link, plus voice, HUD and keys
atlas/tracker.py        MediaPipe wrapper: the nearest hand's 21 points; background hands can't drive
atlas/handpose.py       finger ratios, pose tracker with hysteresis, 1-euro filter (from JAMES)
atlas/gestures.py       21 points -> GestureFrame: point, peace, pinch, open palm, fist
atlas/controller.py     safety state machine, joystick, claw, presets, speed caps and send rate
atlas/link.py           PrintLink (dry run) and SerialLink (PING/PONG, reconnect)
atlas/voice.py          offline voice: grammar, wake word, early stop
firmware/arm_receiver/  the Arduino UNO Q sketch
tests/                  synthetic hands, a fake clock, a fake serial port and a fake recognizer
```

## Credits

- **Jacob Hailemariam:** the Python app (controller, joystick, serial link, voice and wake word, gesture reader,
  HUD), the firmware's command protocol, servo mapping and slew limiter, the tests, and wiring and bring-up of the
  electronics.
- **Victor Isaac:** author of JAMES, the open-source gesture project that `atlas/handpose.py` and the
  test hand generator come from. Remotely during the hackathon, he also wrote the firmware's PCA9685 watchdog and
  staggered servo power-up, and the background-hand rule in `tracker.py`.
- **Victor Espinoza:** arm design, CAD and motor choice.
- **Semir Haji:** 3D printing and mechanical assembly.

MIT licensed, see [LICENSE](LICENSE). MediaPipe hand model: Google, Apache 2.0. Vosk: Alpha Cephei, Apache 2.0.
