"""Voice commands, offline (Vosk), so they work on bad hackathon wifi.

Say the wake word, then a command: "james stop", "james grab", "james raise". Anything else is ignored.

Why a wake word: the recognizer only knows the words below, which makes it fast and accurate, but in a loud room
it forces crowd noise into them. Measured in the Cal Hacks hall with nobody talking to the laptop: 6.6 false
commands per minute, at confidence 0.8 to 1.0, so a confidence threshold could not fix it. Counting a command
only within WAKE_WINDOW words after a confident "james" took the same 100 s of noise to zero.

"stop" is acted on from the partial result, before you finish talking, but only once STOP_STREAK partials in a
row show it: noise "stops" flickered into a single partial and vanished.

    voice = VoiceListener(); voice.start()
    for cmd in voice.poll():        # once per camera frame
        arm.voice(cmd)
"""
from __future__ import annotations

import json
import queue

WORDS = {
    "stop": "stop", "freeze": "stop", "halt": "stop",
    "grab": "grab", "close": "grab",
    "release": "release", "open": "release", "let go": "release",
    "raise": "raise", "reach": "reach", "home": "home", "tuck": "tuck",
}
STOP_WORDS = {w for w, c in WORDS.items() if c == "stop"}
WAKE_WORD = "james"
WAKE_WINDOW = 3        # the command must come within this many words after the wake word
MIN_CONF = 0.6         # Vosk word confidence below this is dropped (except stop words)
STOP_STREAK = 2        # partial results in a row that must show "stop" before acting early


def after_wake(tokens: list, confident=lambda t: True) -> list | None:
    """The up-to-WAKE_WINDOW tokens after the first confident wake word, or None if there is none.
    Tokens are strings or Vosk word dicts ({"word": ..., "conf": ...})."""
    for i, t in enumerate(tokens):
        word = t["word"] if isinstance(t, dict) else t
        if word == WAKE_WORD and confident(t):
            return list(tokens[i + 1:i + 1 + WAKE_WINDOW])
    return None


def parse(text: str) -> list[str]:
    """Words -> commands, in order. A stop word anywhere wins and is the only command returned."""
    words = (text or "").lower().replace("[unk]", " ").split()
    if any(w in STOP_WORDS for w in words):
        return ["stop"]
    out, i = [], 0
    while i < len(words):
        two = " ".join(words[i:i + 2])
        if two in WORDS:                  # "let go"
            out.append(WORDS[two])
            i += 2
            continue
        if words[i] in WORDS:
            out.append(WORDS[words[i]])
        i += 1
    return out


def parse_result(result: dict) -> list[str]:
    """A final Vosk result -> commands. Only the words right after a confident wake word count. Low-confidence
    words are dropped, except stop words: once the wake word was heard, a wrong stop is safe and a missed one
    is not."""
    words = result.get("result")
    if not words:                         # no per-word confidences: fall back to the text
        toks = after_wake((result.get("text") or "").lower().split())
        return parse(" ".join(toks)) if toks else []
    toks = after_wake(words, confident=lambda w: w.get("conf", 1.0) >= MIN_CONF)
    if not toks:
        return []
    return parse(" ".join(w["word"] for w in toks if w.get("conf", 1.0) >= MIN_CONF or w["word"] in STOP_WORDS))


class VoiceListener:
    """The mic callback queues raw audio; poll() runs the recognizer on it from the main loop and returns the
    commands heard since the last call. No thread of our own: a 0.25 s chunk takes the recognizer a few ms."""

    RATE = 16000

    def __init__(self, device=None, recognizer=None):
        self.device = device
        self.heard = ""                   # last thing recognised, for the HUD
        self._audio: queue.Queue[bytes] = queue.Queue()
        self._stream = None
        self._stop_seen = 0               # partials in a row that showed a stop word
        self._stop_sent = False           # early stop already sent for this utterance
        self.rec = recognizer or self._load_vosk()

    def _load_vosk(self):
        import vosk
        vosk.SetLogLevel(-1)
        model = vosk.Model(lang="en-us")  # downloads the small English model (~40 MB) on first run
        grammar = json.dumps(sorted(WORDS) + [WAKE_WORD, "[unk]"])
        rec = vosk.KaldiRecognizer(model, self.RATE, grammar)
        rec.SetWords(True)                # per-word confidences
        return rec

    def start(self) -> None:
        import sounddevice as sd
        self._stream = sd.RawInputStream(samplerate=self.RATE, blocksize=4000, device=self.device,
                                         dtype="int16", channels=1,
                                         callback=lambda data, *_: self._audio.put(bytes(data)))
        self._stream.start()

    def poll(self) -> list[str]:
        cmds = []
        while True:
            try:
                chunk = self._audio.get_nowait()
            except queue.Empty:
                return cmds
            cmds += self._process(chunk)

    def _process(self, chunk: bytes) -> list[str]:
        if self.rec.AcceptWaveform(chunk):            # end of an utterance: the final result
            res = json.loads(self.rec.Result())
            self.heard = res.get("text", "")
            cmds = [c for c in parse_result(res) if not (c == "stop" and self._stop_sent)]
            self._stop_seen, self._stop_sent = 0, False
            return cmds
        partial = json.loads(self.rec.PartialResult()).get("partial", "")
        toks = after_wake(partial.split())
        self._stop_seen = self._stop_seen + 1 if toks and any(w in STOP_WORDS for w in toks) else 0
        if self._stop_seen >= STOP_STREAK and not self._stop_sent:
            self._stop_sent, self.heard = True, partial
            return ["stop"]
        return []

    def close(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
