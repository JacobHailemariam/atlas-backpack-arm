"""Voice parsing, the wake word, and the early stop. No mic, no Vosk: a fake recognizer."""
import json

from atlas.voice import VoiceListener, after_wake, parse, parse_result


def vres(*pairs):
    """('word', conf) pairs -> a final Vosk result."""
    return {"text": " ".join(w for w, _ in pairs), "result": [{"word": w, "conf": c} for w, c in pairs]}


def test_parse_words():
    assert parse("grab") == ["grab"]
    assert parse("please let go") == ["release"]
    assert parse("raise [unk] home") == ["raise", "home"]
    assert parse("hello there") == [] and parse("") == []


def test_stop_wins_over_everything():
    assert parse("grab stop raise") == ["stop"]
    assert parse("FREEZE") == ["stop"]


def test_no_wake_word_no_command():
    # what crowd noise in the hall produced: all of it must be ignored
    assert parse_result(vres(("let", 0.91), ("go", 0.91))) == []
    assert parse_result(vres(("open", 0.44), ("release", 0.81), ("open", 0.62))) == []
    assert parse_result(vres(("stop", 1.0))) == []              # even stop needs the wake word
    assert parse_result({"text": "home"}) == []
    assert parse_result({"text": "james home"}) == ["home"]


def test_wake_word_must_be_confident():
    assert parse_result(vres(("james", 0.5), ("grab", 1.0))) == []
    assert parse_result(vres(("[unk]", 1.0), ("james", 0.9), ("grab", 1.0))) == ["grab"]


def test_command_must_follow_the_wake_word_closely():
    assert parse_result(vres(("james", 1.0), ("let", 1.0), ("go", 1.0))) == ["release"]
    assert parse_result(vres(("james", 1.0), *[("[unk]", 1.0)] * 3, ("grab", 1.0))) == []   # someone's sentence
    assert parse_result(vres(("grab", 1.0), ("james", 1.0))) == []                         # before the wake word


def test_low_confidence_words_dropped_but_stop_kept():
    assert parse_result(vres(("james", 1.0), ("grab", 0.3))) == []
    assert parse_result(vres(("james", 1.0), ("grab", 0.3), ("stop", 0.2))) == ["stop"]


def test_after_wake():
    assert after_wake("stop".split()) is None
    assert after_wake("[unk] james [unk] stop".split()) == ["[unk]", "stop"]


class FakeRec:
    """Plays back a script of ("partial", text) / ("final", text) steps, one per audio chunk."""

    def __init__(self, script):
        self.script, self.step = list(script), None

    def AcceptWaveform(self, chunk):
        self.step = self.script.pop(0)
        return self.step[0] == "final"

    def Result(self):
        return json.dumps({"text": self.step[1]})

    def PartialResult(self):
        return json.dumps({"partial": self.step[1]})


def listen(script):
    v = VoiceListener(recognizer=FakeRec(script))
    out = []
    for _ in script:
        v._audio.put(b"chunk")
        out.append(v.poll())
    return out


def test_stop_fires_early_after_two_partials_and_only_once():
    out = listen([("partial", "james"), ("partial", "james stop"), ("partial", "james stop"),
                  ("final", "james stop")])
    assert out == [[], [], ["stop"], []]


def test_a_single_partial_stop_is_noise():
    assert listen([("partial", "james stop"), ("partial", "james"), ("final", "james")]) == [[], [], []]


def test_final_commands_come_through():
    assert listen([("partial", "james"), ("final", "james grab")]) == [[], ["grab"]]
