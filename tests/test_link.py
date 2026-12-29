"""SerialLink survives the board dropping off USB: no exception, reconnect, PONG before trusting it."""
import pytest

serial = pytest.importorskip("serial")

from atlas.link import SerialLink  # noqa: E402


class FakeSerial:
    """Stands in for serial.Serial. alive=False makes open and write fail like a vanished COM port."""
    alive, pong, written = True, False, []

    def __init__(self, port, baud, timeout=0):
        if not FakeSerial.alive:
            raise serial.SerialException("could not open port")

    def write(self, b):
        if not FakeSerial.alive:
            raise serial.SerialException("WriteFile failed")
        FakeSerial.written.append(b)

    def read(self, n):
        return b"PONG\r\n" if FakeSerial.pong else b""

    def close(self):
        pass


@pytest.fixture
def link(monkeypatch):
    FakeSerial.alive, FakeSerial.pong, FakeSerial.written = True, True, []
    monkeypatch.setattr(serial, "Serial", FakeSerial)
    return SerialLink("COMX", wait_s=0.5)


def lose_board(link):
    FakeSerial.alive, FakeSerial.pong = False, False
    link.send("J base 100")


def test_connects_on_pong_and_sends(link):
    assert link.connected
    link.send("ARM 1")
    assert FakeSerial.written[-1] == b"ARM 1\n"


def test_no_pong_means_not_connected(monkeypatch):
    FakeSerial.alive, FakeSerial.pong, FakeSerial.written = True, False, []
    monkeypatch.setattr(serial, "Serial", FakeSerial)
    link = SerialLink("COMX", wait_s=0.1)
    link.send("ARM 1")
    assert not link.connected and b"ARM 1\n" not in FakeSerial.written and b"PING\n" in FakeSerial.written


def test_losing_the_board_does_not_raise_and_is_reported_once(link):
    lose_board(link)
    assert not link.connected
    assert link.poll() is True
    assert link.poll() is False


def test_nothing_is_sent_while_lost(link):
    lose_board(link)
    n = len(FakeSerial.written)
    link.send("ARM 1")
    assert len(FakeSerial.written) == n


def test_reconnects_only_after_pong(link):
    lose_board(link)
    link.poll()
    FakeSerial.alive = True                        # the port is back, the sketch isn't answering yet
    link._next_try = 0
    link.poll()
    assert not link.connected and FakeSerial.written[-1] == b"PING\n"
    FakeSerial.pong = True
    link._next_try = 0
    link.poll()
    assert link.connected
