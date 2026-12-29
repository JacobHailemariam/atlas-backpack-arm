"""Where the controller's command lines go: the console (dry run) or the arm board over USB serial."""
from __future__ import annotations

import time


class PrintLink:
    """Dry run: prints commands instead of sending them. The default, so nothing moves by accident."""
    connected = True

    def __init__(self, quiet: bool = False):
        self.log: list[str] = []
        self.quiet = quiet

    def send(self, line: str) -> None:
        self.log.append(line)
        if not self.quiet:
            print("->", line)

    def poll(self) -> bool:
        return False

    def close(self) -> None:
        pass


class SerialLink:
    """Writes commands to the board over USB serial, and survives the board dropping off USB.

    The link only counts as connected once the sketch has answered PING with PONG. send() never raises: if a
    write fails the link marks itself lost, and poll() reopens the port and PINGs about once a second. A board
    that rebooted starts disarmed, so poll() returns True once when the link is lost: the caller must disarm."""

    RETRY_S = 1.0

    def __init__(self, port: str, baud: int = 115200, wait_s: float = 3.0):
        import serial
        self._serial = serial
        self.port, self.baud = port, baud
        self.ser = serial.Serial(port, baud, timeout=0)    # a wrong port name fails here, loudly
        self.connected = False
        self._just_lost = False
        self._next_try = 0.0
        self._buf = b""
        deadline = time.monotonic() + wait_s              # classic Arduinos reboot when the port opens
        while not self.connected and time.monotonic() < deadline:
            self.poll()
            time.sleep(0.05)
        if not self.connected:
            print(f"{port}: no PONG from the sketch yet (is it running?). Retrying in the background.")

    def send(self, line: str) -> None:
        if not self.connected:
            return                                         # dropped: the board would not hear it anyway
        try:
            self.ser.write((line + "\n").encode())
        except (self._serial.SerialException, OSError):
            self.connected, self._just_lost = False, True
            self._close()

    def poll(self) -> bool:
        """Call once per frame. Returns True once each time the board is lost."""
        lost, self._just_lost = self._just_lost, False
        now = time.monotonic()
        if not self.connected and now >= self._next_try:
            self._next_try = now + self.RETRY_S
            self._try_connect()
        return lost

    def _try_connect(self) -> None:
        try:
            if self.ser is None:
                self.ser = self._serial.Serial(self.port, self.baud, timeout=0)
                self._buf = b""
            self._buf += self.ser.read(4096)
            if b"PONG" in self._buf:
                self.connected = True
            else:
                self.ser.write(b"PING\n")
        except (self._serial.SerialException, OSError):
            self._close()

    def _close(self) -> None:
        if self.ser is not None:
            try:
                self.ser.close()
            except (self._serial.SerialException, OSError):
                pass
        self.ser = None

    def close(self) -> None:
        self.send("STOP")
        self._close()
