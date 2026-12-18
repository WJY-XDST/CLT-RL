"""Byte transport; importing never discovers or opens a device."""

import os
from select import select
import time


class SerialWriteBusy(TimeoutError):
    """The serial deadline elapsed before any bytes of the frame were queued."""


class MemoryTransport:
    """Test link; contains no device opening, discovery or OS serial calls."""
    def __init__(self):
        self.sent = []

    def write(self, packet):
        if not isinstance(packet, bytes):
            raise ValueError("Transport expects encoded bytes")
        self.sent.append(packet)
        return len(packet)


class SerialTransport:
    """Explicit raw 8N1 port, bounded reads/writes; no automatic reconnect."""
    def __init__(self, config, *, serial_factory=None):
        port, baud = config.get("port"), config.get("baudrate")
        if not isinstance(port, str) or not port or isinstance(baud, bool) or not isinstance(baud, int) or baud <= 0:
            raise ValueError("Explicit serial port and baudrate required; no auto-discovery")
        native_posix = serial_factory is None and os.name == 'posix'
        if serial_factory is None:
            import serial  # Optional dependency; not imported in offline tools.
            serial_factory = serial.Serial
        self.port = serial_factory(port=None, baudrate=baud, bytesize=8, parity='N', stopbits=1,
                                   timeout=.001, write_timeout=.005, xonxoff=False,
                                   rtscts=False, dsrdtr=False)
        try:
            if config.get("exclusive", False):
                self.port.exclusive = True
            self.port.dtr = False
            self.port.rts = False
            self.port.port = port
            self.port.open()
            self._tx_fd = self.port.fileno() if native_posix else None
            if self._tx_fd is not None:
                os.set_blocking(self._tx_fd, False)
            self.port.reset_input_buffer()
        except BaseException:
            self.port.close()
            raise

    def read(self, count=4096):
        if not isinstance(count, int) or isinstance(count, bool) or not 1 <= count <= 4096:
            raise ValueError("Read size must be 1..4096")
        return self.port.read(min(count, max(1, self.port.in_waiting)))

    def write(self, packet):
        if not isinstance(packet, bytes) or not packet:
            raise ValueError('Expected nonempty encoded bytes')
        if self._tx_fd is not None:
            return self._write_posix(packet)
        deadline, sent = time.monotonic() + .01, 0
        while sent < len(packet):
            size = self.port.write(packet[sent:])
            if isinstance(size, bool) or not isinstance(size, int) or not 0 < size <= len(packet)-sent or time.monotonic() > deadline:
                raise TimeoutError('Serial write did not complete within 10 ms')
            sent += size
        return sent

    def _write_posix(self, packet):
        # pySerial's finite-timeout writer waits for another writable event
        # even when the current write queued every byte.
        fd = self._tx_fd
        deadline = time.monotonic() + .01
        sent = 0
        while time.monotonic() < deadline:
            try:
                sent += os.write(fd, packet[sent:])
            except BlockingIOError:
                pass
            if sent == len(packet):
                return sent
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select([], [fd], [], remaining)[1]:
                break
        if sent == 0:
            raise SerialWriteBusy('Serial port did not accept the frame within 10 ms')
        raise TimeoutError(f'Partial serial write: queued {sent} of {len(packet)} bytes within 10 ms')

    def close(self):
        self.port.close()
