import unittest

from wheelleg_deploy.serial_probe import probe_serial_link
from wheelleg_deploy.wire import (BinaryCodec, Packet, HELLO, STOP, STATUS,
                                  HELLO_BODY, status_payload)

CONTRACT = '12' * 32


class Link:
    def __init__(self, frames=()):
        self.frames = frames
        self.sent = []
        self.pending = []
        self.closed = False
        self.now = 0.

    def write(self, data):
        packet, = BinaryCodec().feed(data)
        self.sent.append(packet)
        if packet.kind == HELLO:
            contract, execute = HELLO_BODY.unpack(packet.payload)
            assert execute == 0
            for sequence, tick, digest in self.frames:
                self.pending.append(Packet(STATUS, packet.session, sequence, tick,
                    status_payload(digest, 0, 0, [0.]*27, [0.]*10)).encode())
        return len(data)

    def read(self):
        return self.pending.pop(0) if self.pending else b''

    def sleep(self, duration):
        self.now += duration

    def close(self):
        self.closed = True


class SerialProbeTests(unittest.TestCase):
    def run_probe(self, link):
        result = probe_serial_link('/dev/test', 2000000, CONTRACT, duration_s=.01,
            transport_factory=lambda config: link, clock=lambda: link.now, sleep=link.sleep)
        self.assertEqual([p.kind for p in link.sent], [HELLO, STOP])
        self.assertTrue(link.closed)
        self.assertEqual(result['torque_packets_sent'], 0)
        return result

    def test_silent_adapter_is_not_a_working_mcu_link(self):
        self.assertFalse(self.run_probe(Link())['status_stream_received'])

    def test_sensor_invalid_stream_is_not_claimed_as_control_validation(self):
        result = self.run_probe(Link([(1, 5000, CONTRACT), (2, 10000, CONTRACT)]))
        self.assertTrue(result['status_stream_received'])
        self.assertEqual(result['sensor_valid_status_frames'], 0)
        self.assertFalse(result['closed_loop_control_validated'])

    def test_wrong_contract_and_duplicate_timestamps_do_not_prove_stream(self):
        result = self.run_probe(Link([(1, 5000, '34'*32), (2, 10000, CONTRACT),
                                      (3, 10000, CONTRACT)]))
        self.assertFalse(result['status_stream_received'])
        self.assertEqual(result['wrong_contract_frames'], 1)
        self.assertEqual(result['repeated_or_reordered_frames'], 1)


if __name__ == '__main__':
    unittest.main()
